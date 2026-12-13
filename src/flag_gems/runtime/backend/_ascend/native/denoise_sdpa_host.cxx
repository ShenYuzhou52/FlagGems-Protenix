// FP32 eager SDPA. Use the existing ATen GEMM and FlagGems safe softmax
// routes without scaling the inputs by one or allocating a separate bias sum.
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/_safe_softmax.h>
#include <ATen/ops/matmul.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <map>
#include <memory>

namespace {
using c10::DispatchKey;
int device_index = -1;
struct Registration {
  c10::SafeKernelFunction fallback;
  torch::Library library;
  Registration(const c10::OperatorHandle& op, DispatchKey key)
      : fallback(op.getComputedKernelForDispatchKey(key)),
        library(torch::Library::IMPL, "aten", key, __FILE__, __LINE__) {
  }
};
std::unique_ptr<Registration> registrations[2];
std::string error;

using Compile = uintptr_t (*)(int);
Compile compiler = nullptr;
std::map<int, const void*> functions;
std::mutex mutex;
const void* resolve(int width) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = functions.find(width);
    if (it != functions.end()) return it->second;
  }
  const auto fn = compiler(width);
  TORCH_CHECK(fn, "Unable to compile bias softmax");
  std::lock_guard<std::mutex> lock(mutex);
  return functions.emplace(width, reinterpret_cast<const void*>(fn)).first->second;
}

bool supported(const at::Tensor& x, const at::Device& device) {
  return x.device() == device && x.scalar_type() == at::kFloat && x.layout() == at::kStrided &&
         !x.is_nested() && !x.has_names() && !x.is_neg() && x.numel() > 0 && x.numel() < (1LL << 31) &&
         x.stride(-1) == 1;
}

bool eligible(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& bias) {
  const auto rank = q.dim();
  if ((rank != 3 && rank != 4) || k.dim() != rank || v.dim() != rank || bias.dim() != rank ||
      q.get_device() != device_index || !supported(q, q.device()) || !supported(k, q.device()) ||
      !supported(v, q.device()) || !q.is_contiguous() || !k.sizes().equals(v.sizes()) ||
      q.size(-1) != k.size(-1) || bias.device() != q.device() || bias.scalar_type() != at::kFloat ||
      bias.layout() != at::kStrided || bias.is_nested() || bias.has_names() || bias.is_neg() ||
      bias.size(-2) != q.size(-2) || bias.size(-1) != k.size(-2) || k.size(-2) > 512 ||
      q.numel() / q.size(-1) * k.size(-2) >= (1LL << 31))
    return false;
  for (int i = 0; i < rank - 2; ++i)
    if (q.size(i) != k.size(i)) return false;
  if (rank == 3)
    return q.size(-1) == 32 && k.is_contiguous() && v.is_contiguous() && bias.is_contiguous() &&
           bias.size(0) == q.size(0);
  return q.size(-1) == 48 && q.size(-2) == k.size(-2) && bias.size(0) == 1 && bias.size(1) == q.size(1) &&
         bias.stride(1) == 1 && k.transpose(1, 2).is_contiguous() && v.transpose(1, 2).is_contiguous();
}

// This host launcher only writes the fresh, private QK buffer. The mask
// may have been produced on another stream.
bool launch_bias_softmax(const at::Tensor& scores, const at::Tensor& bias) {
  auto plain = [](const at::Tensor& t) {
    auto fmt = at_npu::native::get_npu_format(t);
    return (fmt == 0 || fmt == 2) && uintptr_t(t.data_ptr()) % 16 == 0;
  };
  if (!scores.is_contiguous() || !plain(scores) || !plain(bias)) return false;
  c10::OptionalDeviceGuard guard(scores.device());
  const int width = scores.size(-1);
  const int rows = scores.numel() / width;
  auto fn = resolve(width);
  auto stream = c10_npu::getCurrentNPUStream(device_index);
  c10_npu::NPUCachingAllocator::recordStream(bias.storage().data_ptr(), stream);
  std::vector<std::vector<int64_t>> shapes = {scores.sizes().vec(), bias.sizes().vec()};
  std::vector<int> kinds = {0, 0};
  _launch("_denoise_bias_softmax_kernel",
          fn,
          stream.stream(false),
          48,
          1,
          1,
          shapes,
          kinds,
          scores.data_ptr(),
          bias.data_ptr(),
          rows);
  return true;
}

// ATen composition boundary. Both matrix products retain their existing
// backend selection and are counted by their actual kernel names.
template <int slot>
void attention(const c10::OperatorHandle& op, c10::DispatchKeySet keys, c10::Stack* stack) {
  const auto start = stack->size() - 8;
  const auto* args = stack->data() + start;
  if (!at::GradMode::is_enabled() && args[3].isTensor() && args[4].toDouble() == 0.0 && !args[5].toBool() &&
      args[6].isDouble() && args[6].toDouble() == 1.0 && !args[7].toBool()) {
    const auto& q = args[0].toTensor();
    const auto& k = args[1].toTensor();
    const auto& v = args[2].toTensor();
    const auto& bias = args[3].toTensor();
    if (eligible(q, k, v, bias)) {
      auto scores = at::matmul(q, k.transpose(-1, -2));
      if (q.dim() != 3 || !launch_bias_softmax(scores, bias)) {
        // Broadcast/strided mask: use the vendor bias fallback and
        // the registered FlagGems safe softmax.
        scores.add_(bias);
        scores = at::_safe_softmax(scores, -1, std::nullopt);
      }
      auto out = at::matmul(scores, v);
      stack->resize(start);
      stack->emplace_back(std::move(out));
      return;
    }
  }
  registrations[slot]->fallback.callBoxed(op, keys, stack);
}
}  // namespace

extern "C" void disable_attention() {
  registrations[1].reset();
  registrations[0].reset();
  functions.clear();
}
extern "C" const char* enable_attention(int device, Compile callback) {
  if (registrations[0]) return "Attention already registered";
  try {
    TORCH_CHECK(callback, "Invalid attention registration");
    device_index = device;
    compiler = callback;
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow("aten::scaled_dot_product_attention", "");
    registrations[0] = std::make_unique<Registration>(op, DispatchKey::PrivateUse1);
    registrations[1] = std::make_unique<Registration>(op, DispatchKey::AutogradPrivateUse1);
    registrations[0]->library.impl("scaled_dot_product_attention",
                                   torch::CppFunction::makeFromBoxedFunction<&attention<0>>());
    registrations[1]->library.impl("scaled_dot_product_attention",
                                   torch::CppFunction::makeFromBoxedFunction<&attention<1>>());
    return nullptr;
  } catch (const std::exception& ex) {
    disable_attention();
    error = ex.what();
    return error.c_str();
  }
}
