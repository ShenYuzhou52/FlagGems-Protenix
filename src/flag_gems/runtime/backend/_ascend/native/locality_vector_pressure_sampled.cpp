#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty_strided.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <dlfcn.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace {
using Launch = int (*)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
Launch launch_kernel = nullptr;
void *device_function = nullptr;
void *prefetch_function = nullptr;
int device_index = -1;
size_t device_capacity = 0;
std::string error;
std::unique_ptr<torch::Library> registration;
std::array<std::unique_ptr<c10::SafeKernelFunction>, 26> originals;
enum Slot {
  Add,
  AddIn,
  Mul,
  MulIn,
  Scalar,
  Silu,
  Sigmoid,
  SigmoidIn,
  Div,
  DivScalar,
  Neg,
  Sub,
  Copy,
  Clone,
  Zero,
  Fill,
  SiluIn,
  PadRows,
  SigmoidBack,
  NativeNorm,
  NormBack,
  SoftBack,
  SiluBack,
  SumColumns,
  DivIn,
  DivInScalar
};
struct Arguments {
  void *a, *b, *out;
  uint32_t size, periodA, periodB;
  float scalar;
  uint32_t op;
  void *overflow_status;
};
static_assert(sizeof(Arguments) == 56);

bool training_mode = false;
bool standard(const at::Tensor &x) {
  if (!x.defined() || x.layout() != at::kStrided || x.is_nested() || x.has_names() ||
      x.scalar_type() != at::kFloat || x.device().type() != c10::DeviceType::PrivateUse1 ||
      x.get_device() != device_index || !x.is_non_overlapping_and_dense() || x.is_neg() || x.numel() == 0 ||
      x.numel() > std::numeric_limits<uint32_t>::max() - 4096 || x.numel() % 8 ||
      uintptr_t(x.data_ptr()) % 32 || x._fw_grad(0).defined())
    return false;
  int format = at_npu::native::get_npu_format(x);
  // Flat attention heads may still carry the unblocked 5-D base format.
  return format == 0 || format == 2 ||
         ((training_mode || !at::GradMode::is_enabled()) && x.dim() >= 3 && format == ACL_FORMAT_NCDHW);
}

bool suffix_broadcast(const at::Tensor &small, const at::Tensor &large) {
  if (small.dim() > large.dim()) return false;
  bool repeated = false;
  for (int s = small.dim() - 1, l = large.dim() - 1; s >= 0; --s, --l) {
    if (small.size(s) == 1)
      repeated |= large.size(l) != 1;
    else if (repeated || small.size(s) != large.size(l))
      return false;
  }
  return large.numel() % small.numel() == 0;
}

bool overlaps(const at::Tensor &a, const at::Tensor &b) {
  auto left = uintptr_t(a.data_ptr()), right = uintptr_t(b.data_ptr());
  if (left == right && a.sizes() == b.sizes()) return false;
  return left < right + b.nbytes() && right < left + a.nbytes();
}

at::Tensor submit(const at::Tensor &a, const at::Tensor &b, uint32_t op, float scalar, bool inplace) {
  const auto &large = a.numel() >= b.numel() ? a : b;
  c10::OptionalDeviceGuard guard(a.device());
  auto stream = c10_npu::getCurrentNPUStream(device_index);
  // Bound the interval between pressure checks by tensor traffic and capacity.
  thread_local size_t bytes_since_pressure_check = 0;
  bytes_since_pressure_check += large.nbytes();
  if (bytes_since_pressure_check >= device_capacity / 64) {
    bytes_since_pressure_check = 0;
    const auto stats = c10_npu::NPUCachingAllocator::getDeviceStats(device_index);
    if (stats.allocated_bytes[0].current > int64_t(device_capacity * 3 / 4)) {
      stream.stream();
    }
  }
  at::Tensor out;
  if (inplace) {
    out = op == 6 ? b : a;
  } else if (large.is_contiguous()) {
    out = at_npu::native::OpPreparation::apply_tensor_without_format(large, large.sizes());
  } else {
    out = at::empty_strided(large.sizes(), large.strides(), large.options());
  }
  auto raw = stream.stream(false);
  uint32_t n = large.numel(), pa = a.numel(), pb = b.numel(), period = std::min(pa, pb);
  uint32_t tile = period < n && period <= 4096 ? 4096 / period * period : 4096;
  uint32_t tasks = period <= 4096 ? (n + tile - 1) / tile : n / period * ((period + tile - 1) / tile);
  uint32_t blocks = std::min(48u, tasks);
  Arguments args {a.data_ptr(), b.data_ptr(), out.data_ptr(), n, pa, pb, scalar, op, nullptr};
  const bool fast = prefetch_function && pa == pb && n >= (64u << 10) &&
                    n <= ((training_mode ? 8u : 32u) << 20) &&
                    (op == 1 || op == 3 || op == 4 || op == 6 || (op == 0 && scalar == 1.f));
  void *kernel = fast ? prefetch_function : device_function;
  // Queue ownership retains tensor storage until the current-stream launch is submitted.
  auto run = [=, keep_a = a, keep_b = b, keep_out = out]() mutable -> int {
    return launch_kernel(kernel, blocks, raw, nullptr, &args, sizeof(args), nullptr, 0);
  };
  at_npu::native::OpCommand::RunOpApiV3(fast ? "gems_prefetch_vector_0" : "gems_locality_vector_0",
                                        run,
                                        false);
  return out;
}

template <int slot, class... Args>
at::Tensor fallback(c10::DispatchKeySet keys, Args &&...args) {
  c10::Stack stack;
  (stack.emplace_back(std::forward<Args>(args)), ...);
  originals[slot]->callBoxed(originals[slot]->opHandle(), keys, &stack);
  return std::move(stack.back()).toTensor();
}

using RowLayout = std::array<int64_t, 16>;
using RowCompiler = uintptr_t (*)(const int64_t *);
RowCompiler rows_compiler = nullptr;
std::map<RowLayout, uintptr_t> row_cache;
std::mutex row_lock;

#include "train_reduce.h"

// The list kernels use the reduction launcher and its layout guards.
#include "gradient_lists.h"

bool supported_row(const at::Tensor &t) {
  if (!t.defined() || t.is_nested() || t.has_names() || t.is_neg() || t.layout() != at::kStrided ||
      t.device().type() != c10::DeviceType::PrivateUse1 || t.get_device() != device_index ||
      t.scalar_type() != at::kFloat || uintptr_t(t.data_ptr()) % 16 || t._fw_grad(0).defined() ||
      t.dim() < 2 || t.dim() > 5 || t.numel() <= 0 || t.numel() > (48 << 20))
    return false;
  int fmt = at_npu::native::get_npu_format(t);
  return fmt == 0 || fmt == 2 || ((training_mode || !at::GradMode::is_enabled()) && fmt == ACL_FORMAT_NCDHW);
}

at::Tensor run_rows(const at::Tensor &a,
                    const at::Tensor &b,
                    const RowLayout &desc,
                    const std::vector<int64_t> &shape,
                    float scalar,
                    const at::Tensor *dst) {
  c10::OptionalDeviceGuard guard(a.device());
  uintptr_t fn = 0;
  {
    std::unique_lock<std::mutex> lock(row_lock);
    auto it = row_cache.find(desc);
    if (it != row_cache.end())
      fn = it->second;
    else {
      lock.unlock();
      auto f = rows_compiler(desc.data());
      lock.lock();
      fn = row_cache.emplace(desc, f).first->second;
    }
  }
  if (!fn) return {};
  auto y = dst ? *dst : at_npu::native::OpPreparation::apply_tensor_without_format(a, shape);
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto call = [=]() -> int {
    struct Args {
      void *control, *lock, *workspace, *x, *w, *out;
      float value;
      int32_t grid[3];
    };
    static_assert(sizeof(Args) == 64);
    Args args {
        nullptr,
        nullptr,
        nullptr,
        a.data_ptr(),
        b.data_ptr(),
        y.data_ptr(),
        scalar,
        {48, 1, 1}
    };
    static void *lib = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    using Get = int (*)(uint64_t *, uint32_t *);
    using Run = int (*)(const void *, uint32_t, void *, uint32_t, void *, void *);
    static auto ctrl = reinterpret_cast<Get>(dlsym(lib, "rtGetC2cCtrlAddr"));
    static auto launch = reinterpret_cast<Run>(dlsym(lib, "rtKernelLaunch"));
    if (!ctrl || !launch) return -1;
    uint64_t ptr = 0;
    uint32_t len = 0;
    int rc = ctrl(&ptr, &len);
    if (rc) return rc;
    args.control = reinterpret_cast<void *>(ptr);
    return launch(reinterpret_cast<const void *>(fn), 48, &args, sizeof(args), nullptr, raw);
  };
  at_npu::native::OpCommand::RunOpApiV3("_strided_rows", call, false);
  return y;
}

void pad_rows(const c10::OperatorHandle &h, c10::DispatchKeySet keys, c10::Stack *st) {
  auto idx = st->size() - 3;
  auto *args = st->data() + idx;
  auto fail = [&]() { originals[PadRows]->callBoxed(h, keys, st); };
  auto x = args[0].toTensor();
  if (!rows_compiler || !supported_row(x) || x.dim() < 3 || x.dim() > 4 || x.size(-1) < 16 ||
      x.size(-1) > 256 || x.stride(-1) != 1 || !x.is_non_overlapping_and_dense() || !args[1].isIntList() ||
      !args[2].toScalar().isFloatingPoint() || args[2].toScalar().toDouble() != 0)
    return fail();
  auto pad = args[1].toIntList();
  if (pad.size() != 4 || pad.get(0) != 0 || pad.get(1) != 0 || pad.get(2) < 0 || pad.get(3) < 0 ||
      pad.get(2) > 512 || pad.get(3) > 512)
    return fail();
  int left = pad.get(2), right = pad.get(3);
  if (!(left + right)) return fail();
  auto shape = x.sizes().vec();
  shape[x.dim() - 2] += left + right;
  if (x.numel() / x.size(-2) * shape[x.dim() - 2] > (48 << 20)) return fail();
  RowLayout desc {};
  desc[0] = 13;
  for (int i = 0; i < 5; ++i) {
    int j = i + x.dim() - 5;
    desc[i + 1] = j < 0 ? 1 : shape[j];
    desc[i + 6] = j < 0 || x.size(j) == 1 ? 0 : x.stride(j);
  }
  desc[11] = left;
  desc[12] = x.size(-2);
  auto y = run_rows(x, x, desc, shape, 0.f, nullptr);
  if (!y.defined()) return fail();
  st->resize(idx);
  st->emplace_back(y);
}

at::Tensor strided(
    const at::Tensor &a, const at::Tensor &b, int op, float scalar, const at::Tensor *dst = nullptr) {
  if (!rows_compiler || !supported_row(a) || !supported_row(b) || a.dim() != b.dim()) return {};
  if (!training_mode && !dst && (a.sizes() != b.sizes() || (a.stride(-1) != 1 || b.stride(-1) != 1)))
    return {};
  if (a.stride(-1) > 4 || b.stride(-1) > (dst ? 16 : 4)) return {};
  if (op != 12 && a.is_contiguous() && b.is_contiguous() && a.sizes() == b.sizes()) return {};
  if (op != 12 && a.size(-1) != b.size(-1) && !training_mode) return {};
  RowLayout desc {};
  desc[0] = op;
  std::vector<int64_t> shape(a.dim());
  int64_t bytes_a = 1, bytes_b = 1, count = 1;
  for (int i = 0; i < 5; ++i) {
    int j = i + a.dim() - 5;
    if (j < 0) {
      desc[i + 1] = 1;
      continue;
    }
    auto x = a.size(j), y = b.size(j);
    if (x != y && x != 1 && y != 1) return {};
    shape[j] = desc[i + 1] = std::max(x, y);
    desc[i + 6] = x == 1 ? 0 : a.stride(j);
    desc[i + 11] = y == 1 ? 0 : b.stride(j);
    if (desc[i + 6] > (48 << 20) || desc[i + 11] > (48 << 20)) return {};
    bytes_a += (x - 1) * desc[i + 6];
    bytes_b += (y - 1) * desc[i + 11];
    count *= shape[j];
    if (count > (48 << 20)) return {};
  }
  if (count < 512 || bytes_a > (48 << 20) || bytes_b > (48 << 20) || shape.back() < 8 || shape.back() > 2048)
    return {};
  return run_rows(a, b, desc, shape, scalar, dst);
}

at::Tensor sigmoid_grad(c10::DispatchKeySet keys, const at::Tensor &g, const at::Tensor &y) {
  if (g.sizes() == y.sizes() && g.numel() > 0 && g.is_contiguous() && y.is_contiguous()) {
    auto r = strided(g, y, 12, 0.f);
    if (r.defined()) return r;
  }
  return fallback<SigmoidBack>(keys, g, y);
}

using NormCompiler = uintptr_t (*)(int, int, int, double);
NormCompiler norm_compiler = nullptr;
std::map<std::tuple<int, int, int, double>, uintptr_t> norms;
void native_norm(const c10::OperatorHandle &handle, c10::DispatchKeySet keys, c10::Stack *stack) {
  auto &call = *stack;
  auto idx = call.size() - 5;
  const auto &x = call[idx].toTensor();
  auto shape = call[idx + 1].toIntList();
  const auto &wv = call[idx + 2], &bv = call[idx + 3];
  auto eps = call[idx + 4].toDouble();
  auto fail = [&]() { originals[NativeNorm]->callBoxed(handle, keys, stack); };
  if (!norm_compiler || !standard(x) || !x.is_contiguous() || x.dim() < 2 || shape.size() != 1 ||
      shape.get(0) != x.size(-1) || x.size(-1) < 16 || x.size(-1) > 2048 || x.size(-1) % 8 ||
      x.numel() > (1 << 29) || !std::isfinite(eps) || eps <= 0)
    return fail();
  bool affine = wv.isTensor(), shift = bv.isTensor();
  auto w = affine ? wv.toTensor() : x;
  auto b = shift ? bv.toTensor() : x;
  auto ok = [&](const at::Tensor &p) {
    return standard(p) && p.is_contiguous() && p.dim() == 1 && p.size(0) == x.size(-1);
  };
  if ((affine && !ok(w)) || (shift && !ok(b))) return fail();
  int width = x.size(-1);
  auto key = std::make_tuple(width, int(affine), int(shift), eps);
  c10::OptionalDeviceGuard guard(x.device());
  uintptr_t fn;
  {
    std::unique_lock<std::mutex> lock(row_lock);
    auto it = norms.find(key);
    if (it == norms.end()) {
      lock.unlock();
      auto f = norm_compiler(width, affine, shift, eps);
      lock.lock();
      it = norms.emplace(key, f).first;
    }
    fn = it->second;
  }
  if (!fn) return fail();
  auto shape1 = x.sizes().vec();
  shape1.back() = 1;
  auto y = at_npu::native::OpPreparation::apply_tensor_without_format(x, x.sizes());
  auto mean = at_npu::native::OpPreparation::apply_tensor_without_format(x, shape1);
  auto rstd = at_npu::native::OpPreparation::apply_tensor_without_format(x, shape1);
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto run = [=]() -> int {
    struct Args {
      void *control, *lock, *workspace, *x, *w, *b, *y, *m, *r;
      int32_t rows, grid[3];
    };
    static_assert(sizeof(Args) == 88);
    Args args {
        nullptr,
        nullptr,
        nullptr,
        x.data_ptr(),
        w.data_ptr(),
        b.data_ptr(),
        y.data_ptr(),
        mean.data_ptr(),
        rstd.data_ptr(),
        int(x.numel() / width),
        {48, 1, 1}
    };
    static void *lib = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    using Get = int (*)(uint64_t *, uint32_t *);
    using Run = int (*)(const void *, uint32_t, void *, uint32_t, void *, void *);
    static auto ctrl = reinterpret_cast<Get>(dlsym(lib, "rtGetC2cCtrlAddr"));
    static auto launch = reinterpret_cast<Run>(dlsym(lib, "rtKernelLaunch"));
    if (!ctrl || !launch) return -1;
    uint64_t ptr = 0;
    uint32_t len = 0;
    int rc = ctrl(&ptr, &len);
    if (rc) return rc;
    args.control = reinterpret_cast<void *>(ptr);
    return launch(reinterpret_cast<const void *>(fn), 48, &args, sizeof(args), nullptr, raw);
  };
  at_npu::native::OpCommand::RunOpApiV3("_train_row_stats", run, false);
  call.resize(idx);
  call.emplace_back(y);
  call.emplace_back(mean);
  call.emplace_back(rstd);
}

template <int slot, int op, bool inplace = false>
at::Tensor binary(c10::DispatchKeySet keys,
                  const at::Tensor &a,
                  const at::Tensor &b,
                  const at::Scalar &alpha) {
  if ((!at::GradMode::is_enabled() || (!inplace && (op != 5 || training_mode))) && standard(a) &&
      standard(b) && !alpha.isBoolean() && !alpha.isComplex()) {
    const auto &large = a.numel() >= b.numel() ? a : b;
    bool valid = (a.sizes() == b.sizes() && a.strides() == b.strides()) ||
                 (a.is_contiguous() && b.is_contiguous() &&
                  ((a.numel() < b.numel() && suffix_broadcast(a, b)) ||
                   (b.numel() < a.numel() && suffix_broadcast(b, a))));
    if (inplace) valid = valid && a.sizes() == large.sizes() && !overlaps(a, b);
    if (valid) return submit(a, b, op, alpha.toFloat(), inplace);
  }
  if constexpr (!inplace && (op == 1 || op == 0)) {
    if (!alpha.isBoolean() && !alpha.isComplex() && alpha.toDouble() == 1.0) {
      auto y = strided(a, b, op, 1.f);
      if (y.defined()) return y;
    }
  }
  if constexpr (slot == Mul) {
    if (training_mode && transposed_matrix(a, b)) {
      c10::OptionalDeviceGuard guard(a.device());
      auto fn = reduce_plan(7, a.numel() / a.size(-1), a.size(-1));
      if (fn) {
        auto y = buffer(b, b.sizes());
        execute_reduction(fn, {a, b, a, a, a, y, y, y}, "_gems_tile_transpose");
        return y;
      }
    }
  }
  if constexpr (slot == Div || slot == Mul) {
    if ((training_mode || (!at::GradMode::is_enabled() && a.is_contiguous() && a.numel() >= 1024)) &&
        standard(a) && b.defined() && b.layout() == at::kStrided && b.device().is_cpu() && b.dim() == 0 &&
        !b.is_neg() && !b.requires_grad() &&
        (b.scalar_type() == at::kFloat || b.scalar_type() == at::kDouble)) {
      float value =
          b.scalar_type() == at::kFloat ? *b.const_data_ptr<float>() : float(*b.const_data_ptr<double>());
      return submit(a, a, slot == Div ? 8 : 2, value, false);
    }
  }
  if constexpr (slot == AddIn) {
    if (!training_mode && rows_compiler && !at::GradMode::is_enabled() && a.dim() == 4 && b.dim() == 4 &&
        a.is_contiguous() && a.size(1) == b.size(1) && b.size(0) == 1 && a.size(2) == b.size(2) &&
        a.size(3) == b.size(3) && b.stride(1) == 1 && b.stride(3) == a.size(1) &&
        (a.size(1) == 8 || a.size(1) == 16) && b.stride(2) == a.size(3) * a.size(1) && a.size(0) <= 16 &&
        !alpha.isBoolean() && !alpha.isComplex() && alpha.toDouble() == 1. && !a.is_alias_of(b)) {
      auto y = strided(a, b, 15, 1.f, &a);
      if (y.defined()) return y;
    }
  }
  if constexpr (slot == Div) {
    if (rows_compiler && !at::GradMode::is_enabled() && b.defined() && b.layout() == at::kStrided &&
        b.device().is_cpu() && b.dim() == 0 &&
        (b.scalar_type() == at::kFloat || b.scalar_type() == at::kDouble) && !b.is_neg() &&
        !b.requires_grad()) {
      auto y = strided(
          a,
          a,
          8,
          b.scalar_type() == at::kFloat ? *b.const_data_ptr<float>() : float(*b.const_data_ptr<double>()));
      if (y.defined()) return y;
    }
  }
  if constexpr (slot == Add || slot == AddIn || slot == Sub) return fallback<slot>(keys, a, b, alpha);
  return fallback<slot>(keys, a, b);
}

template <int slot, int op>
at::Tensor &binary_inplace(c10::DispatchKeySet keys,
                           at::Tensor &a,
                           const at::Tensor &b,
                           const at::Scalar &alpha) {
  binary<slot, op, true>(keys, a, b, alpha);
  return a;
}

// In-place scalar division is independent of logical strides on any dense
// permutation. Preserve the view and update only its own storage interval.
template <int slot>
void divide_dense(const c10::OperatorHandle &op, c10::DispatchKeySet keys, c10::Stack *stack) {
  const auto pos = stack->size() - 2;
  const auto &a = (*stack)[pos].toTensor();
  const auto &b = (*stack)[pos + 1];
  if (!at::GradMode::is_enabled() && !a.is_contiguous() && standard(a)) {
    float value = 0.f;
    if constexpr (slot == DivIn) {
      const auto &t = b.toTensor();
      if (t.device().is_cpu() && t.dim() == 0 && t.layout() == at::kStrided && !t.is_neg() &&
          !t.requires_grad() && (t.scalar_type() == at::kFloat || t.scalar_type() == at::kDouble)) {
        value =
            t.scalar_type() == at::kFloat ? *t.const_data_ptr<float>() : float(*t.const_data_ptr<double>());
      }
    } else {
      auto scalar = b.toScalar();
      if (scalar.isFloatingPoint()) value = scalar.toFloat();
    }
    if (std::isnormal(value)) {
      submit(a, a, 8, value, true);
      stack->pop_back();
      return;
    }
  }
  originals[slot]->callBoxed(op, keys, stack);
}

at::Tensor &multiply_inplace(c10::DispatchKeySet keys, at::Tensor &a, const at::Tensor &b) {
  binary<MulIn, 1, true>(keys, a, b, 1);
  return a;
}

template <int slot, int op>
at::Tensor plain_binary(c10::DispatchKeySet keys, const at::Tensor &a, const at::Tensor &b) {
  return binary<slot, op, slot == MulIn>(keys, a, b, 1);
}

template <int slot, int op>
at::Tensor unary(c10::DispatchKeySet keys, const at::Tensor &a) {
  if ((!at::GradMode::is_enabled() || (training_mode && (slot == Sigmoid || slot == Silu))) && standard(a))
    return submit(a, a, op, 1, (slot == SigmoidIn || slot == SiluIn));
  return fallback<slot>(keys, a);
}

at::Tensor &sigmoid_inplace(c10::DispatchKeySet keys, at::Tensor &a) {
  unary<SigmoidIn, 4>(keys, a);
  return a;
}

at::Tensor &copy_inplace(c10::DispatchKeySet keys,
                         at::Tensor &dst,
                         const at::Tensor &src,
                         bool non_blocking) {
  if (!at::GradMode::is_enabled() && standard(dst) && standard(src) && dst.sizes() == src.sizes() &&
      dst.strides() == src.strides() && !overlaps(dst, src)) {
    if (dst.data_ptr() != src.data_ptr()) submit(src, dst, 6, 0, true);
    return dst;
  }
  if (training_mode && !at::GradMode::is_enabled() && src.dim() == 2 && transposed_matrix(src, dst) &&
      src.data_ptr() != dst.data_ptr() && !overlaps(dst, src)) {
    c10::OptionalDeviceGuard guard(src.device());
    auto fn = reduce_plan(6, src.size(0), src.size(1));
    if (fn) {
      execute_reduction(fn, {src, src, src, src, src, dst, dst, dst}, "_gems_tile_transpose");
      return dst;
    }
  }
  if (!training_mode && rows_compiler && !at::GradMode::is_enabled() && dst.dim() == 4 && src.dim() == 4 &&
      dst.size(0) == 1 && dst.size(1) == 1 && dst.sizes() == src.sizes() && dst.stride(-1) == 1 &&
      dst.size(-1) >= 8 && dst.size(-1) <= 2048 && dst.stride(-2) >= dst.size(-1) &&
      dst.stride(-2) <= (1 << 16) && dst.size(-2) <= 32768 && dst.size(-2) * dst.stride(-2) < (1 << 28) &&
      src.stride(-2) == 0 && src.stride(-1) == 0 && !src.is_alias_of(dst) && supported_row(src) &&
      supported_row(dst)) {
    RowLayout desc {14, 1, 1, 1, dst.size(-2), dst.size(-1), 0, 0, 0, 0, 0, 0, 0, 0, dst.stride(-2), 1};
    auto result = run_rows(src, dst, desc, dst.sizes().vec(), 0.f, &dst);
    if (result.defined()) return dst;
  }
  fallback<Copy>(keys, dst, src, non_blocking);
  return dst;
}

at::Tensor clone_tensor(c10::DispatchKeySet keys,
                        const at::Tensor &src,
                        std::optional<at::MemoryFormat> memory_format) {
  bool preserve = !memory_format || *memory_format == at::MemoryFormat::Preserve ||
                  (*memory_format == at::MemoryFormat::Contiguous && src.is_contiguous());
  if (standard(src) && preserve) return submit(src, src, 6, 0, false);
  if (memory_format && *memory_format == at::MemoryFormat::Contiguous && !src.is_contiguous()) {
    auto y = strided(src, src, 6, 0.f);
    if (y.defined()) return y;
  }
  auto format = memory_format ? c10::IValue(int64_t(*memory_format)) : c10::IValue();
  return fallback<Clone>(keys, src, format);
}

at::Tensor &zero(c10::DispatchKeySet keys, at::Tensor &dst) {
  if (!at::GradMode::is_enabled() && standard(dst))
    submit(dst, dst, 10, 0, true);
  else
    fallback<Zero>(keys, dst);
  return dst;
}

at::Tensor &fill(c10::DispatchKeySet keys, at::Tensor &dst, const at::Scalar &value) {
  if (!at::GradMode::is_enabled() && standard(dst) && !value.isComplex())
    submit(dst, dst, 10, value.toFloat(), true);
  else
    fallback<Fill>(keys, dst, value);
  return dst;
}

at::Tensor &silu_inplace(c10::DispatchKeySet keys, at::Tensor &a) {
  unary<SiluIn, 3>(keys, a);
  return a;
}

template <int slot, int op>
at::Tensor scalar(c10::DispatchKeySet keys, const at::Tensor &a, const at::Scalar &value) {
  if ((!at::GradMode::is_enabled() || op == 2) && standard(a) && !value.isBoolean() && !value.isComplex())
    return submit(a, a, op, value.toFloat(), false);
  return fallback<slot>(keys, a, value);
}
}  // namespace

extern "C" void disable_vector_lists() {
  batch_lib.reset();
  for (auto &x : batches) x.reset();
}
extern "C" const char *enable_vector_lists() {
  try {
    TORCH_CHECK(!batch_lib);
    batch_lib = std::make_unique<torch::Library>(torch::Library::IMPL,
                                                 "aten",
                                                 c10::DispatchKey::PrivateUse1,
                                                 __FILE__,
                                                 __LINE__);
    add_list<0>("_foreach_mul_", "Tensor");
    add_list<1>("_foreach_add", "List");
    add_list<2>("_foreach_lerp_", "Scalar");
    add_list<3>("_foreach_mul_", "Scalar");
    add_list<4>("_foreach_addcmul_", "Scalar");
    add_list<5>("_foreach_sqrt", "");
    add_list<6>("_foreach_div_", "ScalarList");
    add_list<7>("_foreach_add_", "Scalar");
    add_list<8>("_foreach_addcdiv_", "ScalarList");
    return nullptr;
  } catch (const std::exception &ex) {
    disable_vector_lists();
    error = ex.what();
    return error.c_str();
  }
}
extern "C" void set_reductions(Reducer fn) {
  reducer = fn;
}
extern "C" void set_prefetch(uintptr_t fn) {
  prefetch_function = reinterpret_cast<void *>(fn);
}
extern "C" void set_norm(NormCompiler compiler) {
  norm_compiler = compiler;
}
extern "C" void set_rows(RowCompiler compiler) {
  rows_compiler = compiler;
}
extern "C" void disable_locality_vector() {
  training_mode = false;
  reducer = nullptr;
  reductions.clear();
  norms.clear();
  norm_compiler = nullptr;
  rows_compiler = nullptr;
  row_cache.clear();
  registration.reset();
  for (auto &original : originals) original.reset();
  device_function = nullptr;
  prefetch_function = nullptr;
  device_index = -1;
}
static const char *install_vector(int device, uintptr_t function, bool training) {
  try {
    TORCH_CHECK(!registration && function);
    training_mode = training;
    static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    launch_kernel = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
    TORCH_CHECK(launch_kernel);
    device_function = reinterpret_cast<void *>(function);
    device_index = device;
    size_t free_bytes = 0;
    TORCH_CHECK(aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &device_capacity) == ACL_SUCCESS);
    const char *names[] = {"add",
                           "add_",
                           "mul",
                           "mul_",
                           "mul",
                           "silu",
                           "sigmoid",
                           "sigmoid_",
                           "div",
                           "div",
                           "neg",
                           "sub",
                           "copy_",
                           "clone",
                           "zero_",
                           "fill_",
                           "silu_",
                           "constant_pad_nd",
                           "sigmoid_backward",
                           "native_layer_norm",
                           "native_layer_norm_backward",
                           "_softmax_backward_data",
                           "silu_backward",
                           "sum",
                           "div_",
                           "div_"};
    const char *overloads[] = {"Tensor", "Tensor", "Tensor", "Tensor", "Scalar", "", "", "",
                               "Tensor", "Scalar", "",       "Tensor", "",       "", "", "Scalar",
                               "",       "",       "",       "",       "",       "", "", "dim_IntList",
                               "Tensor", "Scalar"};
    for (size_t i = 0; i < originals.size(); ++i) {
      if (training_mode ? i >= DivIn : (i >= SigmoidBack && i < DivIn)) continue;
      auto handle = c10::Dispatcher::singleton().findSchemaOrThrow((std::string("aten::") + names[i]).c_str(),
                                                                   overloads[i]);
      originals[i] = std::make_unique<c10::SafeKernelFunction>(
          handle.getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1));
    }
    registration = std::make_unique<torch::Library>(torch::Library::IMPL,
                                                    "aten",
                                                    c10::DispatchKey::PrivateUse1,
                                                    __FILE__,
                                                    __LINE__);
    if (training_mode) {
      registration->impl("native_layer_norm_backward",
                         torch::CppFunction::makeFromBoxedFunction<&norm_backward>());
      registration->impl("_softmax_backward_data",
                         torch::CppFunction::makeFromBoxedFunction<&grad_rows<SoftBack, 1>>());
      registration->impl("silu_backward",
                         torch::CppFunction::makeFromBoxedFunction<&grad_rows<SiluBack, 2>>());
      registration->impl("sum.dim_IntList", torch::CppFunction::makeFromBoxedFunction<&sum_columns>());
      registration->impl("native_layer_norm", torch::CppFunction::makeFromBoxedFunction<&native_norm>());
      registration->impl("sigmoid_backward", torch::CppFunction::makeFromUnboxedFunction(&sigmoid_grad));
    }
    if (!training_mode) {
      registration->impl("div_.Tensor", torch::CppFunction::makeFromBoxedFunction<&divide_dense<DivIn>>());
      registration->impl("div_.Scalar",
                         torch::CppFunction::makeFromBoxedFunction<&divide_dense<DivInScalar>>());
    }
    registration->impl("constant_pad_nd", torch::CppFunction::makeFromBoxedFunction<&pad_rows>());
    registration->impl("add.Tensor", torch::CppFunction::makeFromUnboxedFunction(&binary<Add, 0>));
    registration->impl("add_.Tensor", torch::CppFunction::makeFromUnboxedFunction(&binary_inplace<AddIn, 0>));
    registration->impl("mul.Tensor", torch::CppFunction::makeFromUnboxedFunction(&plain_binary<Mul, 1>));
    registration->impl("mul_.Tensor", torch::CppFunction::makeFromUnboxedFunction(&multiply_inplace));
    registration->impl("mul.Scalar", torch::CppFunction::makeFromUnboxedFunction(&scalar<Scalar, 2>));
    registration->impl("silu", torch::CppFunction::makeFromUnboxedFunction(&unary<Silu, 3>));
    registration->impl("sigmoid", torch::CppFunction::makeFromUnboxedFunction(&unary<Sigmoid, 4>));
    registration->impl("sigmoid_", torch::CppFunction::makeFromUnboxedFunction(&sigmoid_inplace));
    registration->impl("div.Tensor", torch::CppFunction::makeFromUnboxedFunction(&plain_binary<Div, 5>));
    registration->impl("div.Scalar", torch::CppFunction::makeFromUnboxedFunction(&scalar<DivScalar, 8>));
    registration->impl("neg", torch::CppFunction::makeFromUnboxedFunction(&unary<Neg, 9>));
    registration->impl("sub.Tensor", torch::CppFunction::makeFromUnboxedFunction(&binary<Sub, 7>));
    registration->impl("copy_", torch::CppFunction::makeFromUnboxedFunction(&copy_inplace));
    registration->impl("clone", torch::CppFunction::makeFromUnboxedFunction(&clone_tensor));
    registration->impl("zero_", torch::CppFunction::makeFromUnboxedFunction(&zero));
    registration->impl("fill_.Scalar", torch::CppFunction::makeFromUnboxedFunction(&fill));
    registration->impl("silu_", torch::CppFunction::makeFromUnboxedFunction(&silu_inplace));
    return nullptr;
  } catch (const std::exception &exception) {
    error = exception.what();
    disable_locality_vector();
    return error.c_str();
  }
}

extern "C" const char *enable_locality_vector(int device, uintptr_t function) {
  return install_vector(device, function, false);
}
extern "C" const char *enable_training_vector(int device, uintptr_t function) {
  return install_vector(device, function, true);
}
