#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/DeviceGuard.h>
#include <dlfcn.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace {
struct Kernel {
  uintptr_t fn;
  int blocks, bytes;
  std::string symbol;
};
using Key = std::array<int64_t, 4>;
std::map<Key, Kernel> routes;
std::mutex routes_mutex;
using Compile = int (*)(int64_t, int64_t, int64_t, int);
Compile compile_kernel = nullptr;
bool resolve(const Key &key, Kernel &kernel) {
  {
    std::lock_guard<std::mutex> lock(routes_mutex);
    auto it = routes.find(key);
    if (it != routes.end()) {
      kernel = it->second;
      return true;
    }
  }
  // The compiler accepts every supported shape. This map only caches compiled code.
  if (!compile_kernel || compile_kernel(key[0], key[1], key[2], key[3])) return false;
  std::lock_guard<std::mutex> lock(routes_mutex);
  auto it = routes.find(key);
  if (it == routes.end()) return false;
  kernel = it->second;
  return true;
}
using Launch = int (*)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
Launch launch_kernel = nullptr;
int device_index = -1;
std::string error;
struct Registration {
  c10::SafeKernelFunction fallback;
  torch::Library library;
  Registration(const c10::OperatorHandle &h, c10::DispatchKey key)
      : fallback(h.getComputedKernelForDispatchKey(key)),
        library(torch::Library::IMPL, "aten", key, __FILE__, __LINE__) {
  }
};
std::unique_ptr<Registration> regs[3];
bool dense(const at::Tensor &t, bool transposed = false, bool head = false) {
  if (!t.defined() || t.device().type() != c10::DeviceType::PrivateUse1 || t.is_nested() ||
      t.layout() != at::kStrided || t.scalar_type() != at::kFloat || t.get_device() != device_index ||
      (!transposed && !t.is_contiguous()) || t.is_neg() || t.has_names() || uintptr_t(t.data_ptr()) % 512 ||
      t._fw_grad(0).defined())
    return false;
  int fmt = at_npu::native::get_npu_format(t);
  // A flattened 5-D base tensor can retain NCDHW. Like ND it is unblocked.
  // Restrict this extension to rank-three heads with an explicit stride check.
  return fmt == 0 || fmt == 2 || (head && t.dim() == 3 && fmt == ACL_FORMAT_NCDHW);
}
bool valid(const at::Tensor &x, const at::Tensor &w) {
  if (x.is_nested() || w.is_nested() || x.dim() < 2 || w.dim() != 2 || x.size(-1) != w.size(0) ||
      w.size(0) < 8 || w.size(1) < (regs[2] ? 4 : 8) || x.numel() / w.size(0) < 8 || !dense(x) ||
      !dense(w, true))
    return false;
  return w.is_contiguous() || (w.stride(0) == 1 && w.stride(1) == w.size(0));
}

void product(const Kernel &k, const at::Tensor &x, const at::Tensor &w, const at::Tensor &out) {
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto run = [=]() -> int {
    std::array<uintptr_t, 32> args {uintptr_t(x.data_ptr()),
                                    uintptr_t(w.data_ptr()),
                                    uintptr_t(out.data_ptr())};
    return launch_kernel(reinterpret_cast<void *>(k.fn),
                         k.blocks,
                         raw,
                         nullptr,
                         args.data(),
                         k.bytes,
                         nullptr,
                         0);
  };
  at_npu::native::OpCommand::RunOpApiV3(k.symbol, run, false);
}

using Layout = std::array<int64_t, 13>;
struct Head {
  uintptr_t fn;
  uint32_t grid, blocks;
};
using CompileHead = int (*)(const int64_t *, Head *);
CompileHead compile_head = nullptr;
std::map<Layout, Head> heads;
bool head_shape(const at::Tensor &a, const at::Tensor &b) {
  if (!compile_head || a.is_nested() || b.is_nested() || (a.dim() != 4 && a.dim() != 3) ||
      b.dim() != a.dim() || a.size(-1) != b.size(-2) ||
      !a.sizes().slice(0, a.dim() - 2).equals(b.sizes().slice(0, b.dim() - 2)) || !dense(a, true, true) ||
      !dense(b, true, true) || !a.is_non_overlapping_and_dense() || !b.is_non_overlapping_and_dense())
    return false;
  auto m = a.size(-2), k = a.size(-1), n = b.size(-1);
  if (std::min({m, k, n}) > 64 &&
      (std::min(a.stride(-1), a.stride(-2)) > 1 || std::min(b.stride(-1), b.stride(-2)) > 1))
    return false;
  return a.numel() > 0 && std::min({m, k, n}) >= 16 && std::min({m, k, n}) <= (regs[2] ? 128 : 64) &&
         std::max({m, k, n}) <= 2048 && std::max({a.numel(), b.numel(), a.numel() / k * n}) <= (48LL << 20);
}

bool plan_head(const at::Tensor &a, const at::Tensor &b, bool ta, bool tb, Head &out) {
  Layout layout {a.dim() == 3 ? 1 : a.size(0),
                 a.size(-3),
                 a.size(ta ? -1 : -2),
                 a.size(ta ? -2 : -1),
                 b.size(tb ? -2 : -1),
                 a.dim() == 3 ? a.numel() : a.stride(0),
                 a.stride(-3),
                 a.stride(ta ? -1 : -2),
                 a.stride(ta ? -2 : -1),
                 b.dim() == 3 ? b.numel() : b.stride(0),
                 b.stride(-3),
                 b.stride(tb ? -1 : -2),
                 b.stride(tb ? -2 : -1)};
  {
    std::lock_guard<std::mutex> lock(routes_mutex);
    auto it = heads.find(layout);
    if (it != heads.end()) {
      out = it->second;
      return out.fn != 0;
    }
  }
  Head found {};
  if (compile_head(layout.data(), &found) || !found.grid || !found.blocks) found = {};
  std::lock_guard<std::mutex> lock(routes_mutex);
  out = heads.emplace(layout, found).first->second;
  return out.fn != 0;
}

at::Tensor run_head(Head h, const at::Tensor &a, const at::Tensor &b, at::IntArrayRef sizes) {
  c10::OptionalDeviceGuard guard(a.device());
  auto y = at_npu::native::OpPreparation::apply_tensor_without_format(a, sizes);
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto call = [=]() -> int {
    // Triton Ascend 3.5 three-pointer launcher, blockified Cube grid.
    // Only compiled kernels with no workspace or lock are admitted.
    struct Args {
      void *control, *lock, *workspace, *x, *w, *out;
      int32_t grid[3];
    } __attribute__((packed));
    static_assert(sizeof(Args) == 60);
    Args args {
        nullptr,
        nullptr,
        nullptr,
        a.data_ptr(),
        b.data_ptr(),
        y.data_ptr(),
        {int32_t(h.grid), 1, 1}
    };
    static void *lib = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    using Get = int (*)(uint64_t *, uint32_t *);
    using Run = int (*)(const void *, uint32_t, void *, uint32_t, void *, void *);
    static auto control = reinterpret_cast<Get>(dlsym(lib, "rtGetC2cCtrlAddr"));
    static auto launch = reinterpret_cast<Run>(dlsym(lib, "rtKernelLaunch"));
    if (!control || !launch) return -1;
    uint64_t ptr = 0;
    uint32_t len = 0;
    int rc = control(&ptr, &len);
    if (rc) return rc;
    args.control = reinterpret_cast<void *>(ptr);
    return launch(reinterpret_cast<const void *>(h.fn), h.blocks, &args, sizeof(args), nullptr, raw);
  };
  at_npu::native::OpCommand::RunOpApiV3("_head_product", call, false);
  return y;
}

at::Tensor matmul(c10::DispatchKeySet keys, const at::Tensor &x, const at::Tensor &w) {
  Head h;
  if (head_shape(x, w) && plan_head(x, w, false, false, h)) {
    auto sizes = x.sizes().vec();
    sizes.back() = w.size(-1);
    return run_head(h, x, w, sizes);
  }
  Kernel kernel;
  if (valid(x, w) && resolve({x.numel() / w.size(0), w.size(0), w.size(1), !w.is_contiguous()}, kernel)) {
    c10::OptionalDeviceGuard guard(x.device());
    auto sizes = x.sizes().vec();
    sizes.back() = w.size(1);
    auto out = at_npu::native::OpPreparation::apply_tensor_without_format(x, sizes);
    product(kernel, x, w, out);
    return out;
  }
  c10::Stack stack {x, w};
  regs[0]->fallback.callBoxed(regs[0]->fallback.opHandle(), keys, &stack);
  return std::move(stack.back()).toTensor();
}

at::Tensor mm(c10::DispatchKeySet keys, const at::Tensor &x, const at::Tensor &w) {
  if (x.dim() == 2 && w.dim() == 2 && dense(x, true) && dense(w, true) && x.size(1) == w.size(0) &&
      std::min({x.size(0), x.size(1), w.size(1)}) >= 16 && x.numel() < (1LL << 27) &&
      w.numel() < (1LL << 27) && x.size(0) * w.size(1) < (1LL << 27)) {
    if (valid(x, w)) return matmul(keys, x, w);
    Kernel kernel;
    if (w.is_contiguous() && x.stride(0) == 1 && x.stride(1) == x.size(0) &&
        resolve({x.size(0), x.size(1), w.size(1), 2}, kernel)) {
      c10::OptionalDeviceGuard guard(x.device());
      auto out = at_npu::native::OpPreparation::apply_tensor_without_format(x, {x.size(0), w.size(1)});
      product(kernel, x, w, out);
      return out;
    }
  }
  c10::Stack stack {x, w};
  regs[2]->fallback.callBoxed(regs[2]->fallback.opHandle(), keys, &stack);
  return std::move(stack.back()).toTensor();
}

std::tuple<at::Tensor, at::Tensor> backward(c10::DispatchKeySet keys,
                                            const at::Tensor &g,
                                            const at::Tensor &x,
                                            const at::Tensor &w,
                                            std::array<bool, 2> mask) {
  if (!at::GradMode::is_enabled() && head_shape(x, w) && dense(g, true) && g.is_non_overlapping_and_dense() &&
      g.dim() == x.dim() && g.size(-1) == w.size(-1) &&
      g.sizes().slice(0, g.dim() - 1) == x.sizes().slice(0, x.dim() - 1)) {
    Head a, b;
    if ((!mask[0] || plan_head(g, w, false, true, a)) && (!mask[1] || plan_head(x, g, true, false, b))) {
      at::Tensor dx, dw;
      if (mask[0]) dx = run_head(a, g, w, x.sizes());
      if (mask[1]) dw = run_head(b, x, g, w.sizes());
      return {dx, dw};
    }
  }
  if (!at::GradMode::is_enabled() && valid(x, w) && dense(g) && g.dim() == x.dim() &&
      g.size(-1) == w.size(1) && g.sizes().slice(0, g.dim() - 1) == x.sizes().slice(0, x.dim() - 1)) {
    const auto k = w.size(0), n = w.size(1), m = x.numel() / k;
    bool trans = !w.is_contiguous();
    Kernel dk, dw;
    // A transposed linear weight needs G^T X in storage order. Return
    // that storage as a strided gradient, avoiding the copy after t().
    if ((!mask[0] || resolve({m, n, k, !trans}, dk)) &&
        (!mask[1] || resolve({trans ? n : k, m, trans ? k : n, 2}, dw))) {
      c10::OptionalDeviceGuard guard(x.device());
      at::Tensor dx, weight;
      if (mask[1]) {
        weight = at::empty_strided(w.sizes(), w.strides(), w.options());
        product(dw, trans ? g : x, trans ? x : g, weight);
      }
      if (mask[0]) {
        dx = at_npu::native::OpPreparation::apply_tensor_without_format(x, x.sizes());
        product(dk, g, w, dx);
      }
      return {dx, weight};
    }
  }
  c10::Stack stack {g, x, w, c10::List<bool>({mask[0], mask[1]})};
  regs[1]->fallback.callBoxed(regs[1]->fallback.opHandle(), keys, &stack);
  return {std::move(stack[0]).toTensor(), std::move(stack[1]).toTensor()};
}
}  // namespace
extern "C" int add_product(
    int64_t m, int64_t k, int64_t n, int order, uintptr_t handle, int blocks, int bytes, const char *name) {
  if (bytes > 256 || bytes < 24 || blocks <= 0 || !handle) return 1;
  std::lock_guard<std::mutex> lock(routes_mutex);
  routes[{m, k, n, order}] = {handle, blocks, bytes, name};
  return 0;
}
extern "C" void disable_product() {
  regs[2].reset();
  regs[1].reset();
  regs[0].reset();
  std::lock_guard<std::mutex> lock(routes_mutex);
  heads.clear();
  compile_head = nullptr;
  routes.clear();
  compile_kernel = nullptr;
  device_index = -1;
}
static const char *install_product(int device, Compile callback, CompileHead cb, bool use_mm) {
  try {
    TORCH_CHECK(!regs[0] && callback);
    static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    launch_kernel = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
    TORCH_CHECK(launch_kernel);
    device_index = device;
    compile_kernel = callback;
    compile_head = cb;
    auto key = c10::DispatchKey::PrivateUse1;
    auto &dispatcher = c10::Dispatcher::singleton();
    regs[0] = std::make_unique<Registration>(dispatcher.findSchemaOrThrow("aten::matmul", ""), key);
    regs[1] = std::make_unique<Registration>(dispatcher.findSchemaOrThrow("aten::matmul_backward", ""), key);
    if (use_mm) {
      regs[2] = std::make_unique<Registration>(dispatcher.findSchemaOrThrow("aten::mm", ""), key);
      regs[2]->library.impl("mm", torch::CppFunction::makeFromUnboxedFunction(&mm));
    }
    regs[0]->library.impl("matmul", torch::CppFunction::makeFromUnboxedFunction(&matmul));
    regs[1]->library.impl("matmul_backward", torch::CppFunction::makeFromUnboxedFunction(&backward));
    return nullptr;
  } catch (const std::exception &ex) {
    disable_product();
    error = ex.what();
    return error.c_str();
  }
}

extern "C" const char *enable_product(int device, Compile callback, CompileHead cb) {
  return install_product(device, callback, cb, false);
}
extern "C" const char *enable_training_mm(int device, Compile callback, CompileHead cb) {
  return install_product(device, callback, cb, true);
}
