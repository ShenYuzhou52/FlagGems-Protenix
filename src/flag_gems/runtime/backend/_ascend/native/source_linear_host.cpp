#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty.h>
#include <array>
#include <c10/core/DeviceGuard.h>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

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
    if (!compile_kernel || compile_kernel(key[0], key[1], key[2], key[3]))
        return false;
    std::lock_guard<std::mutex> lock(routes_mutex);
    auto it = routes.find(key);
    if (it == routes.end())
        return false;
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
          library(torch::Library::IMPL, "aten", key, __FILE__, __LINE__) {}
};
std::unique_ptr<Registration> regs[2];
bool dense(const at::Tensor &t) {
    if (t.is_nested() || t.layout() != at::kStrided || t.scalar_type() != at::kFloat ||
        t.get_device() != device_index || !t.is_contiguous() || t.is_neg() || t.has_names() ||
        uintptr_t(t.data_ptr()) % 512 || t._fw_grad(0).defined())
        return false;
    int fmt = at_npu::native::get_npu_format(t);
    return fmt == 0 || fmt == 2;
}
template <int slot>
at::Tensor linear(c10::DispatchKeySet keys, const at::Tensor &x, const at::Tensor &w,
                  const std::optional<at::Tensor> &bias) {
    if (!at::GradMode::is_enabled() && !x.is_nested() && !w.is_nested() && x.dim() >= 1 && w.dim() == 2 &&
        x.size(-1) == w.size(1) && x.size(-1) > 0 && dense(x) && dense(w)) {
        int64_t m = x.numel() / x.size(-1), n = w.size(0);
        Kernel k;
        if ((!bias.has_value() || ((*bias).sizes() == at::IntArrayRef({n}) && dense((*bias)))) &&
            resolve({m, w.size(1), n, bias.has_value()}, k)) {
            c10::OptionalDeviceGuard guard(x.device());
            auto size = x.sizes().vec();
            size.back() = n;
            auto y = at_npu::native::OpPreparation::apply_tensor_without_format(x, size);
            auto stream = c10_npu::getCurrentNPUStream(device_index);
            auto raw = stream.stream(false);
            std::array<uintptr_t, 32> args{};
            args[0] = uintptr_t(x.data_ptr());
            args[1] = uintptr_t(w.data_ptr());
            if (bias.has_value()) {
                args[2] = uintptr_t((*bias).data_ptr());
                args[3] = uintptr_t(y.data_ptr());
                c10_npu::NPUCachingAllocator::recordStream((*bias).storage().data_ptr(), stream);
            } else
                args[2] = uintptr_t(y.data_ptr());
            c10_npu::NPUCachingAllocator::recordStream(x.storage().data_ptr(), stream);
            c10_npu::NPUCachingAllocator::recordStream(w.storage().data_ptr(), stream);
            auto fn = k.fn;
            auto bytes = k.bytes;
            auto blocks = k.blocks;
            auto run = [=]() mutable -> int {
                return launch_kernel(reinterpret_cast<void *>(fn), blocks, raw, nullptr, args.data(), bytes,
                                     nullptr, 0);
            };
            at_npu::native::OpCommand::RunOpApiV3(k.symbol, run, false);
            return y;
        }
    }
    c10::Stack stack{x, w, bias.has_value() ? c10::IValue(*bias) : c10::IValue()};
    regs[slot]->fallback.callBoxed(regs[slot]->fallback.opHandle(), keys, &stack);
    return std::move(stack.back()).toTensor();
}
} // namespace
extern "C" int add_linear(int64_t m, int64_t k, int64_t n, int bias, uintptr_t handle, int blocks, int bytes,
                          const char *name) {
    if (!handle || blocks <= 0 || bytes < 24 || bytes > 256)
        return 1;
    std::lock_guard<std::mutex> lock(routes_mutex);
    routes[{m, k, n, bias}] = {handle, blocks, bytes, name};
    return 0;
}
extern "C" void set_linear_compiler(Compile callback) {
    compile_kernel = callback;
}
extern "C" void disable_linear() {
    regs[1].reset();
    regs[0].reset();
    std::lock_guard<std::mutex> lock(routes_mutex);
    routes.clear();
    compile_kernel = nullptr;
    device_index = -1;
}
extern "C" const char *enable_linear(int device) {
    try {
        TORCH_CHECK(!regs[0] && compile_kernel);
        static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
        launch_kernel = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
        TORCH_CHECK(launch_kernel);
        device_index = device;
        auto op = c10::Dispatcher::singleton().findSchemaOrThrow("aten::linear", "");
        regs[0] = std::make_unique<Registration>(op, c10::DispatchKey::PrivateUse1);
        regs[1] = std::make_unique<Registration>(op, c10::DispatchKey::AutogradPrivateUse1);
        regs[0]->library.impl("linear", torch::CppFunction::makeFromUnboxedFunction(TORCH_FN(linear<0>)));
        regs[1]->library.impl("linear", torch::CppFunction::makeFromUnboxedFunction(TORCH_FN(linear<1>)));
        return nullptr;
    } catch (const std::exception &ex) {
        disable_linear();
        error = ex.what();
        return error.c_str();
    }
}
