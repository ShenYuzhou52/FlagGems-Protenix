#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty_strided.h>
#include <array>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <dlfcn.h>
#include <memory>
#include <limits>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

namespace {
using Launch = int (*)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
Launch launch_kernel = nullptr;
void *device_function = nullptr;
int device_index = -1;
size_t device_capacity = 0;
std::string error;
std::unique_ptr<torch::Library> registration;
std::array<std::unique_ptr<c10::SafeKernelFunction>, 17> originals;
enum Slot { Add, AddIn, Mul, MulIn, Scalar, Silu, Sigmoid, SigmoidIn, Div, DivScalar, Neg, Sub, Copy, Clone, Zero, Fill, SiluIn };
struct Arguments {
    void *a, *b, *out;
    uint32_t size, periodA, periodB;
    float scalar;
    uint32_t op;
    void *overflow_status;
};
static_assert(sizeof(Arguments) == 56);

bool standard(const at::Tensor &x) {
    if (!x.defined() || x.layout() != at::kStrided || x.is_nested() || x.has_names() ||
        x.scalar_type() != at::kFloat || x.device().type() != c10::DeviceType::PrivateUse1 ||
        x.get_device() != device_index || !x.is_non_overlapping_and_dense() || x.is_neg() ||
        x.numel() == 0 || x.numel() > std::numeric_limits<uint32_t>::max() - 4096 || x.numel() % 8 ||
        uintptr_t(x.data_ptr()) % 32 || x._fw_grad(0).defined())
        return false;
    int format = at_npu::native::get_npu_format(x);
    return format == 0 || format == 2;
}

bool suffix_broadcast(const at::Tensor &small, const at::Tensor &large) {
    if (small.dim() > large.dim()) return false;
    bool repeated = false;
    for (int s = small.dim() - 1, l = large.dim() - 1; s >= 0; --s, --l) {
        if (small.size(s) == 1) repeated |= large.size(l) != 1;
        else if (repeated || small.size(s) != large.size(l)) return false;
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
    Arguments args{a.data_ptr(), b.data_ptr(), out.data_ptr(), n, pa, pb, scalar, op, nullptr};
    // Queue ownership retains tensor storage until the current-stream launch is submitted.
    auto run = [=, keep_a = a, keep_b = b, keep_out = out]() mutable -> int {
        return launch_kernel(device_function, blocks, raw, nullptr, &args, sizeof(args), nullptr, 0);
    };
    at_npu::native::OpCommand::RunOpApiV3("gems_locality_vector_0", run, false);
    return out;
}

template <int slot, class... Args>
at::Tensor fallback(c10::DispatchKeySet keys, Args &&...args) {
    c10::Stack stack;
    (stack.emplace_back(std::forward<Args>(args)), ...);
    originals[slot]->callBoxed(originals[slot]->opHandle(), keys, &stack);
    return std::move(stack.back()).toTensor();
}

template <int slot, int op, bool inplace = false>
at::Tensor binary(c10::DispatchKeySet keys, const at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
    if (!at::GradMode::is_enabled() && standard(a) && standard(b) &&
        !alpha.isBoolean() && !alpha.isComplex()) {
        const auto &large = a.numel() >= b.numel() ? a : b;
        bool valid = (a.sizes() == b.sizes() && a.strides() == b.strides()) ||
            (a.is_contiguous() && b.is_contiguous() &&
             ((a.numel() < b.numel() && suffix_broadcast(a, b)) ||
              (b.numel() < a.numel() && suffix_broadcast(b, a))));
        if (inplace) valid = valid && a.sizes() == large.sizes() && !overlaps(a, b);
        if (valid) return submit(a, b, op, alpha.toFloat(), inplace);
    }
    if constexpr (slot == Add || slot == AddIn || slot == Sub)
        return fallback<slot>(keys, a, b, alpha);
    return fallback<slot>(keys, a, b);
}

template <int slot, int op>
at::Tensor &binary_inplace(c10::DispatchKeySet keys, at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
    binary<slot, op, true>(keys, a, b, alpha);
    return a;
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
    if (!at::GradMode::is_enabled() && standard(a)) return submit(a, a, op, 1, (slot == SigmoidIn || slot == SiluIn));
    return fallback<slot>(keys, a);
}

at::Tensor &sigmoid_inplace(c10::DispatchKeySet keys, at::Tensor &a) {
    unary<SigmoidIn, 4>(keys, a);
    return a;
}

at::Tensor &copy_inplace(c10::DispatchKeySet keys, at::Tensor &dst, const at::Tensor &src, bool non_blocking) {
    if (!at::GradMode::is_enabled() && standard(dst) && standard(src) &&
        dst.sizes() == src.sizes() && dst.strides() == src.strides() && !overlaps(dst, src)) {
        if (dst.data_ptr() != src.data_ptr()) submit(src, dst, 6, 0, true);
        return dst;
    }
    fallback<Copy>(keys, dst, src, non_blocking);
    return dst;
}

at::Tensor clone_tensor(c10::DispatchKeySet keys, const at::Tensor &src,
                 std::optional<at::MemoryFormat> memory_format) {
    bool preserve = !memory_format || *memory_format == at::MemoryFormat::Preserve ||
        (*memory_format == at::MemoryFormat::Contiguous && src.is_contiguous());
    if (!at::GradMode::is_enabled() && standard(src) && preserve) return submit(src, src, 6, 0, false);
    auto format = memory_format ? c10::IValue(int64_t(*memory_format)) : c10::IValue();
    return fallback<Clone>(keys, src, format);
}

at::Tensor &zero(c10::DispatchKeySet keys, at::Tensor &dst) {
    if (!at::GradMode::is_enabled() && standard(dst)) submit(dst, dst, 10, 0, true);
    else fallback<Zero>(keys, dst);
    return dst;
}

at::Tensor &fill(c10::DispatchKeySet keys, at::Tensor &dst, const at::Scalar &value) {
    if (!at::GradMode::is_enabled() && standard(dst) && !value.isComplex())
        submit(dst, dst, 10, value.toFloat(), true);
    else fallback<Fill>(keys, dst, value);
    return dst;
}

at::Tensor &silu_inplace(c10::DispatchKeySet keys, at::Tensor &a) {
    unary<SiluIn, 3>(keys, a);
    return a;
}

template <int slot, int op>
at::Tensor scalar(c10::DispatchKeySet keys, const at::Tensor &a, const at::Scalar &value) {
    if (!at::GradMode::is_enabled() && standard(a) && !value.isBoolean() && !value.isComplex())
        return submit(a, a, op, value.toFloat(), false);
    return fallback<slot>(keys, a, value);
}
}

extern "C" void disable_locality_vector() {
    registration.reset();
    for (auto &original : originals) original.reset();
    device_function = nullptr;
    device_index = -1;
}
extern "C" const char *enable_locality_vector(int device, uintptr_t function) {
    try {
        TORCH_CHECK(!registration && function);
        static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
        launch_kernel = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
        TORCH_CHECK(launch_kernel);
        device_function = reinterpret_cast<void *>(function);
        device_index = device;
        size_t free_bytes = 0;
        TORCH_CHECK(aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &device_capacity) == ACL_SUCCESS);
        const char *names[] = {"add", "add_", "mul", "mul_", "mul", "silu", "sigmoid", "sigmoid_",
                               "div", "div", "neg", "sub", "copy_", "clone", "zero_", "fill_", "silu_"};
        const char *overloads[] = {"Tensor", "Tensor", "Tensor", "Tensor", "Scalar", "", "", "",
                                   "Tensor", "Scalar", "", "Tensor", "", "", "", "Scalar", ""};
        for (size_t i = 0; i < originals.size(); ++i) {
            auto handle = c10::Dispatcher::singleton().findSchemaOrThrow((std::string("aten::") + names[i]).c_str(), overloads[i]);
            originals[i] = std::make_unique<c10::SafeKernelFunction>(handle.getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1));
        }
        registration = std::make_unique<torch::Library>(torch::Library::IMPL, "aten", c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);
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
