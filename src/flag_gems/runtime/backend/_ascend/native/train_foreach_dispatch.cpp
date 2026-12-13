// Replace the two list operations emitted by stock Adam and gradient clipping.
#include <ATen/core/Tensor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using Range = std::pair<uintptr_t, uintptr_t>;
using TensorList = c10::List<at::Tensor>;
constexpr auto device_key = c10::DispatchKey::PrivateUse1;

struct Route {
    c10::OperatorHandle list_op;
    c10::OperatorHandle scalar_op;
    c10::SafeKernelFunction fallback;
    c10::SafeKernelFunction batched;
    Route(const char* op, const char* overload)
        : list_op(c10::Dispatcher::singleton().findSchemaOrThrow(op, overload)),
          scalar_op(c10::Dispatcher::singleton().findSchemaOrThrow(op, "Scalar")),
          fallback(list_op.getComputedKernelForDispatchKey(device_key)),
          batched(scalar_op.getComputedKernelForDispatchKey(device_key)) {}
};
std::unique_ptr<torch::Library> library;
std::unique_ptr<Route> update, scale;
std::string error;

bool append_range(const at::Tensor& x, c10::Device device, std::vector<Range>& ranges) {
    if (x.device() != device || x.layout() != at::kStrided || x.scalar_type() != at::kFloat ||
        !x.is_contiguous() || !x.numel() || x.is_neg() || x.is_nested()) return false;
    const auto first = reinterpret_cast<uintptr_t>(x.const_data_ptr());
    ranges.emplace_back(first, first + x.nbytes());
    return true;
}

bool independent(std::vector<Range>& ranges) {
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) return false;
    return true;
}

bool batch_update(const TensorList& a, const TensorList& b, const TensorList& c,
                  const c10::List<c10::IValue>& values) {
    if (a.size() <= 1 || a.size() != b.size() || a.size() != c.size() || a.size() != values.size())
        return false;
    if (!values.get(0).isDouble()) return false;
    const double first = values.get(0).toDouble();
    if (first == 0. || !std::isfinite(first)) return false;
    const auto device = a.get(0).device();
    std::vector<Range> ranges;
    ranges.reserve(3 * a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        const auto& v = values.get(i);
        const auto x = a.get(i), y = b.get(i), z = c.get(i);
        if (!v.isDouble() || v.toDouble() != first || x.sizes() != y.sizes() || x.sizes() != z.sizes() ||
            !append_range(x, device, ranges) || !append_range(y, device, ranges) || !append_range(z, device, ranges))
            return false;
    }
    return independent(ranges);
}

void addcdiv(const c10::OperatorHandle& op, c10::DispatchKeySet keys, c10::Stack* stack) {
    auto* args = stack->data() + stack->size() - 4;
    const auto values = args[3].toList();
    if (batch_update(args[0].toTensorList(), args[1].toTensorList(), args[2].toTensorList(), values)) {
        args[3] = values.get(0);
        update->batched.callBoxed(update->scalar_op, keys, stack);
        return;
    }
    update->fallback.callBoxed(op, keys, stack);
}

void mul(const c10::OperatorHandle& op, c10::DispatchKeySet keys, c10::Stack* stack) {
    auto* args = stack->data() + stack->size() - 2;
    const auto list = args[0].toTensorList();
    const auto scalar = args[1].toTensor();
    if (!at::GradMode::is_enabled() && list.size() > 1 && scalar.dim() == 0) {
        std::vector<Range> ranges;
        ranges.reserve(list.size() + 1);
        bool eligible = append_range(scalar, scalar.device(), ranges) && scalar.device().is_privateuseone();
        for (size_t i = 0; eligible && i < list.size(); ++i)
            eligible = append_range(list.get(i), scalar.device(), ranges);
        if (eligible && independent(ranges)) {
            args[1] = scalar.item().toDouble();
            scale->batched.callBoxed(scale->scalar_op, keys, stack);
            return;
        }
    }
    scale->fallback.callBoxed(op, keys, stack);
}
}

extern "C" void release_batched_updates() {
    library.reset();
    scale.reset();
    update.reset();
}

extern "C" const char* install_batched_updates() {
    if (library) return "batched updates are already installed";
    try {
        update = std::make_unique<Route>("aten::_foreach_addcdiv_", "ScalarList");
        scale = std::make_unique<Route>("aten::_foreach_mul_", "Tensor");
        library = std::make_unique<torch::Library>(torch::Library::IMPL, "aten", device_key, __FILE__, __LINE__);
        library->impl("_foreach_addcdiv_.ScalarList", torch::CppFunction::makeFromBoxedFunction<&addcdiv>());
        library->impl("_foreach_mul_.Tensor", torch::CppFunction::makeFromBoxedFunction<&mul>());
        return nullptr;
    } catch (const std::exception& ex) {
        error = ex.what();
        release_batched_updates();
        return error.c_str();
    }
}
