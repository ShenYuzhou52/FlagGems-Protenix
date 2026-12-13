// Submit the previously validated CANN BMM binary through the current NPU task queue.
#include <ATen/core/Tensor.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <dlfcn.h>

namespace {
using Launch = int (*)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
int protenix_launch_bmm(uintptr_t function, uint32_t blocks, void *stream, void *args, size_t bytes) {
    static void *library = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    static auto launch = reinterpret_cast<Launch>(dlsym(library, "aclrtLaunchKernelWithHostArgs"));
    TORCH_CHECK(launch);
    return launch(reinterpret_cast<void *>(function), blocks, stream, nullptr, args, bytes, nullptr, 0);
}
}

namespace {
void enqueue_bmm(const at::Tensor& a,const at::Tensor& b,const at::Tensor& out,
                 int64_t function,int64_t blocks,int64_t arg_bytes,const std::string& symbol) {
    constexpr size_t words=32;
    static_assert(sizeof(uintptr_t) * words == 256);
    TORCH_CHECK(a.device().type()==c10::DeviceType::PrivateUse1 && b.device()==a.device() && out.device()==a.device(),
                "BMM operands must share an NPU");
    TORCH_CHECK(a.scalar_type()==at::kFloat && b.scalar_type()==at::kFloat && out.scalar_type()==at::kFloat
                && a.dim()==3 && b.dim()==3 && a.size(0)==b.size(0) && a.size(2)==b.size(1)
                && out.numel()==a.size(0)*a.size(1)*b.size(2) && out.is_contiguous(),"Unexpected FP32 BMM shapes");
    TORCH_CHECK(function && blocks>0 && arg_bytes>=24 && arg_bytes<=sizeof(uintptr_t)*words && symbol.rfind("gems_src_bmm_v2_",0)==0,
                "Unexpected source-BMM launch contract");
    c10::OptionalDeviceGuard guard(a.device());
    auto stream=c10_npu::getCurrentNPUStream(a.get_device());
    auto raw_stream=stream.stream(false);
    std::array<uintptr_t,3> addresses{reinterpret_cast<uintptr_t>(a.data_ptr()),reinterpret_cast<uintptr_t>(b.data_ptr()),
                                     reinterpret_cast<uintptr_t>(out.data_ptr())};
    c10_npu::NPUCachingAllocator::recordStream(a.storage().data_ptr(),stream);
    c10_npu::NPUCachingAllocator::recordStream(b.storage().data_ptr(),stream);
    c10_npu::NPUCachingAllocator::recordStream(out.storage().data_ptr(),stream);
    auto submit=[=]() -> int {
        std::array<uintptr_t,words> args{};
        std::copy(addresses.begin(),addresses.end(),args.begin());
        return protenix_launch_bmm(function,blocks,raw_stream,args.data(),arg_bytes);
    };
    at_npu::native::OpCommand::RunOpApiV3(symbol,submit,false);
}
}

TORCH_LIBRARY_FRAGMENT(protenix_src_bmm,m) {
    m.def("enqueue(Tensor a, Tensor b, Tensor(a!) out, int function, int blocks, int arg_bytes, str symbol) -> ()");
}
TORCH_LIBRARY_IMPL(protenix_src_bmm,PrivateUse1,m) {
    m.impl("enqueue",TORCH_FN(enqueue_bmm));
}
