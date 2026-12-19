#include "kernel_operator.h"
#include "lib/activation/sigmoid.h"
using namespace AscendC;

namespace {
constexpr uint32_t elements = 4096;
template <int op>
__aicore__ inline void pipeline(GM_ADDR x, GM_ADDR y, GM_ADDR dst, uint32_t n) {
  constexpr bool pair = op == 0 || op == 1;
  GlobalTensor<float> a, b, out;
  a.SetGlobalBuffer((__gm__ float*)x);
  b.SetGlobalBuffer((__gm__ float*)y);
  out.SetGlobalBuffer((__gm__ float*)dst);
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> inputs, other;
  TQue<QuePosition::VECOUT, 1> results;
  pipe.InitBuffer(inputs, 2, elements * sizeof(float));
  if constexpr (pair) pipe.InitBuffer(other, 2, elements * sizeof(float));
  pipe.InitBuffer(results, 2, elements * sizeof(float));
  // At most two inputs are enqueued. The last iteration drains the pipeline.
  uint32_t step = GetBlockNum() * elements;
  uint32_t first = GetBlockIdx() * elements;
  for (uint32_t next = first; next < n + step; next += step) {
    if (next < n) {
      uint32_t count = n - next < elements ? n - next : elements;
      auto a0 = inputs.AllocTensor<float>();
      DataCopy(a0, a[next], count);
      inputs.EnQue(a0);
      if constexpr (pair) {
        auto b0 = other.AllocTensor<float>();
        DataCopy(b0, b[next], count);
        other.EnQue(b0);
      }
    }
    if (next == first) continue;
    uint32_t pos = next - step;
    uint32_t count = n - pos < elements ? n - pos : elements;
    auto a1 = inputs.DeQue<float>();
    auto z = results.AllocTensor<float>();
    if constexpr (pair) {
      auto b1 = other.DeQue<float>();
      if constexpr (op == 0)
        Add(z, a1, b1, count);
      else
        Mul(z, a1, b1, count);
      other.FreeTensor(b1);
    } else if constexpr (op == 3)
      Silu(z, a1, count);
    else if constexpr (op == 4)
      Sigmoid(z, a1, count);
    else
      Adds(z.ReinterpretCast<int32_t>(), a1.ReinterpretCast<int32_t>(), int32_t(0), count);
    results.EnQue(z);
    inputs.FreeTensor(a1);
    z = results.DeQue<float>();
    DataCopy(out[pos], z, count);
    results.FreeTensor(z);
  }
}
}  // namespace
extern "C" __global__ __aicore__ void gems_prefetch_vector_0(GM_ADDR x,
                                                             GM_ADDR y,
                                                             GM_ADDR out,
                                                             uint32_t n,
                                                             uint32_t periodA,
                                                             uint32_t periodB,
                                                             float scale,
                                                             uint32_t op,
                                                             GM_ADDR overflowStatus) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (op == 0) pipeline<0>(x, y, out, n);
  if (op == 1) pipeline<1>(x, y, out, n);
  if (op == 3) pipeline<3>(x, y, out, n);
  if (op == 4) pipeline<4>(x, y, out, n);
  if (op == 6) pipeline<6>(x, y, out, n);
}
// AscendCL RT_KERNEL_TYPE AIV, identical ABI to the vector host dispatcher.
static const uint32_t aivInfo[2]
    __attribute__((used, section(".ascend.meta.gems_prefetch_vector_0"))) = {0x40001, 3};
