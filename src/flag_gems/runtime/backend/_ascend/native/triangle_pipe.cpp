// Full-key FP32 softmax for square-padded triangle attention.
// Production layouts have a pitch that is a multiple of 64 FP32 elements.
#include "kernel_operator.h"
#include "lib/activation/softmax.h"

using namespace AscendC;
namespace {
constexpr uint32_t scratchBytes = 32768;
constexpr uint32_t vectorLanes = 64;
constexpr uint32_t maxGroup = 16;

__aicore__ inline void pipeline(GM_ADDR scoresPtr,
                                GM_ADDR resultPtr,
                                GM_ADDR maskPtr,
                                GM_ADDR biasPtr,
                                uint32_t windows,
                                uint32_t pitch,
                                uint32_t heads,
                                uint32_t validRows,
                                uint32_t budget) {
  const uint32_t tileRows = budget / pitch;
  const uint32_t tile = pitch * tileRows;
  const uint32_t rowsPerHead = (validRows + tileRows - 1) / tileRows;
  const uint32_t groups = (windows + maxGroup - 1) / maxGroup;
  GlobalTensor<float> scores, mask, bias, result;
  scores.SetGlobalBuffer((__gm__ float *)scoresPtr);
  result.SetGlobalBuffer((__gm__ float *)resultPtr);
  mask.SetGlobalBuffer((__gm__ float *)maskPtr);
  bias.SetGlobalBuffer((__gm__ float *)biasPtr);
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> src;
  TQue<QuePosition::VECIN, 1> offsets;
  TQue<QuePosition::VECOUT, 1> dst;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(src, 2, (tile + pitch) * sizeof(float));
  pipe.InitBuffer(offsets, 1, tile * sizeof(float));
  pipe.InitBuffer(dst, 2, tile * sizeof(float));
  pipe.InitBuffer(scratch, scratchBytes);
  const uint32_t stride = heads * pitch * pitch;
  const uint8_t rep = static_cast<uint8_t>(pitch / 8);
  BinaryRepeatParams key {1, 1, 1, rep, rep, 0};
  // The softmax operation is row-local. Keep its tiling across windows.
  SoftMaxShapeInfo full {tileRows, pitch, tileRows, pitch};
  SoftMaxTiling fullPlan;
  SoftMaxTilingFunc(scratchBytes, full, fullPlan, sizeof(float), sizeof(float));
  for (uint32_t t = GetBlockIdx(); t < groups * heads * rowsPerHead; t += GetBlockNum()) {
    const uint32_t first = (t % rowsPerHead) * tileRows;
    const uint32_t head = t / rowsPerHead % heads;
    const uint32_t start = t / (heads * rowsPerHead) * maxGroup;
    const uint32_t rows = validRows - first < tileRows ? validRows - first : tileRows;
    const uint32_t count = windows - start < maxGroup ? windows - start : maxGroup;
    const uint32_t off = (head * pitch + first) * pitch;
    const uint32_t size = rows * pitch;
    auto shared = offsets.AllocTensor<float>();
    DataCopy(shared, bias[off], size);
    offsets.EnQue(shared);
    SoftMaxShapeInfo shape {rows, pitch, rows, pitch};
    SoftMaxTiling plan = fullPlan;
    if (rows != tileRows) {
      SoftMaxTilingFunc(scratchBytes, shape, plan, sizeof(float), sizeof(float));
    }
    shared = offsets.DeQue<float>();
    // Load the following window before consuming the current one. Never
    // overwrite a GM score row until it has been staged in the input queue.
    for (uint32_t i = 0; i <= count; ++i) {
      if (i < count) {
        auto x = src.AllocTensor<float>();
#ifdef GEMS_WIDE_QK
        // QK aligns its output stride to the Cube tile. Only the original
        // key range participates in softmax, with the same reduction tree.
        const uint32_t offset = ((start + i) * heads * pitch + head * pitch + first) * (pitch + 64);
        DataCopyParams copy {static_cast<uint16_t>(rows), static_cast<uint16_t>(pitch / 8), 8, 0};
        DataCopy(x, scores[offset], copy);
#else
        DataCopy(x, scores[(start + i) * stride + off], size);
#endif
        DataCopy(x[tile], mask[(start + i) * pitch], pitch);
        src.EnQue(x);
      }
      if (i == 0) continue;
      auto x = src.DeQue<float>();
      auto y = dst.AllocTensor<float>();
      for (uint32_t j = 0; j < pitch; j += vectorLanes) {
        Add(y[j], x[j], x[tile + j], uint64_t(vectorLanes), static_cast<uint8_t>(rows), key);
      }
      PipeBarrier<PIPE_V>();
      Add(x, y, shared, size);
      PipeBarrier<PIPE_V>();
      SoftMax<float, true>(y, x, scratch.Get<uint8_t>(), plan, shape);
      dst.EnQue(y);
      src.FreeTensor(x);
      y = dst.DeQue<float>();
      DataCopy(result[(start + i - 1) * stride + off], y, size);
      dst.FreeTensor(y);
    }
    offsets.FreeTensor(shared);
  }
}
}  // namespace

#ifdef GEMS_WIDE_QK
extern "C" __global__ __aicore__ void gems_triangle_pipe_wide_0(GM_ADDR scores,
                                                                GM_ADDR mask,
                                                                GM_ADDR bias,
                                                                GM_ADDR result,
                                                                uint32_t windows,
                                                                uint32_t pitch,
                                                                uint32_t heads,
                                                                uint32_t rows,
                                                                uint32_t budget) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  pipeline(scores, result, mask, bias, windows, pitch, heads, rows, budget);
}
static const uint32_t aivInfo[2]
    __attribute__((used, section(".ascend.meta.gems_triangle_pipe_wide_0"))) = {0x40001, 3};
#else
extern "C" __global__ __aicore__ void gems_triangle_pipe_0(GM_ADDR scores,
                                                           GM_ADDR mask,
                                                           GM_ADDR bias,
                                                           uint32_t windows,
                                                           uint32_t pitch,
                                                           uint32_t heads,
                                                           uint32_t rows,
                                                           uint32_t budget) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  pipeline(scores, scores, mask, bias, windows, pitch, heads, rows, budget);
}

static const uint32_t aivInfo[2]
    __attribute__((used, section(".ascend.meta.gems_triangle_pipe_0"))) = {0x40001, 3};
#endif
