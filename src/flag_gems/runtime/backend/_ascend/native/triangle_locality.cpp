#include "kernel_operator.h"
#include "lib/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr uint32_t windowsPerGroup = 16;
constexpr uint32_t scratchBytes = 32768;

// Scores and probabilities use an aligned last axis for both neighbouring Cube products.
// Bias and mask stay compact in global memory. Each core retains one bias tile in UB
// while it processes the same head and row range from consecutive windows.
__aicore__ inline void normalize(GM_ADDR scoresPtr, GM_ADDR maskPtr, GM_ADDR biasPtr,
                                 GM_ADDR probsPtr, uint32_t windows, uint32_t width, uint32_t heads) {
    const uint32_t pitch = (width + 7) / 8 * 8;
    const uint32_t tileRows = (4096u / pitch < 16u ? 4096u / pitch : 16u);
    const uint32_t tileSize = tileRows * pitch;
    const uint32_t rowTiles = (width + tileRows - 1) / tileRows;
    GlobalTensor<float> scores, mask, bias, probabilities;
    scores.SetGlobalBuffer((__gm__ float*)scoresPtr);
    mask.SetGlobalBuffer((__gm__ float*)maskPtr);
    bias.SetGlobalBuffer((__gm__ float*)biasPtr);
    probabilities.SetGlobalBuffer((__gm__ float*)probsPtr);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECIN, 1> biases;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, (tileSize + pitch) * sizeof(float));
    pipe.InitBuffer(biases, 1, tileSize * sizeof(float));
    pipe.InitBuffer(outputs, 2, tileSize * sizeof(float));
    pipe.InitBuffer(scratch, scratchBytes);
    DataCopyPadExtParams<float> padZero{true, 0, pitch - width, 0.f};
    DataCopyPadExtParams<float> padMasked{true, 0, pitch - width, -__builtin_inff()};
    BinaryRepeatParams broadcastKey{1, 1, 1, pitch / 8, pitch / 8, 0};

    const uint32_t groups = (windows + windowsPerGroup - 1) / windowsPerGroup;
    for (uint32_t task = GetBlockIdx(); task < groups * heads * rowTiles; task += GetBlockNum()) {
        uint32_t firstRow = task % rowTiles * tileRows;
        uint32_t head = task / rowTiles % heads;
        uint32_t firstWindow = task / (rowTiles * heads) * windowsPerGroup;
        uint32_t rows = width - firstRow < tileRows ? width - firstRow : tileRows;
        uint32_t count = windows - firstWindow < windowsPerGroup ? windows - firstWindow : windowsPerGroup;
        DataCopyExtParams biasCopy{static_cast<uint16_t>(rows), width * uint32_t(sizeof(float)), 0, 0, 0};
        auto sharedBias = biases.AllocTensor<float>();
        DataCopyPad(sharedBias, bias[(head * width + firstRow) * width], biasCopy, padZero);
        biases.EnQue(sharedBias);
        sharedBias = biases.DeQue<float>();

        SoftMaxShapeInfo shape{rows, pitch, rows, width};
        SoftMaxTiling tiling;
        SoftMaxTilingFunc(scratchBytes, shape, tiling, sizeof(float), sizeof(float));
        for (uint32_t i = 0; i <= count; ++i) {
            if (i < count) {
                uint32_t window = firstWindow + i;
                uint32_t offset = ((window * heads + head) * width + firstRow) * pitch;
                auto next = inputs.AllocTensor<float>();
                DataCopy(next, scores[offset], rows * pitch);
                DataCopyPad(next[tileSize], mask[window * width],
                            DataCopyExtParams{1, width * uint32_t(sizeof(float)), 0, 0, 0}, padMasked);
                inputs.EnQue(next);
            }
            if (i == 0) continue;
            auto current = inputs.DeQue<float>();
            auto result = outputs.AllocTensor<float>();
            // Each repeat advances one score row and reuses the same mask addresses.
            for (uint32_t col = 0; col < pitch; col += 64) {
                uint64_t lanes = pitch - col < 64 ? pitch - col : 64;
                Add(result[col], current[col], current[tileSize + col], lanes,
                    static_cast<uint8_t>(rows), broadcastKey);
            }
            PipeBarrier<PIPE_V>();
            Add(current, result, sharedBias, rows * pitch);
            PipeBarrier<PIPE_V>();
            SoftMax<float, true>(result, current, scratch.Get<uint8_t>(), tiling, shape);
            outputs.EnQue(result);
            inputs.FreeTensor(current);

            result = outputs.DeQue<float>();
            uint32_t window = firstWindow + i - 1;
            uint32_t offset = ((window * heads + head) * width + firstRow) * pitch;
            DataCopy(probabilities[offset], result, rows * pitch);
            outputs.FreeTensor(result);
        }
        biases.FreeTensor(sharedBias);
    }
}
}

extern "C" __global__ __aicore__ void gems_triangle_locality(
        GM_ADDR scores, GM_ADDR mask, GM_ADDR bias, GM_ADDR probs,
        uint32_t windows, uint32_t width, uint32_t heads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    normalize(scores, mask, bias, probs, windows, width, heads);
}
