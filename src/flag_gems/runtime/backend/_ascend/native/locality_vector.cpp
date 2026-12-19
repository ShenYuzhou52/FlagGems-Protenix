#include "kernel_operator.h"
#include "lib/pad/broadcast.h"
#include "lib/activation/sigmoid.h"
using namespace AscendC;

namespace {
// Keep input, output and broadcast working sets together in the per-core UB.
constexpr uint32_t tileElements = 4096;

template <int op>
__aicore__ inline void compute(GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t size,
                              uint32_t periodA, uint32_t periodB, float scalar) {
    constexpr bool binary = op == 0 || op == 1 || op == 5 || op == 7;
    GlobalTensor<float> av, bv, out;
    av.SetGlobalBuffer((__gm__ float *)a);
    bv.SetGlobalBuffer((__gm__ float *)b);
    out.SetGlobalBuffer((__gm__ float *)y);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qa, qb;
    TQue<QuePosition::VECOUT, 2> qo;
    TBuf<TPosition::VECCALC> sourceBuffer, repeatBuffer;
    pipe.InitBuffer(qa, 2, tileElements * sizeof(float));
    if constexpr (binary) pipe.InitBuffer(qb, 2, tileElements * sizeof(float));
    pipe.InitBuffer(qo, 2, tileElements * sizeof(float));
    pipe.InitBuffer(sourceBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(repeatBuffer, tileElements * sizeof(float));
    const uint32_t period = periodA < periodB ? periodA : periodB;
    const bool cached = binary && period < size && period <= tileElements;
    const uint32_t chunk = cached ? tileElements / period * period : tileElements;
    auto repeated = repeatBuffer.Get<float>();
    if (cached) {
        auto source = sourceBuffer.Get<float>();
        const auto small = periodA < periodB ? av : bv;
        DataCopy(source, small, period);
        pipe_barrier(PIPE_ALL);
        uint32_t destinationShape[2] = {chunk / period, period};
        uint32_t sourceShape[2] = {1, period};
        Broadcast<float, 2, 0>(repeated, source, destinationShape, sourceShape);
        pipe_barrier(PIPE_V);
    }
    // Adjacent chunks retain nearby operands. Small broadcast inputs stay in UB.
    const uint32_t tiles = cached ? (size + chunk - 1) / chunk
                                 : size / period * ((period + chunk - 1) / chunk);
    for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        uint32_t offset, position, count;
        if (cached) {
            offset = tile * chunk;
            position = 0;
            count = size - offset < chunk ? size - offset : chunk;
        } else {
            const uint32_t tilesPerPeriod = (period + chunk - 1) / chunk;
            position = tile % tilesPerPeriod * chunk;
            offset = tile / tilesPerPeriod * period + position;
            count = period - position < chunk ? period - position : chunk;
        }
        if constexpr (op == 10) {
            auto result = qo.AllocTensor<float>();
            Duplicate(result, scalar, count);
            qo.EnQue(result);
            result = qo.DeQue<float>();
            DataCopy(out[offset], result, count);
            qo.FreeTensor(result);
            continue;
        }
        auto x = qa.AllocTensor<float>();
        if (!cached || periodA == size) DataCopy(x, av[periodA == size ? offset : position], count);
        qa.EnQue(x);
        if constexpr (binary) {
            auto z = qb.AllocTensor<float>();
            if (!cached || periodB == size) DataCopy(z, bv[periodB == size ? offset : position], count);
            qb.EnQue(z);
        }
        x = qa.DeQue<float>();

        auto result = qo.AllocTensor<float>();
        if constexpr (binary) {
            auto z = qb.DeQue<float>();
            auto left = cached && periodA != size ? repeated : x;
            auto right = cached && periodB != size ? repeated : z;
            if constexpr (op == 0 || op == 7) {
                if (scalar == 1.0f) {
                    if constexpr (op == 0) Add(result, left, right, count);
                    else Sub(result, left, right, count);
                } else {
                    Muls(result, right, scalar, count);
                    pipe_barrier(PIPE_V);
                    if constexpr (op == 0) Add(result, left, result, count);
                    else Sub(result, left, result, count);
                }
            }
            if constexpr (op == 1) Mul(result, left, right, count);
            if constexpr (op == 5) Div(result, left, right, count);
            qb.FreeTensor(z);
        } else if constexpr (op == 2) Muls(result, x, scalar, count);
        else if constexpr (op == 3) Silu(result, x, count);
        else if constexpr (op == 4) {
            Sigmoid(result, x, count);
        } else if constexpr (op == 6) Adds(result.ReinterpretCast<int32_t>(), x.ReinterpretCast<int32_t>(), int32_t(0), count);
        else if constexpr (op == 8) {
            Duplicate(result, scalar, count);
            pipe_barrier(PIPE_V);
            Div(result, x, result, count);
        } else if constexpr (op == 9) Muls(result, x, -1.0f, count);
        qo.EnQue(result);
        qa.FreeTensor(x);
        result = qo.DeQue<float>();
        DataCopy(out[offset], result, count);
        qo.FreeTensor(result);
    }
}
}

// Direct ccec builds must match the 56-byte Arguments layout used by the
// host dispatcher, including the reserved overflow status pointer.
extern "C" __global__ __aicore__ void gems_locality_vector_0(
    GM_ADDR a, GM_ADDR b, GM_ADDR y, uint32_t size, uint32_t periodA,
    uint32_t periodB, float scalar, uint32_t op, GM_ADDR overflowStatus) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (op == 0) compute<0>(a, b, y, size, periodA, periodB, scalar);
    if (op == 1) compute<1>(a, b, y, size, periodA, periodB, scalar);
    if (op == 2) compute<2>(a, b, y, size, periodA, periodB, scalar);
    if (op == 3) compute<3>(a, b, y, size, periodA, periodB, scalar);
    if (op == 4) compute<4>(a, b, y, size, periodA, periodB, scalar);
    if (op == 5) compute<5>(a, b, y, size, periodA, periodB, scalar);
    if (op == 6) compute<6>(a, b, y, size, periodA, periodB, scalar);
    if (op == 7) compute<7>(a, b, y, size, periodA, periodB, scalar);
    if (op == 8) compute<8>(a, b, y, size, periodA, periodB, scalar);
    if (op == 9) compute<9>(a, b, y, size, periodA, periodB, scalar);
    if (op == 10) compute<10>(a, b, y, size, periodA, periodB, scalar);
}

// AscendCL needs the AIV kernel type when loading the standalone ELF.
static const uint32_t aivInfo[2]
    __attribute__((used, section(".ascend.meta.gems_locality_vector_0"))) = {0x40001, 3};
