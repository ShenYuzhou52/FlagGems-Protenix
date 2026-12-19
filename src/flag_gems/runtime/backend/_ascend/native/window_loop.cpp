// Submit a packed FP32 attention tile sequence on the caller's current stream.
// The caller retains all buffers and ELF handles until the final submission.
#include <dlfcn.h>
#include <array>
#include <cstdint>

namespace {
using Launch = int (*)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
using Normalize =
    uint32_t (*)(uint32_t, void *, void *, void *, void *, void *, uint32_t, uint32_t, uint32_t);
int product(Launch launch, void *stream, const uintptr_t *kernel, float *a, float *b, float *out) {
  std::array<uintptr_t, 32> args {uintptr_t(a), uintptr_t(b), uintptr_t(out)};
  if (!kernel[0] || !kernel[1] || kernel[2] < 24 || kernel[2] > sizeof(args)) return -1;
  return launch(reinterpret_cast<void *>(kernel[0]),
                kernel[1],
                stream,
                nullptr,
                args.data(),
                kernel[2],
                nullptr,
                0);
}
}  // namespace

static int submit(void *stream,
                  Normalize normalize,
                  const uintptr_t *kernels,
                  float *q,
                  float *k,
                  float *v,
                  float *mask,
                  float *bias,
                  float *scores,
                  float *out,
                  uint32_t batch,
                  uint32_t block,
                  uint32_t heads,
                  uint32_t rows,
                  uint32_t channels,
                  void *pipe,
                  uint32_t valid,
                  float *prob = nullptr) {
  static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
  static auto launch = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
  if (!launch || (!normalize && !pipe) || !block || !batch) return -1;
  if (pipe && (!valid || valid > rows || rows % 64 || rows < 192 || rows > 1536 || heads != 8 ||
               channels != 32 || size_t(block) * heads * rows * rows > (112u << 18)))
    return -1;
  if (prob && (!pipe || rows % 128 != 64 || prob == scores)) return -1;
  size_t stride = size_t(heads) * rows * channels;
  size_t padded = size_t(heads) * ((rows + 7) / 8 * 8) * channels;
  for (uint32_t start = 0; start < batch; start += block) {
    uint32_t count = batch - start < block ? batch - start : block;
    auto pair = kernels + (count == block ? 0 : 6);
    int rc = product(launch,
                     stream,
                     pair,
                     q + start * stride,
                     k + start * (padded + (prob ? 64 * heads * channels : 0)),
                     scores);
    if (rc) return rc;
    if (prob) {
      struct WideArgs {
        float *scores, *mask, *bias, *result;
        uint32_t windows, pitch, heads, valid, budget;
      };
      WideArgs args {scores, mask + size_t(start) * rows, bias, prob, count, rows, heads, valid, 6144};
      rc = launch(pipe, 48, stream, nullptr, &args, sizeof(args), nullptr, 0);
    } else if (pipe) {
      // Every slice reuses the same GM score allocation. Padding queries
      // are never consumed outside their own (discarded) output rows.
      struct Args {
        float *scores, *mask, *bias;
        uint32_t windows, pitch, heads, valid, budget;
      };
      Args args {scores, mask + size_t(start) * rows, bias, count, rows, heads, valid, 6144};
      rc = launch(pipe, 48, stream, nullptr, &args, sizeof(args), nullptr, 0);
    } else {
      rc = normalize(48, stream, scores, mask + size_t(start) * rows, bias, scores, count, rows, heads);
    }
    if (rc) return rc;
    rc = product(launch, stream, pair + 3, prob ? prob : scores, v + start * padded, out + start * stride);
    if (rc) return rc;
  }
  return 0;
}

extern "C" int submit_windows(void *stream,
                              Normalize normalize,
                              const uintptr_t *kernels,
                              float *q,
                              float *k,
                              float *v,
                              float *mask,
                              float *bias,
                              float *scores,
                              float *out,
                              uint32_t batch,
                              uint32_t block,
                              uint32_t heads,
                              uint32_t rows,
                              uint32_t channels) {
  return submit(stream,
                normalize,
                kernels,
                q,
                k,
                v,
                mask,
                bias,
                scores,
                out,
                batch,
                block,
                heads,
                rows,
                channels,
                nullptr,
                rows);
}
extern "C" int submit_pipelined_windows(void *stream,
                                        void *pipe,
                                        const uintptr_t *kernels,
                                        float *q,
                                        float *k,
                                        float *v,
                                        float *mask,
                                        float *bias,
                                        float *scores,
                                        float *out,
                                        uint32_t batch,
                                        uint32_t block,
                                        uint32_t heads,
                                        uint32_t rows,
                                        uint32_t channels,
                                        uint32_t valid) {
  return submit(stream,
                nullptr,
                kernels,
                q,
                k,
                v,
                mask,
                bias,
                scores,
                out,
                batch,
                block,
                heads,
                rows,
                channels,
                pipe,
                valid);
}

extern "C" int submit_wide_windows(void *stream,
                                   void *pipe,
                                   const uintptr_t *kernels,
                                   float *q,
                                   float *k,
                                   float *v,
                                   float *mask,
                                   float *bias,
                                   float *scores,
                                   float *out,
                                   float *prob,
                                   uint32_t batch,
                                   uint32_t block,
                                   uint32_t heads,
                                   uint32_t rows,
                                   uint32_t channels,
                                   uint32_t valid) {
  return submit(stream,
                nullptr,
                kernels,
                q,
                k,
                v,
                mask,
                bias,
                scores,
                out,
                batch,
                block,
                heads,
                rows,
                channels,
                pipe,
                valid,
                prob);
}
