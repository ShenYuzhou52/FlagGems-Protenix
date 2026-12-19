// Submit a packed FP32 attention tile sequence on the caller's current stream.
// The caller retains all buffers and ELF handles until the final submission.
#include <dlfcn.h>
#include <array>
#include <cstdint>
#include <new>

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

// Cross-window pipeline. Only the vector kernel runs on the side stream.
// Re-recordable events snapshot exactly the work preceding each record.
struct Lane {
  using EventFn = int (*)(void *, void *);
  void *side = nullptr, *ready = nullptr, *done[2] {};
  EventFn record, wait;
  int (*sync)(void *);
  int (*drop)(void *);
  int (*release)(void *);
  int signal(void *src, void *dst, void *ev) {
    int rc = record(ev, src);
    return rc ? rc : wait(dst, ev);
  }
  ~Lane() {
    if (side) sync(side);
    if (ready) drop(ready);
    for (void *e : done)
      if (e) drop(e);
    if (side) release(side);
  }
};
extern "C" Lane *make_lane() {
  static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) return nullptr;
  using Stream = int (*)(void **);
  using Create = int (*)(void **, uint32_t);
  using Action = int (*)(void *);
  auto create = reinterpret_cast<Create>(dlsym(lib, "aclrtCreateEventExWithFlag"));
  auto stream = reinterpret_cast<Stream>(dlsym(lib, "aclrtCreateStream"));
  auto p = new (std::nothrow) Lane {};
  if (!p) return nullptr;
  p->sync = reinterpret_cast<Action>(dlsym(lib, "aclrtSynchronizeStream"));
  p->drop = reinterpret_cast<Action>(dlsym(lib, "aclrtDestroyEvent"));
  p->release = reinterpret_cast<Action>(dlsym(lib, "aclrtDestroyStream"));
  p->record = reinterpret_cast<Lane::EventFn>(dlsym(lib, "aclrtRecordEvent"));
  p->wait = reinterpret_cast<Lane::EventFn>(dlsym(lib, "aclrtStreamWaitEvent"));
  if (!create || !stream || !p->sync || !p->drop || !p->release || !p->record || !p->wait ||
      stream(&p->side) || create(&p->ready, 1) || create(&p->done[0], 1) || create(&p->done[1], 1)) {
    delete p;
    return nullptr;
  }
  return p;
}
extern "C" void destroy_lane(Lane *p) {
  delete p;
}

extern "C" int submit_cv_windows(void *stream,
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
                                 Lane *lane,
                                 uint32_t batch,
                                 uint32_t block,
                                 uint32_t heads,
                                 uint32_t rows,
                                 uint32_t channels,
                                 uint32_t valid) {
  static void *lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
  static auto launch = reinterpret_cast<Launch>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
  if (!launch || !pipe || !lane || !block || !batch || !valid || valid > rows || rows % 64 || rows < 192 ||
      rows > 1536 || heads != 8 || channels != 32 || (prob && (rows % 128 != 64 || prob == scores)))
    return -1;
  size_t width = rows + (prob ? 64 : 0);
  size_t stride = size_t(heads) * rows * channels;
  size_t region = size_t(block) * heads * rows;
  if (region * (width + (prob ? rows : 0)) > (80u << 18) || block > batch) return -1;
  auto drain = [&](int rc) {
    lane->sync(lane->side);
    return rc;
  };
  // QK(i+1) can run beside normalization(i). PV(i) releases slot i for QK(i+2).
  uint32_t tiles = (batch + block - 1) / block;
  for (uint32_t i = 0; i <= tiles; ++i) {
    int rc;
    if (i < tiles) {
      uint32_t start = i * block, slot = i & 1;
      uint32_t count = batch - start < block ? batch - start : block;
      auto pair = kernels + (count == block ? 0 : 6);
      auto s = scores + slot * region * width;
      rc = product(launch, stream, pair, q + start * stride, k + start * heads * width * channels, s);
      if (rc) return drain(rc);
      rc = lane->signal(stream, lane->side, lane->ready);
      if (rc) return drain(rc);
      if (prob) {
        struct Args {
          float *s, *m, *b, *p;
          uint32_t n, r, h, v, budget;
        };
        Args args {s,
                   mask + size_t(start) * rows,
                   bias,
                   prob + slot * region * rows,
                   count,
                   rows,
                   heads,
                   valid,
                   6144};
        rc = launch(pipe, 48, lane->side, nullptr, &args, sizeof(args), nullptr, 0);
      } else {
        struct Args {
          float *s, *m, *b;
          uint32_t n, r, h, v, budget;
        };
        Args args {s, mask + size_t(start) * rows, bias, count, rows, heads, valid, 6144};
        rc = launch(pipe, 48, lane->side, nullptr, &args, sizeof(args), nullptr, 0);
      }
      if (rc) return drain(rc);
      rc = lane->record(lane->done[slot], lane->side);
      if (rc) return drain(rc);
    }
    if (i) {
      uint32_t start = (i - 1) * block, slot = (i - 1) & 1;
      auto pair = kernels + (batch - start < block ? 6 : 0);
      rc = lane->wait(stream, lane->done[slot]);
      if (rc) return drain(rc);
      rc = product(launch,
                   stream,
                   pair + 3,
                   (prob ? prob : scores) + slot * region * rows,
                   v + start * stride,
                   out + start * stride);
      if (rc) return drain(rc);
    }
  }
  return 0;
}
