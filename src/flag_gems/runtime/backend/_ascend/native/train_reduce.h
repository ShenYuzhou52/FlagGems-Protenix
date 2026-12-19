// Included by the 910C vector dispatcher inside its anonymous namespace.
using Reducer = uintptr_t (*)(int, int, int);
Reducer reducer = nullptr;
std::map<std::array<int, 3>, uintptr_t> reductions;

uintptr_t reduce_plan(int mode, int n, int d) {
  if (!reducer || n <= 0 || d <= 0 || int64_t(n) * d > (32 << 20)) return 0;
  std::array<int, 3> key {mode, n, d};
  std::unique_lock<std::mutex> lock(row_lock);
  auto it = reductions.find(key);
  if (it != reductions.end()) return it->second;
  lock.unlock();
  auto f = reducer(mode, n, d);
  lock.lock();
  return reductions.emplace(key, f).first->second;
}
using Inputs = std::array<at::Tensor, 8>;
void execute_reduction(uintptr_t fn, const Inputs &inputs, const char *label) {
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto call = [=]() -> int {
    struct Args {
      void *control, *lock, *workspace;
      void *p[8];
      int32_t grid[3];
    };
    Args args {
        nullptr,
        nullptr,
        nullptr,
        { },
        { 48, 1, 1}
    };
    for (int i = 0; i < 8; ++i) args.p[i] = inputs[i].data_ptr();
    static void *lib = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    using Get = int (*)(uint64_t *, uint32_t *);
    using Run = int (*)(const void *, uint32_t, void *, uint32_t, void *, void *);
    static auto ctrl = reinterpret_cast<Get>(dlsym(lib, "rtGetC2cCtrlAddr"));
    static auto launch = reinterpret_cast<Run>(dlsym(lib, "rtKernelLaunch"));
    if (!ctrl || !launch) return -1;
    uint64_t ptr = 0;
    uint32_t len = 0;
    int rc = ctrl(&ptr, &len);
    if (rc) return rc;
    args.control = reinterpret_cast<void *>(ptr);
    return launch(reinterpret_cast<const void *>(fn), 48, &args, sizeof(args), nullptr, raw);
  };
  at_npu::native::OpCommand::RunOpApiV3(label, call, false);
}
bool flat_gradient(const at::Tensor &x);
bool packed_float(const at::Tensor &x) {
  return standard(x) && x.is_contiguous() && x.numel() <= (32 << 20);
}
at::Tensor buffer(const at::Tensor &x, at::IntArrayRef shape) {
  return at_npu::native::OpPreparation::apply_tensor_without_format(x, shape);
}
void norm_backward(const c10::OperatorHandle &h, c10::DispatchKeySet keys, c10::Stack *st) {
  auto idx = st->size() - 8;
  auto *args = st->data() + idx;
  auto fail = [&]() { originals[NormBack]->callBoxed(h, keys, st); };
  if (!reducer || at::GradMode::is_enabled() || !args[5].isTensor()) return fail();
  auto g = args[0].toTensor(), x = args[1].toTensor(), m = args[3].toTensor(), r = args[4].toTensor(),
       w = args[5].toTensor();
  auto shape = args[2].toIntList();
  auto mask = args[7].toBoolList();
  if (!packed_float(x) || x.dim() < 2 || !packed_float(g) || x.sizes() != g.sizes() || shape.size() != 1 ||
      shape.get(0) != x.size(-1) || !packed_float(w) || w.dim() != 1 || w.numel() != x.size(-1) ||
      x.size(-1) > 1024 || !flat_gradient(m) || !flat_gradient(r) || m.sizes() != r.sizes() ||
      m.numel() != x.numel() / x.size(-1) || !mask.get(0) || !mask.get(1))
    return fail();
  if (mask.get(2) &&
      (!args[6].isTensor() || !packed_float(args[6].toTensor()) || args[6].toTensor().sizes() != w.sizes()))
    return fail();
  c10::OptionalDeviceGuard guard(x.device());
  int d = x.size(-1), n = m.numel();
  auto rows = reduce_plan(0, n, d), cols = reduce_plan(4, 48, d);
  if (!rows || !cols) return fail();
  auto dx = buffer(x, x.sizes()), a = buffer(x, {48, d}), b = buffer(x, {48, d});
  auto dw = buffer(w, {d}), db = buffer(w, {d});
  execute_reduction(rows, {x, g, w, m, r, dx, a, b}, "_gems_row_backward");
  execute_reduction(cols, {a, b, a, a, a, a, dw, db}, "_gems_column_sum");
  st->resize(idx);
  st->emplace_back(dx);
  st->emplace_back(dw);
  st->emplace_back(mask.get(2) ? db : at::Tensor());
}
template <int slot, int mode>
void grad_rows(const c10::OperatorHandle &h, c10::DispatchKeySet keys, c10::Stack *st) {
  auto idx = st->size() - (mode == 2 ? 2 : 4);
  auto *args = st->data() + idx;
  auto fail = [&]() { originals[slot]->callBoxed(h, keys, st); };
  auto x = args[1].toTensor(), g = args[0].toTensor();
  if (!reducer || at::GradMode::is_enabled() || !packed_float(x) || !packed_float(g) ||
      x.sizes() != g.sizes() || x.dim() < 2 || x.size(-1) < 8 || x.size(-1) > 1024)
    return fail();
  if constexpr (mode == 1) {
    if ((args[2].toInt() != -1 && args[2].toInt() != x.dim() - 1) || args[3].toScalarType() != at::kFloat)
      return fail();
  }
  c10::OptionalDeviceGuard guard(x.device());
  int d = x.size(-1);
  auto fn = reduce_plan(mode, x.numel() / d, d);
  if (!fn) return fail();
  auto y = buffer(x, x.sizes());
  execute_reduction(fn, {x, g, x, x, x, y, y, y}, "_gems_row_backward");
  st->resize(idx);
  st->emplace_back(y);
}
void sum_columns(const c10::OperatorHandle &h, c10::DispatchKeySet keys, c10::Stack *st) {
  auto idx = st->size() - 4;
  auto *args = st->data() + idx;
  auto fail = [&]() { originals[SumColumns]->callBoxed(h, keys, st); };
  auto x = args[0].toTensor();
  if (!reducer || !packed_float(x) || x.dim() < 2 || x.size(0) < 2 || x.size(0) > 2048 ||
      !args[1].isIntList() || args[1].toIntList().size() != 1 || args[1].toIntList().get(0) != 0 ||
      (!args[3].isNone() && args[3].toScalarType() != at::kFloat))
    return fail();
  int d = x.numel() / x.size(0);
  if (d < 32 || d > 32768 || d % 8) return fail();
  c10::OptionalDeviceGuard guard(x.device());
  auto fn = reduce_plan(5, x.size(0), d);
  if (!fn) return fail();
  auto shape = x.sizes().vec();
  if (args[2].toBool())
    shape[0] = 1;
  else
    shape.erase(shape.begin());
  auto y = buffer(x, shape);
  execute_reduction(fn, {x, x, x, x, x, y, y, y}, "_gems_column_sum");
  st->resize(idx);
  st->emplace_back(y);
}
bool transposed_matrix(const at::Tensor &x, const at::Tensor &y) {
  if (!reducer || !packed_float(y) || !standard(x) || x.sizes() != y.sizes() || x.dim() < 2 ||
      x.size(-1) < 4 || x.size(-1) > 2048 || x.stride(-1) != x.numel() / x.size(-1))
    return false;
  int64_t expected = 1;
  for (int i = x.dim() - 2; i >= 0; --i) {
    if (x.size(i) > 1 && x.stride(i) != expected) return false;
    expected *= x.size(i);
  }
  return true;
}

bool flat_gradient(const at::Tensor &x) {
  if (!x.defined() || x.device().type() != c10::DeviceType::PrivateUse1 || x.get_device() != device_index ||
      x.is_nested() || x.layout() != at::kStrided || x.scalar_type() != at::kFloat || !x.is_contiguous() ||
      x.is_neg() || x.numel() <= 0 || x.numel() > (32 << 20) || x.has_names() || x._fw_grad(0).defined() ||
      uintptr_t(x.data_ptr()) % 16)
    return false;
  int fmt = at_npu::native::get_npu_format(x);
  return fmt == 0 || fmt == 2 || fmt == ACL_FORMAT_NCDHW;
}
at::Tensor partial_norms(at::TensorList xs) {
  if (!training_mode || !reducer || xs.empty() || xs.size() > 8192 || at::GradMode::is_enabled()) return {};
  for (const auto &t : xs)
    if (!flat_gradient(t)) return {};
  auto device = xs.front().device();
  c10::OptionalDeviceGuard guard(device);
  auto fn = reduce_plan(8, 1, 1);
  if (!fn) return {};
  auto inputs = xs.vec();
  auto partial = buffer(xs.front(), {int64_t(xs.size()), 48});
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto run = [fn, raw, partial, inputs = std::move(inputs)]() -> int {
    struct Args {
      void *control, *lock, *workspace, *x, *out;
      int32_t n, grid[3];
    };
    static void *lib = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    using Get = int (*)(uint64_t *, uint32_t *);
    using Run = int (*)(const void *, uint32_t, void *, uint32_t, void *, void *);
    static auto ctrl = reinterpret_cast<Get>(dlsym(lib, "rtGetC2cCtrlAddr"));
    static auto launch = reinterpret_cast<Run>(dlsym(lib, "rtKernelLaunch"));
    if (!ctrl || !launch) return -1;
    uint64_t ptr = 0;
    uint32_t len = 0;
    int rc = ctrl(&ptr, &len);
    if (rc) return rc;
    float *out = partial.data_ptr<float>();
    for (const auto &x : inputs) {
      Args args {
          reinterpret_cast<void *>(ptr),
          nullptr,
          nullptr,
          x.data_ptr(),
          out,
          int32_t(x.numel()),
          {48, 1, 1}
      };
      rc = launch(reinterpret_cast<const void *>(fn), 48, &args, sizeof(args), nullptr, raw);
      if (rc) return rc;
      out += 48;
    }
    return 0;
  };
  at_npu::native::OpCommand::RunOpApiV3("_gems_l2_partial", run, false);
  return partial;
}
TORCH_LIBRARY_FRAGMENT(flag_gems_ascend, m) {
  m.def("partial_norms(Tensor[] xs) -> Tensor", TORCH_FN(partial_norms));
}
