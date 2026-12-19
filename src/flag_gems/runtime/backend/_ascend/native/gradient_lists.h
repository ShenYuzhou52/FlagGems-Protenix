
// Vector lists use a single queue entry. Hold all storages until the last
// launch has been issued, including the device scalar used for clipping.
using Tensors = c10::List<at::Tensor>;
std::array<std::unique_ptr<c10::SafeKernelFunction>, 9> batches;
std::unique_ptr<torch::Library> batch_lib;
template <int mode>
void update_list(const c10::OperatorHandle &op, c10::DispatchKeySet keys, c10::Stack *st) {
  constexpr int count = mode == 5 ? 1 : (mode == 1 || mode == 2) ? 3 : (mode == 4 || mode == 8) ? 4 : 2;
  constexpr bool alloc = mode == 1 || mode == 5;
  constexpr bool pair = mode == 1 || mode == 2 || mode == 4 || mode == 8;
  constexpr bool triple = mode == 4 || mode == 8;
  auto fail = [&]() { batches[mode]->callBoxed(op, keys, st); };
  auto start = st->size() - count;
  auto *args = st->data() + start;
  if (!training_mode || !reducer || at::GradMode::is_enabled()) return fail();
  auto xs = args[0].toTensorList();
  if (xs.size() < 256 || xs.size() > 4096) return fail();
  double factor = 1.;
  if constexpr (mode == 8 || mode == 6) {
    const auto scales = args[count - 1].toList();
    if (scales.size() != xs.size() || !scales.get(0).isDouble()) return fail();
    factor = scales.get(0).toDouble();
    for (size_t i = 1; i < xs.size(); ++i)
      if (!scales.get(i).isDouble() || scales.get(i).toDouble() != factor) return fail();
  } else if constexpr (mode != 0 && mode != 5) {
    auto alpha = args[count - 1].toScalar();
    if (!alpha.isFloatingPoint()) return fail();
    factor = alpha.toDouble();
  }
  if (!std::isfinite(factor) || !std::isfinite(float(factor)) || (mode == 6 && float(factor) == 0.f) ||
      (mode == 2 && (factor < 0. || factor >= 0.5)))
    return fail();
  if constexpr (mode == 0) {
    auto t = args[1].toTensor();
    if (!flat_gradient(t) || t.dim() != 0) return fail();
  }
  Tensors ys = pair ? args[1].toTensorList() : xs;
  Tensors zs = triple ? args[2].toTensorList() : xs;
  if (ys.size() != xs.size() || zs.size() != xs.size()) return fail();
  std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
  ranges.reserve(3 * xs.size() + 1);
  auto span = [&](const at::Tensor &t) {
    auto p = uintptr_t(t.const_data_ptr());
    ranges.emplace_back(p, p + t.nbytes());
  };
  if constexpr (mode == 0) span(args[1].toTensor());
  for (size_t i = 0; i < xs.size(); ++i) {
    const auto &x = xs.get(i);
    if (!flat_gradient(x)) return fail();
    if constexpr (!alloc) span(x);
    if constexpr (pair) {
      const auto &y = ys.get(i);
      if (!flat_gradient(y) || x.sizes() != y.sizes()) return fail();
      if constexpr (!alloc) span(y);
    }
    if constexpr (triple) {
      const auto &z = zs.get(i);
      if (!flat_gradient(z) || z.sizes() != x.sizes()) return fail();
      if (z.const_data_ptr() != ys.get(i).const_data_ptr()) span(z);
    }
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second) return fail();
  c10::OptionalDeviceGuard guard(xs.get(0).device());
  auto fn = reduce_plan(10 + mode, 1, 1);
  if (!fn) return fail();
  Tensors outputs;
  if constexpr (alloc) {
    outputs.reserve(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) outputs.push_back(buffer(xs.get(i), xs.get(i).sizes()));
  } else
    outputs = xs;
  auto raw = c10_npu::getCurrentNPUStream(device_index).stream(false);
  auto scalar = mode == 0 ? args[1].toTensor() : at::Tensor();
  auto run = [=]() -> int {
    struct Args {
      void *control, *lock, *workspace, *x, *y, *z, *out;
      int32_t n;
      float scale;
      int32_t grid[3];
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
    for (size_t i = 0; i < xs.size(); ++i) {
      const auto &x = xs.get(i);
      int grid = std::min<int64_t>(48, (x.numel() + 2047) / 2048);
      Args args {
          reinterpret_cast<void *>(ptr),
          nullptr,
          nullptr,
          x.data_ptr(),
          mode == 0 ? scalar.data_ptr() : ys.get(i).data_ptr(),
          zs.get(i).data_ptr(),
          outputs.get(i).data_ptr(),
          int32_t(x.numel()),
          float(factor),
          {grid, 1, 1}
      };
      rc = launch(reinterpret_cast<const void *>(fn), grid, &args, sizeof(args), nullptr, raw);
      if (rc) return rc;
    }
    return 0;
  };
  at_npu::native::OpCommand::RunOpApiV3("_gems_update_vector", run, false);
  st->resize(start);
  if constexpr (alloc) st->emplace_back(std::move(outputs));
}
template <int mode>
void add_list(const char *name, const char *overload) {
  auto h = c10::Dispatcher::singleton().findSchemaOrThrow((std::string("aten::") + name).c_str(), overload);
  batches[mode] = std::make_unique<c10::SafeKernelFunction>(
      h.getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1));
  batch_lib->impl((std::string(name) + (*overload ? "." : "") + overload).c_str(),
                  torch::CppFunction::makeFromBoxedFunction<&update_list<mode>>());
}
