#include <map>
#include <mutex>
#include <tuple>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>



/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
#ifndef TRITON_NPU_HEADERS
#define TRITON_NPU_HEADERS

#include <assert.h>
#include <stdbool.h>
#include <string>
#include <sys/syscall.h>
#include <vector>
#include <Python.h>
#include "runtime/runtime/rt.h"
#include <acl/acl.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#endif




#define PY_SSIZE_T_CLEAN

#define TENSOR_KIND_INPUT 0
#define TENSOR_KIND_OUTPUT 1
#define TENSOR_KIND_INPUT_OUTPUT 2


extern "C" {
  typedef int (* callback)(unsigned int type, void* data, unsigned int len);
  extern int MsprofReportApi(unsigned int  agingFlag, const MsprofApi *api);
  extern unsigned long int  MsprofSysCycleTime();
  extern int MsprofRegisterCallback(unsigned int moduleId, callback handle);
  static unsigned int __MsprofFlagL0  = 0;
  static unsigned int __MsprofFlagL1  = 0;

  int ProfCtrlHandle(unsigned int CtrlType, void* CtrlData, unsigned int DataLen) {
    if ((CtrlData == nullptr) || (DataLen == 0U)) {
      return 1;
    }

    if (CtrlType == 1) {
      MsprofCommandHandle* handle = (MsprofCommandHandle *)(CtrlData);
      if (handle->type >= 6)  // 6 is not used here
        return 1;
      if (handle->type == 1) {  // init - 0  , start - 1
        __MsprofFlagL0 = ((0x00000800ULL & handle->profSwitch) == 0x00000800ULL) ? 1 : 0;
        __MsprofFlagL1 = ((0x00000002ULL & handle->profSwitch) == 0x00000002ULL) ? 1 : 0;
      }
    }
    return 0;
  }
}



typedef struct _DevicePtrInfo {
  void *dev_ptr;
  bool valid;
} DevicePtrInfo;

static inline DevicePtrInfo getPointer(PyObject *obj, int idx) {
  DevicePtrInfo ptr_info;
  ptr_info.dev_ptr = 0;
  ptr_info.valid = true;
  if (PyLong_Check(obj)) {
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(obj));
    return ptr_info;
  }
  if (obj == Py_None) {
    // valid nullptr
    return ptr_info;
  }
  PyObject *ptr = PyObject_GetAttrString(obj, "data_ptr");
  if(ptr){
    PyObject *empty_tuple = PyTuple_New(0);
    PyObject *ret = PyObject_Call(ptr, empty_tuple, NULL);
    Py_DECREF(empty_tuple);
    Py_DECREF(ptr);
    if (!PyLong_Check(ret)) {
      PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(ret));
    if(!ptr_info.dev_ptr)
      return ptr_info;
    aclrtPtrAttributes attributes;
    aclError status = aclrtPointerGetAttributes(ptr_info.dev_ptr, &attributes);

    if (status == ACL_SUCCESS) {
      if (attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE && attributes.location.type != 4) {
        Py_DECREF(ret);
        PyErr_Format(PyExc_ValueError,
                     "Pointer argument (at %d) cannot be accessed from Triton (cpu tensor?)", idx);
        ptr_info.valid = false;
        return ptr_info;
      }
    } else {
      Py_DECREF(ret);
      PyErr_Format(PyExc_RuntimeError,
                   "Failed to query pointer attributes at argument %d. "
                   "Error code: %d. This may indicate invalid memory address "
                   "or NPU device error.",
                   idx, status);
      ptr_info.valid = false;
      return ptr_info;
      }
    Py_DECREF(ret);
    return ptr_info;
  }
  PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr method");
  ptr_info.valid = false;
  return ptr_info;
}


static void _launch(const char* kernelName, const void* func, rtStream_t stream, int gridX, int gridY, int gridZ, std::vector<std::vector<int64_t>> &tensorShapes, std::vector<int> &tensorKinds, void* arg0, void* arg1, void* arg2, void* arg3, int32_t arg4, int32_t arg5, int32_t arg6) {
  // only 1D parallelization is supported for NPU
  // Pointer type becomes flattend 1-D Memref tuple: base_ptr, data_ptr, offset, shape, stride
  // base_ptr offset shape and stride are not used, arbitrarily set for now
  std::string name = "";
  name.append(kernelName);
  void *workspace_addr_ptr = NULL;
  uint32_t blockNum4Workspace = gridX * gridY * gridZ;


  auto launch_call = [=]() -> rtError_t {

    uint32_t blockNum = gridX * gridY * gridZ;

    #ifdef ENABLE_GRID_WARN_PRINT
      static bool warned = false;
      if (!warned && blockNum > (uint32_t)48) {
        printf("WARNING: Grid %u > physical limit 48, performance maybe reduced.\n",blockNum);
        warned = true;
    }
    #endif

    // set mixBlockNumRation for nodeBasicBlockDim for msprof report
    uint32_t mixBlockNumRation = 0;
    uint32_t nodeBasicBlockDim = (mixBlockNumRation << 16) + blockNum;


    rtError_t ret = RT_ERROR_NONE;
    void *ffts_addr = NULL; uint32_t ffts_len; ret = rtGetC2cCtrlAddr((uint64_t*)&ffts_addr, &ffts_len);
    if (ret != RT_ERROR_NONE) return ret;
    // stub argument for workspace
    void *syncBlockLock_ptr = NULL;
    uint16_t ModuleId = 0;


    struct __attribute__((packed)) {
      void* ffts_addr __attribute__((aligned(8)));
      void* syncBlockLock __attribute__((aligned(8)));
      void* workspace_addr __attribute__((aligned(8)));
      void* arg0 __attribute__((aligned(8))); void* arg1 __attribute__((aligned(8))); void* arg2 __attribute__((aligned(8))); void* arg3 __attribute__((aligned(8))); int32_t arg4 __attribute__((aligned(4))); int32_t arg5 __attribute__((aligned(4))); int32_t arg6 __attribute__((aligned(4)));
      int32_t gridX __attribute__((aligned(4))); int32_t gridY __attribute__((aligned(4))); int32_t gridZ __attribute__((aligned(4)));

    } args = {
      static_cast<void*>(ffts_addr),
      nullptr,
      nullptr,
      static_cast<void*>(arg0), static_cast<void*>(arg1), static_cast<void*>(arg2), static_cast<void*>(arg3), static_cast<int32_t>(arg4), static_cast<int32_t>(arg5), static_cast<int32_t>(arg6),
      static_cast<int32_t>(gridX), static_cast<int32_t>(gridY), static_cast<int32_t>(gridZ)

    };

    unsigned long int beginTime = 0;
    unsigned long int endTime = 0;
    unsigned long int opNameHashID = 0;
    unsigned int threadId = 0;
    char* _kernelName = const_cast<char*>(name.c_str());
    size_t length = name.length();
    if (__MsprofFlagL0 || __MsprofFlagL1)
    {
      beginTime = MsprofSysCycleTime();
    }


    ret = rtKernelLaunch(func, blockNum, static_cast<void*>(&args), sizeof(args), NULL, stream);




    if (__MsprofFlagL0 || __MsprofFlagL1)
    {
      endTime = MsprofSysCycleTime();
      opNameHashID = MsprofGetHashId(_kernelName, length);
      threadId = (unsigned int)(syscall(SYS_gettid));
      MsprofApi info;
      info.level = MSPROF_REPORT_NODE_LEVEL;
      info.magicNumber = 0x5a5a;      //MSPROF_REPORT_DATA_MAGIC_NUM
      info.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
      info.threadId = threadId;
      info.reserve = 0;
      info.beginTime = beginTime;
      info.endTime = endTime;
      info.itemId = opNameHashID;
      MsprofReportApi(false, &info);
    }
    if (__MsprofFlagL1)
    {
      MsprofCompactInfo nodeBasicInfo;
      nodeBasicInfo.level = MSPROF_REPORT_NODE_LEVEL;
      nodeBasicInfo.magicNumber = 0x5a5a;      //MSPROF_REPORT_DATA_MAGIC_NUM
      nodeBasicInfo.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
      nodeBasicInfo.threadId = threadId;
      nodeBasicInfo.timeStamp = endTime;
      nodeBasicInfo.data.nodeBasicInfo.opName = opNameHashID;
      nodeBasicInfo.data.nodeBasicInfo.opType = opNameHashID;
      nodeBasicInfo.data.nodeBasicInfo.taskType = MSPROF_GE_TASK_TYPE_AIV;
      nodeBasicInfo.data.nodeBasicInfo.blockDim = nodeBasicBlockDim;
      MsprofReportCompactInfo(0, static_cast<void *>(&nodeBasicInfo), sizeof(MsprofCompactInfo));

      // 'mix' kernel need to report the ctxID
      if (false > 0) {
        MsprofAdditionalInfo info;
        info.level = MSPROF_REPORT_NODE_LEVEL;
        info.type = MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE;
        info.threadId = threadId;
        info.timeStamp = endTime;
        MsprofContextIdInfo ctxId;
        ctxId.opName = opNameHashID;
        ctxId.ctxIdNum = 1;
        for (uint32_t i = 0; i < ctxId.ctxIdNum; i++) {
          ctxId.ctxIds[i] = i;
        }
        size_t copyLen = sizeof(MsprofContextIdInfo);
        if (copyLen > MSPROF_ADDTIONAL_INFO_DATA_LENGTH) {
          copyLen = MSPROF_ADDTIONAL_INFO_DATA_LENGTH;
        }
        memcpy(info.data, &ctxId, copyLen);
        MsprofReportAdditionalInfo(false, static_cast<void *>(&info), sizeof(MsprofAdditionalInfo));
      }

      // Report tensor info
      int max_tensors_num = tensorShapes.size() < MSPROF_GE_TENSOR_DATA_NUM ? tensorShapes.size() : MSPROF_GE_TENSOR_DATA_NUM;
      MsprofAdditionalInfo tensorInfo;
      tensorInfo.level = MSPROF_REPORT_NODE_LEVEL;
      tensorInfo.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;
      tensorInfo.threadId = threadId;
      tensorInfo.timeStamp = endTime;
      auto profTensorData = reinterpret_cast<MsprofTensorInfo *>(tensorInfo.data);
      profTensorData->opName = opNameHashID;
      int tensorCount = 0;
      int dataTypes[MSPROF_GE_TENSOR_DATA_NUM];
      if (tensorShapes.size() > 0) {
        dataTypes[0] = 0;
dataTypes[1] = 0;
dataTypes[2] = 0;
dataTypes[3] = 0;
      }
      for (int i = 0; i < tensorShapes.size() && tensorCount < MSPROF_GE_TENSOR_DATA_NUM; i++) {
        auto fillTensorData = [&](int index, int tensorType) {
          profTensorData->tensorData[index].tensorType = tensorType;
          profTensorData->tensorData[index].format = 2; // GeDataFormat: ND = 2
          profTensorData->tensorData[index].dataType = dataTypes[i];
          int nDim = tensorShapes[i].size();
          nDim = nDim < MSPROF_GE_TENSOR_DATA_SHAPE_LEN ? nDim : MSPROF_GE_TENSOR_DATA_SHAPE_LEN;
          for (int j = 0; j < nDim; j++) {
            profTensorData->tensorData[index].shape[j] = tensorShapes[i][j];
          }
          for (int j = nDim; j < MSPROF_GE_TENSOR_DATA_SHAPE_LEN; j++) {
            profTensorData->tensorData[index].shape[j] = 0;
          }
        };
        int tensorType = (i < tensorKinds.size()) ? tensorKinds[i] : 0;  // DeFault tensor type is input
        if (tensorType == TENSOR_KIND_INPUT || tensorType == TENSOR_KIND_INPUT_OUTPUT) {
          fillTensorData(tensorCount, MSPROF_GE_TENSOR_TYPE_INPUT);
          tensorCount++;
        }
        if ((tensorType == TENSOR_KIND_OUTPUT || tensorType == TENSOR_KIND_INPUT_OUTPUT) && tensorCount < MSPROF_GE_TENSOR_DATA_NUM){
          fillTensorData(tensorCount, MSPROF_GE_TENSOR_TYPE_OUTPUT);
          tensorCount++;
        }
      }
      profTensorData->tensorNum = tensorCount;
      MsprofReportAdditionalInfo(false, static_cast<void *>(&tensorInfo), sizeof(MsprofAdditionalInfo));
    }

    return ret;
   };
   at_npu::native::OpCommand::RunOpApiV2(name, launch_call, false);
  return;
}

// Included after the Ascend Triton launch stub for the output-only row kernel.
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/empty_like.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <array>
#include <memory>

namespace {
using Key = std::tuple<int, bool, bool, bool, double>;
using Compile = uintptr_t (*)(int, bool, bool, bool, double);
std::map<Key, const void *> functions;
std::mutex function_mutex;
Compile compiler = nullptr;
int device_index = -1;
struct Registration {
    c10::SafeKernelFunction native;
    torch::Library library;
    Registration(const c10::OperatorHandle &op, c10::DispatchKey key)
        : native(op.getComputedKernelForDispatchKey(key)), library(torch::Library::IMPL, "aten", key, __FILE__, __LINE__) {}
};
std::unique_ptr<Registration> registrations[2];
std::string error;
bool supported(const at::Tensor &x, bool sliced = false) {
    if (x.layout() != at::kStrided || x.scalar_type() != at::kFloat || x.get_device() != device_index ||
        x.is_nested() || x.has_names() || x.is_neg() || (!sliced && !x.is_contiguous()) ||
        uintptr_t(x.data_ptr()) % 16 || x._fw_grad(0).defined()) return false;
    auto format = at_npu::native::get_npu_format(x);
    return format == 0 || format == 2;
}
const void *resolve(int width, bool affine, bool shift, bool sliced, double eps) {
    Key key{width, affine, shift, sliced, eps};
    {
        std::lock_guard<std::mutex> lock(function_mutex);
        auto found = functions.find(key);
        if (found != functions.end()) return found->second;
    }
    auto function = compiler(width, affine, shift, sliced, eps);
    TORCH_CHECK(function, "Could not compile generic row normalization");
    std::lock_guard<std::mutex> lock(function_mutex);
    return functions.emplace(key, reinterpret_cast<const void *>(function)).first->second;
}
template <int key>
void layer_norm(const c10::OperatorHandle &op, c10::DispatchKeySet keys, c10::Stack *stack) {
    const auto start = stack->size() - 6;
    const auto &x = (*stack)[start].toTensor();
    if (!at::GradMode::is_enabled() && x.dim() > 0 && x.numel() > 0 && x.size(-1) > 0 && x.size(-1) <= 4096) {
        const auto width = x.size(-1);
        const auto shape = (*stack)[start + 1].toIntList();
        const auto &wt = (*stack)[start + 2], &bt = (*stack)[start + 3];
        bool affine = wt.isTensor(), shift = bt.isTensor();
        double eps = (*stack)[start + 4].toDouble();
        bool dense = x.is_contiguous();
        bool sliced = !dense && x.dim() == 3 && x.stride(2) == 1 && x.stride(1) == width && x.stride(0) >= x.size(1) * width;
        if (shape.size() == 1 && shape.get(0) == width && (dense || sliced) && std::isfinite(eps) && supported(x, sliced)) {
            const auto &w = affine ? wt.toTensor() : x, &b = shift ? bt.toTensor() : x;
            if ((!affine || (w.dim() == 1 && w.size(0) == width && supported(w))) &&
                (!shift || (b.dim() == 1 && b.size(0) == width && supported(b)))) {
                c10::OptionalDeviceGuard guard(x.device());
                auto function = resolve(width, affine, shift, sliced, eps);
                auto y = at_npu::native::OpPreparation::apply_tensor_without_format(x, x.sizes());
                auto stream = c10_npu::getCurrentNPUStream(device_index);
                c10_npu::NPUCachingAllocator::recordStream(x.storage().data_ptr(), stream);
                if (affine) c10_npu::NPUCachingAllocator::recordStream(w.storage().data_ptr(), stream);
                if (shift) c10_npu::NPUCachingAllocator::recordStream(b.storage().data_ptr(), stream);
                std::vector<std::vector<int64_t>> shapes;
                std::vector<int> kinds;
                if (__MsprofFlagL1) { shapes={x.sizes().vec(),w.sizes().vec(),b.sizes().vec(),y.sizes().vec()}; kinds={0,0,0,1}; }
                _launch("_protenix_denoiser_norm", function, stream.stream(false), 48, 1, 1, shapes, kinds,
                        x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), static_cast<int32_t>(x.numel()/width),
                        static_cast<int32_t>(sliced ? x.size(1) : 0), static_cast<int32_t>(sliced ? x.stride(0) : 0));
                stack->resize(start); stack->emplace_back(std::move(y)); return;
            }
        }
    }
    registrations[key]->native.callBoxed(op, keys, stack);
}
}
extern "C" void disable_general_norm() { registrations[1].reset(); registrations[0].reset(); }
extern "C" const char *enable_general_norm(int device, Compile callback) {
    try {
        TORCH_CHECK(!registrations[0] && callback); compiler=callback; device_index=device;
        auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::layer_norm", "");
        registrations[0]=std::make_unique<Registration>(op,c10::DispatchKey::PrivateUse1);
        registrations[1]=std::make_unique<Registration>(op,c10::DispatchKey::AutogradPrivateUse1);
        registrations[0]->library.impl("layer_norm",torch::CppFunction::makeFromBoxedFunction<&layer_norm<0>>());
        registrations[1]->library.impl("layer_norm",torch::CppFunction::makeFromBoxedFunction<&layer_norm<1>>());
        return nullptr;
    } catch (const std::exception &ex) { disable_general_norm(); error=ex.what(); return error.c_str(); }
}
