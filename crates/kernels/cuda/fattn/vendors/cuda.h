// Shim (not from llama.cpp) for vendors/cuda.h. The real one includes
// cuBLAS, which these kernels do not use; common.cuh names a few cuBLAS
// symbols in host-side code that is never called, so declare just those.
#pragma once

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

typedef uint32_t ggml_cuda_thread_mask_t;

#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#define FP8_AVAILABLE
#endif // CUDART_VERSION >= 11080

typedef struct cublasContext * cublasHandle_t;
typedef struct cublasLtContext * cublasLtHandle_t;
typedef int cublasStatus_t;
typedef int cublasMath_t;
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_TF32_TENSOR_OP_MATH 3
const char * cublasGetStatusString(cublasStatus_t);
cublasStatus_t cublasCreate(cublasHandle_t *);
cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t);
cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t);
cublasStatus_t cublasDestroy(cublasHandle_t);
cublasStatus_t cublasLtCreate(cublasLtHandle_t *);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t);
