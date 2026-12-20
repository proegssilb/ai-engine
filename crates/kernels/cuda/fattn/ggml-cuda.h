// Shim (not from llama.cpp): the one constant common.cuh takes from the real ggml-cuda.h.
#pragma once
#include "ggml.h"
#define GGML_CUDA_MAX_DEVICES 16
enum ggml_backend_dev_type { GGML_BACKEND_DEVICE_TYPE_CPU, GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU, GGML_BACKEND_DEVICE_TYPE_ACCEL };
