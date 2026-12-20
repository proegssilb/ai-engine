// Shim (not from llama.cpp): the real ggml-impl.h pulls in the whole ggml
// backend API, which the flash-attention device code does not use.
#pragma once
#include "ggml.h"

// Declared only so the host-side launch code in fattn-common.cuh, which is
// never built here (the PTX is compiled device-only), also parses.
bool    ggml_flash_attn_ext_bias_is_indexed(const struct ggml_tensor * t);
int32_t ggml_get_op_params_i32(const struct ggml_tensor * t, uint32_t i);
