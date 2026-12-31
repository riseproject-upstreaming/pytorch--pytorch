#pragma once

#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000

#include <riscv_vector.h>

#include <cstdint>

namespace at::native::rvv_ew {

// ---------------- BF16 <-> FP32 conversion helpers (e32m4 / e16m2) ----------------

inline vfloat32m4_t load_bf16_f32m4(const uint16_t* p, size_t vl) {
  vuint16m2_t u16 = __riscv_vle16_v_u16m2(p, vl);
  vuint32m4_t u32 = __riscv_vsll_vx_u32m4(__riscv_vwcvtu_x_x_v_u32m4(u16, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m4_f32m4(u32);
}

inline void store_f32m4_bf16(uint16_t* dst, vfloat32m4_t v, size_t vl) {
  vuint32m4_t bits = __riscv_vreinterpret_v_f32m4_u32m4(v);
  vbool8_t is_nan = __riscv_vmfne_vv_f32m4_b8(v, v, vl);
  vuint32m4_t lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits, 16, vl), 1u, vl);
  vuint32m4_t rounded = __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(bits, 0x7FFFu, vl), lsb, vl);
  vuint16m2_t out = __riscv_vnsrl_wx_u16m2(rounded, 16, vl);
  out = __riscv_vmerge_vvm_u16m2(out, __riscv_vmv_v_x_u16m2(0x7FC0u, vl), is_nan, vl);
  __riscv_vse16_v_u16m2(dst, out, vl);
}

// ---------------- 3a. Binary arithmetic (add/sub, mul, div; tensor-tensor & tensor-scalar) ----------------

enum class BinOp : int { AddAlpha = 0, Mul = 1, Div = 2 };

template <BinOp Op>
inline vfloat32m4_t apply_binop_vv(vfloat32m4_t a, vfloat32m4_t b, float alpha, size_t vl) {
  if constexpr (Op == BinOp::AddAlpha) {
    if (alpha == 1.0f) return __riscv_vfadd_vv_f32m4(a, b, vl);
    if (alpha == -1.0f) return __riscv_vfsub_vv_f32m4(a, b, vl);
    return __riscv_vfmacc_vf_f32m4(a, alpha, b, vl);
  } else if constexpr (Op == BinOp::Mul) {
    return __riscv_vfmul_vv_f32m4(a, b, vl);
  } else {
    return __riscv_vfdiv_vv_f32m4(a, b, vl);
  }
}

template <BinOp Op>
inline vfloat32m4_t apply_binop_vf(vfloat32m4_t a, float b, float alpha, size_t vl) {
  if constexpr (Op == BinOp::AddAlpha) {
    return __riscv_vfadd_vf_f32m4(a, alpha * b, vl);
  } else if constexpr (Op == BinOp::Mul) {
    return __riscv_vfmul_vf_f32m4(a, b, vl);
  } else {
    return __riscv_vfdiv_vf_f32m4(a, b, vl);
  }
}

template <BinOp Op>
inline vfloat32m4_t apply_binop_fv(float a, vfloat32m4_t b, float alpha, size_t vl) {
  if constexpr (Op == BinOp::AddAlpha) {
    vfloat32m4_t va = __riscv_vfmv_v_f_f32m4(a, vl);
    if (alpha == 1.0f) return __riscv_vfadd_vv_f32m4(va, b, vl);
    if (alpha == -1.0f) return __riscv_vfsub_vv_f32m4(va, b, vl);
    return __riscv_vfmacc_vf_f32m4(va, alpha, b, vl);
  } else if constexpr (Op == BinOp::Mul) {
    return __riscv_vfmul_vf_f32m4(b, a, vl);
  } else {
    return __riscv_vfrdiv_vf_f32m4(b, a, vl);
  }
}

template <BinOp Op>
inline void binary_vv_f32_rvv(float* out, const float* a, const float* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
    vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
    __riscv_vse32_v_f32m4(out + i, apply_binop_vv<Op>(va, vb, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
inline void binary_vf_f32_rvv(float* out, const float* a, float b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
    __riscv_vse32_v_f32m4(out + i, apply_binop_vf<Op>(va, b, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
inline void binary_fv_f32_rvv(float* out, float a, const float* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
    __riscv_vse32_v_f32m4(out + i, apply_binop_fv<Op>(a, vb, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
inline void binary_vv_bf16_rvv(uint16_t* out, const uint16_t* a, const uint16_t* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = load_bf16_f32m4(a + i, vl);
    vfloat32m4_t vb = load_bf16_f32m4(b + i, vl);
    store_f32m4_bf16(out + i, apply_binop_vv<Op>(va, vb, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
inline void binary_vf_bf16_rvv(uint16_t* out, const uint16_t* a, float b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = load_bf16_f32m4(a + i, vl);
    store_f32m4_bf16(out + i, apply_binop_vf<Op>(va, b, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
inline void binary_fv_bf16_rvv(uint16_t* out, float a, const uint16_t* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vb = load_bf16_f32m4(b + i, vl);
    store_f32m4_bf16(out + i, apply_binop_fv<Op>(a, vb, alpha, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

#if defined(HAVE_RVV_ZVFH)
template <BinOp Op>
__attribute__((target("arch=+zvfh")))
inline void binary_vv_fp16_zvfh(uint16_t* out, const uint16_t* a, const uint16_t* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a + i, vl)), vl);
    vfloat32m4_t vb = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(b + i, vl)), vl);
    vfloat32m4_t res;
    if constexpr (Op == BinOp::AddAlpha) {
      if (alpha == 1.0f) res = __riscv_vfadd_vv_f32m4(va, vb, vl);
      else if (alpha == -1.0f) res = __riscv_vfsub_vv_f32m4(va, vb, vl);
      else res = __riscv_vfmacc_vf_f32m4(va, alpha, vb, vl);
    } else if constexpr (Op == BinOp::Mul) {
      res = __riscv_vfmul_vv_f32m4(va, vb, vl);
    } else {
      res = __riscv_vfdiv_vv_f32m4(va, vb, vl);
    }
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
__attribute__((target("arch=+zvfh")))
inline void binary_vf_fp16_zvfh(uint16_t* out, const uint16_t* a, float b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t va = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a + i, vl)), vl);
    vfloat32m4_t res;
    if constexpr (Op == BinOp::AddAlpha) {
      res = __riscv_vfadd_vf_f32m4(va, alpha * b, vl);
    } else if constexpr (Op == BinOp::Mul) {
      res = __riscv_vfmul_vf_f32m4(va, b, vl);
    } else {
      res = __riscv_vfdiv_vf_f32m4(va, b, vl);
    }
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <BinOp Op>
__attribute__((target("arch=+zvfh")))
inline void binary_fv_fp16_zvfh(uint16_t* out, float a, const uint16_t* b, float alpha, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vb = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(b + i, vl)), vl);
    vfloat32m4_t res;
    if constexpr (Op == BinOp::AddAlpha) {
      vfloat32m4_t va = __riscv_vfmv_v_f_f32m4(a, vl);
      if (alpha == 1.0f) res = __riscv_vfadd_vv_f32m4(va, vb, vl);
      else if (alpha == -1.0f) res = __riscv_vfsub_vv_f32m4(va, vb, vl);
      else res = __riscv_vfmacc_vf_f32m4(va, alpha, vb, vl);
    } else if constexpr (Op == BinOp::Mul) {
      res = __riscv_vfmul_vf_f32m4(vb, a, vl);
    } else {
      res = __riscv_vfrdiv_vf_f32m4(vb, a, vl);
    }
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}
#endif

// ---------------- 3b. Type conversions (FP32 <-> FP16, BF16, INT8) ----------------

inline void cvt_f32_to_bf16_rvv(uint16_t* dst, const float* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(dst + i, __riscv_vle32_v_f32m4(src + i, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void cvt_bf16_to_f32_rvv(float* dst, const uint16_t* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(dst + i, load_bf16_f32m4(src + i, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void cvt_i8_to_f32_rvv(float* dst, const int8_t* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vint8m1_t v8 = __riscv_vle8_v_i8m1(src + i, vl);
    vint32m4_t v32 = __riscv_vsext_vf4_i32m4(v8, vl);
    __riscv_vse32_v_f32m4(dst + i, __riscv_vfcvt_f_x_v_f32m4(v32, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void cvt_f32_to_i8_rvv(int8_t* dst, const float* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vf = __riscv_vle32_v_f32m4(src + i, vl);
    vint32m4_t v32 = __riscv_vfcvt_rtz_x_f_v_i32m4(vf, vl);
    vint16m2_t v16 = __riscv_vncvt_x_x_w_i16m2(v32, vl);
    vint8m1_t v8 = __riscv_vncvt_x_x_w_i8m1(v16, vl);
    __riscv_vse8_v_i8m1(dst + i, v8, vl);
    i += static_cast<int64_t>(vl);
  }
}

#if defined(HAVE_RVV_ZVFH)
__attribute__((target("arch=+zvfh")))
inline void cvt_f32_to_fp16_zvfh(uint16_t* dst, const float* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat16m2_t v16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(src + i, vl), vl);
    __riscv_vse16_v_u16m2(dst + i, __riscv_vreinterpret_v_f16m2_u16m2(v16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void cvt_fp16_to_f32_zvfh(float* dst, const uint16_t* src, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat16m2_t v16 = __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(src + i, vl));
    __riscv_vse32_v_f32m4(dst + i, __riscv_vfwcvt_f_f_v_f32m4(v16, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}
#endif

// ---------------- 3c. ReLU-family activations (NaN-preserving) ----------------

inline vfloat32m4_t threshold_f32m4(vfloat32m4_t x, vfloat32m4_t other, float thresh, float val, size_t vl) {
  vbool8_t m = __riscv_vmfle_vf_f32m4_b8(x, thresh, vl);
  return __riscv_vfmerge_vfm_f32m4(other, val, m, vl);
}

inline vfloat32m4_t leaky_relu_f32m4(vfloat32m4_t x, float negval, size_t vl) {
  vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(x, 0.0f, vl);
  return __riscv_vmerge_vvm_f32m4(__riscv_vfmul_vf_f32m4(x, negval, vl), x, pos, vl);
}

inline vfloat32m4_t clamp_f32m4(vfloat32m4_t x, float lo, float hi, size_t vl) {
  // Use comparison + merge so NaN is preserved (unlike vfmin/vfmax).
  vbool8_t lt = __riscv_vmflt_vf_f32m4_b8(x, lo, vl);
  x = __riscv_vfmerge_vfm_f32m4(x, lo, lt, vl);
  vbool8_t gt = __riscv_vmfgt_vf_f32m4_b8(x, hi, vl);
  return __riscv_vfmerge_vfm_f32m4(x, hi, gt, vl);
}

inline vfloat32m4_t clamp_min_f32m4(vfloat32m4_t x, float lo, size_t vl) {
  vbool8_t lt = __riscv_vmflt_vf_f32m4_b8(x, lo, vl);
  return __riscv_vfmerge_vfm_f32m4(x, lo, lt, vl);
}

inline vfloat32m4_t clamp_max_f32m4(vfloat32m4_t x, float hi, size_t vl) {
  vbool8_t gt = __riscv_vmfgt_vf_f32m4_b8(x, hi, vl);
  return __riscv_vfmerge_vfm_f32m4(x, hi, gt, vl);
}

inline vfloat32m4_t hardswish_f32m4(vfloat32m4_t x, size_t vl) {
  // Match generic Activation.cpp: x * clamp(x + 3, 0, 6) / 6 (gives NaN for -inf, +inf for +inf).
  vfloat32m4_t clamped = clamp_f32m4(__riscv_vfadd_vf_f32m4(x, 3.0f, vl), 0.0f, 6.0f, vl);
  return __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(x, clamped, vl), 1.0f / 6.0f, vl);
}

inline vfloat32m4_t hardsigmoid_f32m4(vfloat32m4_t x, size_t vl) {
  vfloat32m4_t y = clamp_f32m4(__riscv_vfadd_vf_f32m4(x, 3.0f, vl), 0.0f, 6.0f, vl);
  return __riscv_vfmul_vf_f32m4(y, 1.0f / 6.0f, vl);
}

inline void threshold_f32_rvv(float* out, const float* x, const float* other, float thresh, float val, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, threshold_f32m4(__riscv_vle32_v_f32m4(x + i, vl), __riscv_vle32_v_f32m4(other + i, vl), thresh, val, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void threshold_bf16_rvv(uint16_t* out, const uint16_t* x, const uint16_t* other, float thresh, float val, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, threshold_f32m4(load_bf16_f32m4(x + i, vl), load_bf16_f32m4(other + i, vl), thresh, val, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void leaky_relu_f32_rvv(float* out, const float* x, float negval, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, leaky_relu_f32m4(__riscv_vle32_v_f32m4(x + i, vl), negval, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void leaky_relu_bf16_rvv(uint16_t* out, const uint16_t* x, float negval, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, leaky_relu_f32m4(load_bf16_f32m4(x + i, vl), negval, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_f32_rvv(float* out, const float* x, float lo, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, clamp_f32m4(__riscv_vle32_v_f32m4(x + i, vl), lo, hi, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_bf16_rvv(uint16_t* out, const uint16_t* x, float lo, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, clamp_f32m4(load_bf16_f32m4(x + i, vl), lo, hi, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_min_f32_rvv(float* out, const float* x, float lo, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, clamp_min_f32m4(__riscv_vle32_v_f32m4(x + i, vl), lo, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_min_bf16_rvv(uint16_t* out, const uint16_t* x, float lo, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, clamp_min_f32m4(load_bf16_f32m4(x + i, vl), lo, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_max_f32_rvv(float* out, const float* x, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, clamp_max_f32m4(__riscv_vle32_v_f32m4(x + i, vl), hi, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void clamp_max_bf16_rvv(uint16_t* out, const uint16_t* x, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, clamp_max_f32m4(load_bf16_f32m4(x + i, vl), hi, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void hardswish_f32_rvv(float* out, const float* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, hardswish_f32m4(__riscv_vle32_v_f32m4(x + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void hardswish_bf16_rvv(uint16_t* out, const uint16_t* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, hardswish_f32m4(load_bf16_f32m4(x + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void hardsigmoid_f32_rvv(float* out, const float* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, hardsigmoid_f32m4(__riscv_vle32_v_f32m4(x + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void hardsigmoid_bf16_rvv(uint16_t* out, const uint16_t* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, hardsigmoid_f32m4(load_bf16_f32m4(x + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

#if defined(HAVE_RVV_ZVFH)
__attribute__((target("arch=+zvfh")))
inline void threshold_fp16_zvfh(uint16_t* out, const uint16_t* x, const uint16_t* other, float thresh, float val, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vfloat32m4_t vo = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(other + i, vl)), vl);
    vbool8_t m = __riscv_vmfle_vf_f32m4_b8(vx, thresh, vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmerge_vfm_f32m4(vo, val, m, vl), vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void leaky_relu_fp16_zvfh(uint16_t* out, const uint16_t* x, float negval, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(vx, 0.0f, vl);
    vfloat32m4_t res = __riscv_vmerge_vvm_f32m4(__riscv_vfmul_vf_f32m4(vx, negval, vl), vx, pos, vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void clamp_fp16_zvfh(uint16_t* out, const uint16_t* x, float lo, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vx = __riscv_vfmerge_vfm_f32m4(vx, lo, __riscv_vmflt_vf_f32m4_b8(vx, lo, vl), vl);
    vx = __riscv_vfmerge_vfm_f32m4(vx, hi, __riscv_vmfgt_vf_f32m4_b8(vx, hi, vl), vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(vx, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void clamp_min_fp16_zvfh(uint16_t* out, const uint16_t* x, float lo, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vx = __riscv_vfmerge_vfm_f32m4(vx, lo, __riscv_vmflt_vf_f32m4_b8(vx, lo, vl), vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(vx, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void clamp_max_fp16_zvfh(uint16_t* out, const uint16_t* x, float hi, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vx = __riscv_vfmerge_vfm_f32m4(vx, hi, __riscv_vmfgt_vf_f32m4_b8(vx, hi, vl), vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(vx, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void hardswish_fp16_zvfh(uint16_t* out, const uint16_t* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vfloat32m4_t y = __riscv_vfadd_vf_f32m4(vx, 3.0f, vl);
    y = __riscv_vfmerge_vfm_f32m4(y, 0.0f, __riscv_vmflt_vf_f32m4_b8(y, 0.0f, vl), vl);
    y = __riscv_vfmerge_vfm_f32m4(y, 6.0f, __riscv_vmfgt_vf_f32m4_b8(y, 6.0f, vl), vl);
    vfloat32m4_t res = __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(vx, y, vl), 1.0f / 6.0f, vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void hardsigmoid_fp16_zvfh(uint16_t* out, const uint16_t* x, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vfloat32m4_t y = __riscv_vfadd_vf_f32m4(vx, 3.0f, vl);
    y = __riscv_vfmerge_vfm_f32m4(y, 0.0f, __riscv_vmflt_vf_f32m4_b8(y, 0.0f, vl), vl);
    y = __riscv_vfmerge_vfm_f32m4(y, 6.0f, __riscv_vmfgt_vf_f32m4_b8(y, 6.0f, vl), vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmul_vf_f32m4(y, 1.0f / 6.0f, vl), vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}
#endif

} // namespace at::native::rvv_ew

#endif // defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
