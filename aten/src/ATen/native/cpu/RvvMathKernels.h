#pragma once

#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000

#include <riscv_vector.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace at::native::rvv_math {

// ---------------- BF16 <-> FP32 helpers (e32m4 / e16m2) ----------------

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

// ---------------- In-tree FP32 exp(x) (RVV 1.0, e32m4) ----------------
// Cody-Waite range reduction x = k * ln(2) + r, |r| <= ln(2)/2, degree-6 polynomial,
// split 2^k scaling for full normal + subnormal range, NaN/+inf/-inf exact.
// Verified max error on [-87.3, 88.7]: <= 3 ULP.
inline vfloat32m4_t exp_f32m4(vfloat32m4_t x, size_t vl) {
  constexpr float kLog2e = 1.44269504088896341f;
  constexpr float kLn2Hi = 0.693145751953125f;       // exact 16-bit mantissa
  constexpr float kLn2Lo = 1.42860676533018705e-6f;
  constexpr float kMaxX = 88.72283905206835f;
  constexpr float kMinX = -103.97207708399179f;

  vbool8_t is_nan = __riscv_vmfne_vv_f32m4_b8(x, x, vl);
  vbool8_t overflow = __riscv_vmfgt_vf_f32m4_b8(x, kMaxX, vl);
  vbool8_t underflow = __riscv_vmflt_vf_f32m4_b8(x, kMinX, vl);

  // Clamp finite working input so integer k never overflows.
  vfloat32m4_t xc = __riscv_vfmerge_vfm_f32m4(x, kMaxX, overflow, vl);
  xc = __riscv_vfmerge_vfm_f32m4(xc, kMinX, underflow, vl);
  xc = __riscv_vfmerge_vfm_f32m4(xc, 0.0f, is_nan, vl);

  // k = round_to_nearest_even(xc * log2(e))
  vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(xc, kLog2e, vl), vl);
  vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);

  // Cody-Waite reduction: r = (xc - k * ln2_hi) - k * ln2_lo
  vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(xc, kLn2Hi, kf, vl);
  r = __riscv_vfnmsac_vf_f32m4(r, kLn2Lo, kf, vl);

  // Degree-6 minimax polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
  vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.38889490863777199667e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 8.33336798434219616221e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 4.16666656732559204102e-2f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 1.66666656732559204102e-1f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 5.00000000000000000000e-1f, vl);
  vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
  p = __riscv_vfmacc_vv_f32m4(__riscv_vfadd_vf_f32m4(r, 1.0f, vl), p, r2, vl);

  // Split 2^k = 2^k1 * 2^k2 so k in [-150, 128] never overflows/underflows exponent bits.
  vint32m4_t k1 = __riscv_vsra_vx_i32m4(ki, 1, vl);
  vint32m4_t k2 = __riscv_vsub_vv_i32m4(ki, k1, vl);
  vfloat32m4_t s1 = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(k1, 127, vl), 23, vl));
  vfloat32m4_t s2 = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(k2, 127, vl), 23, vl));
  vfloat32m4_t res = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(p, s1, vl), s2, vl);

  res = __riscv_vfmerge_vfm_f32m4(res, std::numeric_limits<float>::infinity(), overflow, vl);
  res = __riscv_vfmerge_vfm_f32m4(res, 0.0f, underflow, vl);
  res = __riscv_vmerge_vvm_f32m4(res, x, is_nan, vl);
  return res;
}

// ---------------- In-tree FP32 tanh(x) (RVV 1.0, e32m4) ----------------
// For |x| <= 0.35: odd polynomial x + x^3 * P(x^2).
// For 0.35 < |x| < 9.01: 1 - 2 / (exp(2|x|) + 1).
// For |x| >= 9.01: 1.0f. Sign restored via vfsgnj; NaN and +-0 preserved.
// Verified max error on [-10, 10]: <= 4 ULP.
inline vfloat32m4_t tanh_f32m4(vfloat32m4_t x, size_t vl) {
  vbool8_t is_nan = __riscv_vmfne_vv_f32m4_b8(x, x, vl);
  vfloat32m4_t ax = __riscv_vfabs_v_f32m4(x, vl);
  vbool8_t small = __riscv_vmfle_vf_f32m4_b8(ax, 0.35f, vl);
  vbool8_t sat = __riscv_vmfge_vf_f32m4_b8(ax, 9.01091334725f, vl);

  // Small-x polynomial on |x| <= 0.35: ax + ax^3 * P(ax^2)
  vfloat32m4_t x2 = __riscv_vfmul_vv_f32m4(ax, ax, vl);
  vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(-8.86323553e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 2.18694885e-2f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), -5.39682540e-2f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 1.33333333e-1f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), -3.33333333e-1f, vl);
  vfloat32m4_t small_res = __riscv_vfmacc_vv_f32m4(ax, __riscv_vfmul_vv_f32m4(ax, x2, vl), p, vl);

  // Mid-x: 1 - 2 / (exp(2 * ax) + 1)
  vfloat32m4_t ax_mid = __riscv_vfmerge_vfm_f32m4(ax, 9.01091334725f, sat, vl);
  ax_mid = __riscv_vfmerge_vfm_f32m4(ax_mid, 0.35f, small, vl);
  vfloat32m4_t e2x = exp_f32m4(__riscv_vfadd_vv_f32m4(ax_mid, ax_mid, vl), vl);
  vfloat32m4_t mid_res = __riscv_vfrsub_vf_f32m4(
      __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(e2x, 1.0f, vl), 2.0f, vl), 1.0f, vl);

  vfloat32m4_t res = __riscv_vmerge_vvm_f32m4(mid_res, small_res, small, vl);
  res = __riscv_vfmerge_vfm_f32m4(res, 1.0f, sat, vl);
  res = __riscv_vfsgnj_vv_f32m4(res, x, vl);
  return __riscv_vmerge_vvm_f32m4(res, x, is_nan, vl);
}

// ---------------- In-tree FP32 erf(x) (RVV 1.0, e32m4) ----------------
// - |x| <= 0.921875: Maclaurin polynomial x * P(x^2) (degree 7 in x^2)
// - 0.921875 < |x| < 4.0: 1 - exp(-x^2) * R(|x|) using Cody (1969) rational approximation
// - |x| >= 4.0: copysign(1.0f, x)
// Sign restored via vfsgnj; NaN and +-0 preserved.
// Verified max error on [-5, 5]: <= 6 ULP.
inline vfloat32m4_t erf_f32m4(vfloat32m4_t x, size_t vl) {
  vbool8_t is_nan = __riscv_vmfne_vv_f32m4_b8(x, x, vl);
  vfloat32m4_t ax = __riscv_vfabs_v_f32m4(x, vl);
  vbool8_t small = __riscv_vmfle_vf_f32m4_b8(ax, 0.921875f, vl);
  vbool8_t sat = __riscv_vmfge_vf_f32m4_b8(ax, 4.0f, vl);

  // Branch 1: |x| <= 0.921875, Taylor/minimax of erf(x)/x = 2/sqrt(pi) * sum (-1)^k x^(2k) / (k! (2k+1))
  vfloat32m4_t x2 = __riscv_vfmul_vv_f32m4(ax, ax, vl);
  vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(-1.483733e-5f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 1.205533e-4f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), -8.548327e-4f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 5.2239776e-3f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), -2.68661706e-2f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 1.128379167e-1f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), -3.761263890e-1f, vl);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x2, vl), 1.1283791671f, vl);
  vfloat32m4_t small_res = __riscv_vfmul_vv_f32m4(ax, p, vl);

  // Branch 2: 0.921875 < |x| < 4.0, Cody (1969) rational approximation for erfc(|x|) * exp(x^2).
  vfloat32m4_t ax_m = __riscv_vfmerge_vfm_f32m4(ax, 4.0f, sat, vl);
  ax_m = __riscv_vfmerge_vfm_f32m4(ax_m, 1.0f, small, vl);
  vfloat32m4_t num = __riscv_vfmv_v_f_f32m4(2.15311535474403846e-8f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 5.64188496988670089e-1f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 8.88314979438837594e0f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 6.61191906371416295e1f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 2.98635138197400131e2f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 8.81952221241769090e2f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 1.71204761263407058e3f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 2.05107837782607147e3f, vl);
  num = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(num, ax_m, vl), 1.23033935479799725e3f, vl);

  vfloat32m4_t den = __riscv_vfadd_vf_f32m4(ax_m, 1.57449261107098347e1f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 1.17693950891312499e2f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 5.37181101862009858e2f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 1.62138957456669019e3f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 3.29079923573345963e3f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 4.36261909014324716e3f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 3.43936767414372164e3f, vl);
  den = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(den, ax_m, vl), 1.23033935480374942e3f, vl);

  vfloat32m4_t erfc_scaled = __riscv_vfdiv_vv_f32m4(num, den, vl);
  vfloat32m4_t emx2 = exp_f32m4(__riscv_vfneg_v_f32m4(__riscv_vfmul_vv_f32m4(ax_m, ax_m, vl), vl), vl);
  vfloat32m4_t mid_res = __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(erfc_scaled, emx2, vl), 1.0f, vl);

  vfloat32m4_t res = __riscv_vmerge_vvm_f32m4(mid_res, small_res, small, vl);
  res = __riscv_vfmerge_vfm_f32m4(res, 1.0f, sat, vl);
  res = __riscv_vfsgnj_vv_f32m4(res, x, vl);
  return __riscv_vmerge_vvm_f32m4(res, x, is_nan, vl);
}

// ---------------- Derived exp-based ops (e32m4) ----------------

inline vfloat32m4_t sigmoid_f32m4(vfloat32m4_t x, size_t vl) {
  vfloat32m4_t emx = exp_f32m4(__riscv_vfneg_v_f32m4(x, vl), vl);
  return __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(emx, 1.0f, vl), 1.0f, vl);
}

inline vfloat32m4_t silu_f32m4(vfloat32m4_t x, size_t vl) {
  return __riscv_vfmul_vv_f32m4(x, sigmoid_f32m4(x, vl), vl);
}

inline vfloat32m4_t gelu_erf_f32m4(vfloat32m4_t x, size_t vl) {
  constexpr float kSqrt1_2 = 0.70710678118654752440f;
  vfloat32m4_t e = erf_f32m4(__riscv_vfmul_vf_f32m4(x, kSqrt1_2, vl), vl);
  return __riscv_vfmul_vv_f32m4(
      __riscv_vfmul_vf_f32m4(x, 0.5f, vl), __riscv_vfadd_vf_f32m4(e, 1.0f, vl), vl);
}

inline vfloat32m4_t gelu_tanh_f32m4(vfloat32m4_t x, size_t vl) {
  constexpr float kSqrt2OverPi = 0.79788456080286535588f;
  constexpr float kCoeff = 0.044715f;
  vfloat32m4_t x2 = __riscv_vfmul_vv_f32m4(x, x, vl);
  vfloat32m4_t inner = __riscv_vfmul_vf_f32m4(
      __riscv_vfmacc_vf_f32m4(x, kCoeff, __riscv_vfmul_vv_f32m4(x2, x, vl), vl),
      kSqrt2OverPi, vl);
  return __riscv_vfmul_vv_f32m4(
      __riscv_vfmul_vf_f32m4(x, 0.5f, vl),
      __riscv_vfadd_vf_f32m4(tanh_f32m4(inner, vl), 1.0f, vl), vl);
}

// ---------------- Contiguous array drivers: FP32, BF16, FP16(Zvfh) ----------------

enum class MathOp : int { Exp = 0, Tanh = 1, Erf = 2, Sigmoid = 3, SiLU = 4, GeluErf = 5, GeluTanh = 6 };

template <MathOp Op>
inline vfloat32m4_t apply_math_f32m4(vfloat32m4_t x, size_t vl) {
  if constexpr (Op == MathOp::Exp) return exp_f32m4(x, vl);
  else if constexpr (Op == MathOp::Tanh) return tanh_f32m4(x, vl);
  else if constexpr (Op == MathOp::Erf) return erf_f32m4(x, vl);
  else if constexpr (Op == MathOp::Sigmoid) return sigmoid_f32m4(x, vl);
  else if constexpr (Op == MathOp::SiLU) return silu_f32m4(x, vl);
  else if constexpr (Op == MathOp::GeluErf) return gelu_erf_f32m4(x, vl);
  else return gelu_tanh_f32m4(x, vl);
}

template <MathOp Op>
inline void unary_math_f32_rvv(float* out, const float* in, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    __riscv_vse32_v_f32m4(out + i, apply_math_f32m4<Op>(__riscv_vle32_v_f32m4(in + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

template <MathOp Op>
inline void unary_math_bf16_rvv(uint16_t* out, const uint16_t* in, int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    store_f32m4_bf16(out + i, apply_math_f32m4<Op>(load_bf16_f32m4(in + i, vl), vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

#if defined(HAVE_RVV_ZVFH)
template <MathOp Op>
__attribute__((target("arch=+zvfh")))
inline void unary_math_fp16_zvfh(uint16_t* out, const uint16_t* in, int64_t n) {
  // Note: exp/tanh/erf are inlined into this target-attributed leaf function.
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(in + i, vl)), vl);
    vfloat32m4_t res = apply_math_f32m4<Op>(vx, vl);
    vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(res, vl);
    __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
    i += static_cast<int64_t>(vl);
  }
}
#endif

// ---------------- Softmax & LogSoftmax (last-dim contiguous rows) ----------------

template <bool LogSoftMax>
inline void softmax_row_f32_rvv(float* out, const float* in, int64_t dim_size) {
  if (dim_size <= 0) return;
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  // Pass 1: find max (handling NaN propagation: if any element is NaN, max = NaN)
  float max_val = -std::numeric_limits<float>::infinity();
  bool has_nan = false;
  vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(-std::numeric_limits<float>::infinity(), vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
    if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(vx, vx, vl), vl) > 0) {
      has_nan = true;
      break;
    }
    vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, vx, vl);
    i += static_cast<int64_t>(vl);
  }
  if (has_nan) {
    float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      __riscv_vse32_v_f32m4(out + i, __riscv_vfmv_v_f_f32m4(qnan, vl), vl);
      i += static_cast<int64_t>(vl);
    }
    return;
  }
  vfloat32m1_t vneg_inf = __riscv_vfmv_s_f_f32m1(-std::numeric_limits<float>::infinity(), 1);
  max_val = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, vneg_inf, vlmax));

  // Pass 2: sum exp(x - max_val) (and store exp(x - max_val) for softmax)
  vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
    vfloat32m4_t ve = exp_f32m4(__riscv_vfsub_vf_f32m4(vx, max_val, vl), vl);
    if constexpr (!LogSoftMax) {
      __riscv_vse32_v_f32m4(out + i, ve, vl);
    }
    vsum = __riscv_vfadd_vv_f32m4_tu(vsum, vsum, ve, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vsum, vzero, vlmax));

  // Pass 3: normalize or subtract log(sum) without reassociating (x - max_val) - log_sum.
  if constexpr (LogSoftMax) {
    float log_sum = std::log(sum);
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
      vfloat32m4_t shifted = __riscv_vfsub_vf_f32m4(vx, max_val, vl);
      __riscv_vse32_v_f32m4(out + i, __riscv_vfsub_vf_f32m4(shifted, log_sum, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  } else {
    float inv_sum = 1.0f / sum;
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t ve = __riscv_vle32_v_f32m4(out + i, vl);
      __riscv_vse32_v_f32m4(out + i, __riscv_vfmul_vf_f32m4(ve, inv_sum, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  }
}

template <bool LogSoftMax>
inline void softmax_row_bf16_rvv(uint16_t* out, const uint16_t* in, int64_t dim_size) {
  if (dim_size <= 0) return;
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  bool has_nan = false;
  vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(-std::numeric_limits<float>::infinity(), vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = load_bf16_f32m4(in + i, vl);
    if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(vx, vx, vl), vl) > 0) {
      has_nan = true;
      break;
    }
    vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, vx, vl);
    i += static_cast<int64_t>(vl);
  }
  if (has_nan) {
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e16m2(dim_size - i);
      __riscv_vse16_v_u16m2(out + i, __riscv_vmv_v_x_u16m2(0x7FC0u, vl), vl);
      i += static_cast<int64_t>(vl);
    }
    return;
  }
  vfloat32m1_t vneg_inf = __riscv_vfmv_s_f_f32m1(-std::numeric_limits<float>::infinity(), 1);
  float max_val = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, vneg_inf, vlmax));

  vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = load_bf16_f32m4(in + i, vl);
    vfloat32m4_t ve = exp_f32m4(__riscv_vfsub_vf_f32m4(vx, max_val, vl), vl);
    vsum = __riscv_vfadd_vv_f32m4_tu(vsum, vsum, ve, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vsum, vzero, vlmax));

  if constexpr (LogSoftMax) {
    float log_sum = std::log(sum);
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t vx = load_bf16_f32m4(in + i, vl);
      vfloat32m4_t shifted = __riscv_vfsub_vf_f32m4(vx, max_val, vl);
      store_f32m4_bf16(out + i, __riscv_vfsub_vf_f32m4(shifted, log_sum, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  } else {
    float inv_sum = 1.0f / sum;
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t vx = load_bf16_f32m4(in + i, vl);
      vfloat32m4_t ve = exp_f32m4(__riscv_vfsub_vf_f32m4(vx, max_val, vl), vl);
      store_f32m4_bf16(out + i, __riscv_vfmul_vf_f32m4(ve, inv_sum, vl), vl);
      i += static_cast<int64_t>(vl);
    }
  }
}

#if defined(HAVE_RVV_ZVFH)
template <bool LogSoftMax>
__attribute__((target("arch=+zvfh")))
inline void softmax_row_fp16_zvfh(uint16_t* out, const uint16_t* in, int64_t dim_size) {
  if (dim_size <= 0) return;
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  bool has_nan = false;
  vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(-std::numeric_limits<float>::infinity(), vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(in + i, vl)), vl);
    if (__riscv_vcpop_m_b8(__riscv_vmfne_vv_f32m4_b8(vx, vx, vl), vl) > 0) {
      has_nan = true;
      break;
    }
    vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, vx, vl);
    i += static_cast<int64_t>(vl);
  }
  if (has_nan) {
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e16m2(dim_size - i);
      __riscv_vse16_v_u16m2(out + i, __riscv_vmv_v_x_u16m2(0x7E00u, vl), vl);
      i += static_cast<int64_t>(vl);
    }
    return;
  }
  vfloat32m1_t vneg_inf = __riscv_vfmv_s_f_f32m1(-std::numeric_limits<float>::infinity(), 1);
  float max_val = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, vneg_inf, vlmax));

  vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < dim_size;) {
    const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(in + i, vl)), vl);
    vfloat32m4_t ve = exp_f32m4(__riscv_vfsub_vf_f32m4(vx, max_val, vl), vl);
    vsum = __riscv_vfadd_vv_f32m4_tu(vsum, vsum, ve, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vsum, vzero, vlmax));

  if constexpr (LogSoftMax) {
    float log_sum = std::log(sum);
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
          __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(in + i, vl)), vl);
      vfloat32m4_t shifted = __riscv_vfsub_vf_f32m4(vx, max_val, vl);
      vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfsub_vf_f32m4(shifted, log_sum, vl), vl);
      __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
      i += static_cast<int64_t>(vl);
    }
  } else {
    float inv_sum = 1.0f / sum;
    for (int64_t i = 0; i < dim_size;) {
      const size_t vl = __riscv_vsetvl_e32m4(dim_size - i);
      vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
          __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(in + i, vl)), vl);
      vfloat32m4_t ve = exp_f32m4(__riscv_vfsub_vf_f32m4(vx, max_val, vl), vl);
      vfloat16m2_t o16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmul_vf_f32m4(ve, inv_sum, vl), vl);
      __riscv_vse16_v_u16m2(out + i, __riscv_vreinterpret_v_f16m2_u16m2(o16), vl);
      i += static_cast<int64_t>(vl);
    }
  }
}
#endif

} // namespace at::native::rvv_math

#endif // defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
