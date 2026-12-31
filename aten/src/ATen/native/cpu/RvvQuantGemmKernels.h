#pragma once

#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

namespace at::native::rvv_quant {

// ---------------- BF16 <-> FP32 helpers (RVV 1.0, no Zvfbfwma) ----------------

inline vfloat32m2_t load_bf16_as_f32m2(const uint16_t* ptr, size_t vl) {
  vuint16m1_t raw = __riscv_vle16_v_u16m1(ptr, vl);
  vuint32m2_t u32 = __riscv_vwcvtu_x_x_v_u32m2(raw, vl);
  return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(u32, 16, vl));
}

inline void store_f32m2_as_bf16(uint16_t* dst, vfloat32m2_t v, size_t vl) {
  // Round-to-nearest-even with NaN quietening (matching c10::BFloat16).
  vuint32m2_t bits = __riscv_vreinterpret_v_f32m2_u32m2(v);
  vbool16_t is_nan = __riscv_vmfne_vv_f32m2_b16(v, v, vl);
  vuint32m2_t lsb = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(bits, 16, vl), 1u, vl);
  vuint32m2_t rounded = __riscv_vadd_vv_u32m2(
      __riscv_vadd_vx_u32m2(bits, 0x7FFFu, vl), lsb, vl);
  vuint16m1_t bf16 = __riscv_vnsrl_wx_u16m1(rounded, 16, vl);
  vuint16m1_t qnan = __riscv_vmv_v_x_u16m1(0x7FC0u, vl);
  bf16 = __riscv_vmerge_vvm_u16m1(bf16, qnan, is_nan, vl);
  __riscv_vse16_v_u16m1(dst, bf16, vl);
}

inline uint16_t f32_to_bf16_scalar(float f) {
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return 0x7FC0u;
  }
  uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32_scalar(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

inline vfloat32m2_t load_i8_as_f32m2(const int8_t* ptr, size_t vl) {
  vint8mf2_t b8 = __riscv_vle8_v_i8mf2(ptr, vl);
  vint32m2_t b32 = __riscv_vsext_vf4_i32m2(b8, vl);
  return __riscv_vfcvt_f_x_v_f32m2(b32, vl);
}

// ---------------- INT8 weight-only matmul (int8pack_mm) ----------------
// A: [block_m, K] (stride lda), B: [block_n, K] (stride ldb),
// scales: [block_n], C: [block_m, block_n] (stride ldc).
// Processes up to 4 rows x 4 cols in 2-row micro-tiles using e32m2
// (up to 8 f32m2 accumulators, keeping B rows in registers across 2 A rows).

inline void int8pack_mm_tile_f32_rvv(
    int block_m,
    int block_n,
    const float* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ scales,
    float* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);

  int m = 0;
  for (; m + 1 < block_m; m += 2) {
    const float* a0 = A + m * lda;
    const float* a1 = A + (m + 1) * lda;
    if (block_n == 4) {
      vfloat32m2_t c00 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c01 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c02 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c03 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c10 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c11 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c12 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c13 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* b0 = B;
      const int8_t* b1 = B + ldb;
      const int8_t* b2 = B + 2 * ldb;
      const int8_t* b3 = B + 3 * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va0 = __riscv_vle32_v_f32m2(a0 + k, vl);
        vfloat32m2_t va1 = __riscv_vle32_v_f32m2(a1 + k, vl);
        vfloat32m2_t vb0 = load_i8_as_f32m2(b0 + k, vl);
        c00 = __riscv_vfmacc_vv_f32m2_tu(c00, va0, vb0, vl);
        c10 = __riscv_vfmacc_vv_f32m2_tu(c10, va1, vb0, vl);
        vfloat32m2_t vb1 = load_i8_as_f32m2(b1 + k, vl);
        c01 = __riscv_vfmacc_vv_f32m2_tu(c01, va0, vb1, vl);
        c11 = __riscv_vfmacc_vv_f32m2_tu(c11, va1, vb1, vl);
        vfloat32m2_t vb2 = load_i8_as_f32m2(b2 + k, vl);
        c02 = __riscv_vfmacc_vv_f32m2_tu(c02, va0, vb2, vl);
        c12 = __riscv_vfmacc_vv_f32m2_tu(c12, va1, vb2, vl);
        vfloat32m2_t vb3 = load_i8_as_f32m2(b3 + k, vl);
        c03 = __riscv_vfmacc_vv_f32m2_tu(c03, va0, vb3, vl);
        c13 = __riscv_vfmacc_vv_f32m2_tu(c13, va1, vb3, vl);
        k += static_cast<int64_t>(vl);
      }
      C[m * ldc + 0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c00, vzero, vlmax)) * scales[0];
      C[m * ldc + 1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c01, vzero, vlmax)) * scales[1];
      C[m * ldc + 2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c02, vzero, vlmax)) * scales[2];
      C[m * ldc + 3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c03, vzero, vlmax)) * scales[3];
      C[(m + 1) * ldc + 0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c10, vzero, vlmax)) * scales[0];
      C[(m + 1) * ldc + 1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c11, vzero, vlmax)) * scales[1];
      C[(m + 1) * ldc + 2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c12, vzero, vlmax)) * scales[2];
      C[(m + 1) * ldc + 3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c13, vzero, vlmax)) * scales[3];
    } else {
      for (int n = 0; n < block_n; ++n) {
        vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        const int8_t* bn = B + n * ldb;
        for (int64_t k = 0; k < K;) {
          const size_t vl = __riscv_vsetvl_e32m2(K - k);
          vfloat32m2_t vb = load_i8_as_f32m2(bn + k, vl);
          c0 = __riscv_vfmacc_vv_f32m2_tu(c0, __riscv_vle32_v_f32m2(a0 + k, vl), vb, vl);
          c1 = __riscv_vfmacc_vv_f32m2_tu(c1, __riscv_vle32_v_f32m2(a1 + k, vl), vb, vl);
          k += static_cast<int64_t>(vl);
        }
        C[m * ldc + n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c0, vzero, vlmax)) * scales[n];
        C[(m + 1) * ldc + n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c1, vzero, vlmax)) * scales[n];
      }
    }
  }
  for (; m < block_m; ++m) {
    const float* am = A + m * lda;
    for (int n = 0; n < block_n; ++n) {
      vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* bn = B + n * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va = __riscv_vle32_v_f32m2(am + k, vl);
        vfloat32m2_t vb = load_i8_as_f32m2(bn + k, vl);
        acc = __riscv_vfmacc_vv_f32m2_tu(acc, va, vb, vl);
        k += static_cast<int64_t>(vl);
      }
      C[m * ldc + n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, vzero, vlmax)) * scales[n];
    }
  }
}

inline void int8pack_mm_tile_bf16_rvv(
    int block_m,
    int block_n,
    const uint16_t* __restrict__ A,
    const int8_t* __restrict__ B,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  float sc[4];
  for (int n = 0; n < block_n; ++n) {
    sc[n] = bf16_to_f32_scalar(scales[n]);
  }

  int m = 0;
  for (; m + 1 < block_m; m += 2) {
    const uint16_t* a0 = A + m * lda;
    const uint16_t* a1 = A + (m + 1) * lda;
    if (block_n == 4) {
      vfloat32m2_t c00 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c01 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c02 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c03 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c10 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c11 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c12 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c13 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* b0 = B;
      const int8_t* b1 = B + ldb;
      const int8_t* b2 = B + 2 * ldb;
      const int8_t* b3 = B + 3 * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va0 = load_bf16_as_f32m2(a0 + k, vl);
        vfloat32m2_t va1 = load_bf16_as_f32m2(a1 + k, vl);
        vfloat32m2_t vb0 = load_i8_as_f32m2(b0 + k, vl);
        c00 = __riscv_vfmacc_vv_f32m2_tu(c00, va0, vb0, vl);
        c10 = __riscv_vfmacc_vv_f32m2_tu(c10, va1, vb0, vl);
        vfloat32m2_t vb1 = load_i8_as_f32m2(b1 + k, vl);
        c01 = __riscv_vfmacc_vv_f32m2_tu(c01, va0, vb1, vl);
        c11 = __riscv_vfmacc_vv_f32m2_tu(c11, va1, vb1, vl);
        vfloat32m2_t vb2 = load_i8_as_f32m2(b2 + k, vl);
        c02 = __riscv_vfmacc_vv_f32m2_tu(c02, va0, vb2, vl);
        c12 = __riscv_vfmacc_vv_f32m2_tu(c12, va1, vb2, vl);
        vfloat32m2_t vb3 = load_i8_as_f32m2(b3 + k, vl);
        c03 = __riscv_vfmacc_vv_f32m2_tu(c03, va0, vb3, vl);
        c13 = __riscv_vfmacc_vv_f32m2_tu(c13, va1, vb3, vl);
        k += static_cast<int64_t>(vl);
      }
      C[m * ldc + 0] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c00, vzero, vlmax)) * sc[0]);
      C[m * ldc + 1] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c01, vzero, vlmax)) * sc[1]);
      C[m * ldc + 2] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c02, vzero, vlmax)) * sc[2]);
      C[m * ldc + 3] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c03, vzero, vlmax)) * sc[3]);
      C[(m + 1) * ldc + 0] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c10, vzero, vlmax)) * sc[0]);
      C[(m + 1) * ldc + 1] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c11, vzero, vlmax)) * sc[1]);
      C[(m + 1) * ldc + 2] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c12, vzero, vlmax)) * sc[2]);
      C[(m + 1) * ldc + 3] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c13, vzero, vlmax)) * sc[3]);
    } else {
      for (int n = 0; n < block_n; ++n) {
        vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        const int8_t* bn = B + n * ldb;
        for (int64_t k = 0; k < K;) {
          const size_t vl = __riscv_vsetvl_e32m2(K - k);
          vfloat32m2_t vb = load_i8_as_f32m2(bn + k, vl);
          c0 = __riscv_vfmacc_vv_f32m2_tu(c0, load_bf16_as_f32m2(a0 + k, vl), vb, vl);
          c1 = __riscv_vfmacc_vv_f32m2_tu(c1, load_bf16_as_f32m2(a1 + k, vl), vb, vl);
          k += static_cast<int64_t>(vl);
        }
        C[m * ldc + n] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c0, vzero, vlmax)) * sc[n]);
        C[(m + 1) * ldc + n] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c1, vzero, vlmax)) * sc[n]);
      }
    }
  }
  for (; m < block_m; ++m) {
    const uint16_t* am = A + m * lda;
    for (int n = 0; n < block_n; ++n) {
      vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* bn = B + n * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va = load_bf16_as_f32m2(am + k, vl);
        vfloat32m2_t vb = load_i8_as_f32m2(bn + k, vl);
        acc = __riscv_vfmacc_vv_f32m2_tu(acc, va, vb, vl);
        k += static_cast<int64_t>(vl);
      }
      C[m * ldc + n] = f32_to_bf16_scalar(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, vzero, vlmax)) * sc[n]);
    }
  }
}

#if defined(HAVE_RVV_ZVFH)
__attribute__((target("arch=+zvfh")))
inline void int8pack_mm_tile_fp16_zvfh(
    int block_m,
    int block_n,
    const uint16_t* __restrict__ A,
    const int8_t* __restrict__ B,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K) {
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  float sc[4];
  {
    vfloat16m1_t vsc16 = __riscv_vreinterpret_v_u16m1_f16m1(
        __riscv_vle16_v_u16m1(scales, static_cast<size_t>(block_n)));
    vfloat32m2_t vsc32 = __riscv_vfwcvt_f_f_v_f32m2(vsc16, static_cast<size_t>(block_n));
    __riscv_vse32_v_f32m2(sc, vsc32, static_cast<size_t>(block_n));
  }

  int m = 0;
  for (; m + 1 < block_m; m += 2) {
    const uint16_t* a0 = A + m * lda;
    const uint16_t* a1 = A + (m + 1) * lda;
    float out0[4], out1[4];
    if (block_n == 4) {
      vfloat32m2_t c00 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c01 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c02 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c03 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c10 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c11 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c12 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      vfloat32m2_t c13 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* b0 = B;
      const int8_t* b1 = B + ldb;
      const int8_t* b2 = B + 2 * ldb;
      const int8_t* b3 = B + 3 * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va0 = __riscv_vfwcvt_f_f_v_f32m2(
            __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(a0 + k, vl)), vl);
        vfloat32m2_t va1 = __riscv_vfwcvt_f_f_v_f32m2(
            __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(a1 + k, vl)), vl);
        vfloat32m2_t vb0 = __riscv_vfcvt_f_x_v_f32m2(
            __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(b0 + k, vl), vl), vl);
        c00 = __riscv_vfmacc_vv_f32m2_tu(c00, va0, vb0, vl);
        c10 = __riscv_vfmacc_vv_f32m2_tu(c10, va1, vb0, vl);
        vfloat32m2_t vb1 = __riscv_vfcvt_f_x_v_f32m2(
            __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(b1 + k, vl), vl), vl);
        c01 = __riscv_vfmacc_vv_f32m2_tu(c01, va0, vb1, vl);
        c11 = __riscv_vfmacc_vv_f32m2_tu(c11, va1, vb1, vl);
        vfloat32m2_t vb2 = __riscv_vfcvt_f_x_v_f32m2(
            __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(b2 + k, vl), vl), vl);
        c02 = __riscv_vfmacc_vv_f32m2_tu(c02, va0, vb2, vl);
        c12 = __riscv_vfmacc_vv_f32m2_tu(c12, va1, vb2, vl);
        vfloat32m2_t vb3 = __riscv_vfcvt_f_x_v_f32m2(
            __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(b3 + k, vl), vl), vl);
        c03 = __riscv_vfmacc_vv_f32m2_tu(c03, va0, vb3, vl);
        c13 = __riscv_vfmacc_vv_f32m2_tu(c13, va1, vb3, vl);
        k += static_cast<int64_t>(vl);
      }
      out0[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c00, vzero, vlmax)) * sc[0];
      out0[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c01, vzero, vlmax)) * sc[1];
      out0[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c02, vzero, vlmax)) * sc[2];
      out0[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c03, vzero, vlmax)) * sc[3];
      out1[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c10, vzero, vlmax)) * sc[0];
      out1[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c11, vzero, vlmax)) * sc[1];
      out1[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c12, vzero, vlmax)) * sc[2];
      out1[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c13, vzero, vlmax)) * sc[3];
    } else {
      for (int n = 0; n < block_n; ++n) {
        vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
        const int8_t* bn = B + n * ldb;
        for (int64_t k = 0; k < K;) {
          const size_t vl = __riscv_vsetvl_e32m2(K - k);
          vfloat32m2_t vb = __riscv_vfcvt_f_x_v_f32m2(
              __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(bn + k, vl), vl), vl);
          vfloat32m2_t va0 = __riscv_vfwcvt_f_f_v_f32m2(
              __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(a0 + k, vl)), vl);
          vfloat32m2_t va1 = __riscv_vfwcvt_f_f_v_f32m2(
              __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(a1 + k, vl)), vl);
          c0 = __riscv_vfmacc_vv_f32m2_tu(c0, va0, vb, vl);
          c1 = __riscv_vfmacc_vv_f32m2_tu(c1, va1, vb, vl);
          k += static_cast<int64_t>(vl);
        }
        out0[n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c0, vzero, vlmax)) * sc[n];
        out1[n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(c1, vzero, vlmax)) * sc[n];
      }
    }
    vfloat16m1_t v0 = __riscv_vfncvt_f_f_w_f16m1(
        __riscv_vle32_v_f32m2(out0, static_cast<size_t>(block_n)), static_cast<size_t>(block_n));
    vfloat16m1_t v1 = __riscv_vfncvt_f_f_w_f16m1(
        __riscv_vle32_v_f32m2(out1, static_cast<size_t>(block_n)), static_cast<size_t>(block_n));
    __riscv_vse16_v_u16m1(C + m * ldc, __riscv_vreinterpret_v_f16m1_u16m1(v0), static_cast<size_t>(block_n));
    __riscv_vse16_v_u16m1(C + (m + 1) * ldc, __riscv_vreinterpret_v_f16m1_u16m1(v1), static_cast<size_t>(block_n));
  }
  for (; m < block_m; ++m) {
    const uint16_t* am = A + m * lda;
    float out[4];
    for (int n = 0; n < block_n; ++n) {
      vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
      const int8_t* bn = B + n * ldb;
      for (int64_t k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e32m2(K - k);
        vfloat32m2_t va = __riscv_vfwcvt_f_f_v_f32m2(
            __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(am + k, vl)), vl);
        vfloat32m2_t vb = __riscv_vfcvt_f_x_v_f32m2(
            __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(bn + k, vl), vl), vl);
        acc = __riscv_vfmacc_vv_f32m2_tu(acc, va, vb, vl);
        k += static_cast<int64_t>(vl);
      }
      out[n] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, vzero, vlmax)) * sc[n];
    }
    vfloat16m1_t v = __riscv_vfncvt_f_f_w_f16m1(
        __riscv_vle32_v_f32m2(out, static_cast<size_t>(block_n)), static_cast<size_t>(block_n));
    __riscv_vse16_v_u16m1(C + m * ldc, __riscv_vreinterpret_v_f16m1_u16m1(v), static_cast<size_t>(block_n));
  }
}
#endif // HAVE_RVV_ZVFH

// ---------------- INT8 x INT8 -> INT32 dot / 4-row fallback ----------------

inline int32_t int_mm_dot_rvv(const int8_t* a, const int8_t* b, int64_t k) {
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);
  for (int64_t j = 0; j < k;) {
    const size_t vl = __riscv_vsetvl_e8m1(k - j);
    vint8m1_t va = __riscv_vle8_v_i8m1(a + j, vl);
    vint8m1_t vb = __riscv_vle8_v_i8m1(b + j, vl);
    vint16m2_t prod = __riscv_vwmul_vv_i16m2(va, vb, vl);
    acc = __riscv_vwadd_wv_i32m4_tu(acc, acc, prod, vl);
    j += static_cast<int64_t>(vl);
  }
  vint32m1_t vzero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(acc, vzero, vlmax));
}

inline void int_mm_four_rows_rvv(
    const int8_t* x0,
    const int8_t* y,
    int32_t* out,
    int64_t k,
    int64_t lda,
    int64_t ldc) {
  const int8_t* x1 = x0 + lda;
  const int8_t* x2 = x1 + lda;
  const int8_t* x3 = x2 + lda;
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vint32m4_t a0 = __riscv_vmv_v_x_i32m4(0, vlmax);
  vint32m4_t a1 = __riscv_vmv_v_x_i32m4(0, vlmax);
  vint32m4_t a2 = __riscv_vmv_v_x_i32m4(0, vlmax);
  vint32m4_t a3 = __riscv_vmv_v_x_i32m4(0, vlmax);
  for (int64_t j = 0; j < k;) {
    const size_t vl = __riscv_vsetvl_e8m1(k - j);
    vint8m1_t vy = __riscv_vle8_v_i8m1(y + j, vl);
    a0 = __riscv_vwadd_wv_i32m4_tu(a0, a0, __riscv_vwmul_vv_i16m2(__riscv_vle8_v_i8m1(x0 + j, vl), vy, vl), vl);
    a1 = __riscv_vwadd_wv_i32m4_tu(a1, a1, __riscv_vwmul_vv_i16m2(__riscv_vle8_v_i8m1(x1 + j, vl), vy, vl), vl);
    a2 = __riscv_vwadd_wv_i32m4_tu(a2, a2, __riscv_vwmul_vv_i16m2(__riscv_vle8_v_i8m1(x2 + j, vl), vy, vl), vl);
    a3 = __riscv_vwadd_wv_i32m4_tu(a3, a3, __riscv_vwmul_vv_i16m2(__riscv_vle8_v_i8m1(x3 + j, vl), vy, vl), vl);
    j += static_cast<int64_t>(vl);
  }
  vint32m1_t vzero = __riscv_vmv_s_x_i32m1(0, 1);
  out[0] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(a0, vzero, vlmax));
  out[ldc] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(a1, vzero, vlmax));
  out[2 * ldc] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(a2, vzero, vlmax));
  out[3 * ldc] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(a3, vzero, vlmax));
}

// ---------------- INT4 weight packing & matmul (int4pack_mm) ----------------
// Split-nibble RVV layout for a block of nb_size columns (nb_size in {16, 32, 48, 64}):
//   half = nb_size / 2
//   For each k in [0, K), d in [0, half):
//     dst[k * half + d] = ((weight[d + half, k] & 0x0F) << 4) | (weight[d, k] & 0x0F)
// This gives 100% unit-stride contiguous vector unpacking for any VLEN >= 128
// with zero vrgather and zero strided loads.

// Core INT4 micro-tile for float A/C, pre-unpacked float scale/zero arrays per group.
// Supports block_m in [1..4], block_n in {16, 32, 48, 64}, any VLEN >= 128.
inline void int4pack_mm_tile_f32_rvv(
    int block_m,
    int block_n,
    const float* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ ScaleAndZeros,
    float* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K,
    int64_t block_k) {
  const int half = block_n / 2;
  float c_buf[4][64];
  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n; ++n) {
      c_buf[m][n] = 0.0f;
    }
  }

  float sc[64], zp[64];
  for (int64_t k0 = 0, kb = 0; k0 < K; k0 += block_k, ++kb) {
    const float* sz = ScaleAndZeros + kb * ldc * 2;
    for (int n = 0; n < block_n; ++n) {
      sc[n] = sz[n * 2];
      zp[n] = sz[n * 2 + 1];
    }
    const int64_t k1 = std::min<int64_t>(K, k0 + block_k);
    // Strip-mine d over [0, half) so both lo [d..d+vl) and hi [half+d..half+d+vl)
    // stay in vector registers across the entire block_k K-group!
    for (int d = 0; d < half;) {
      const size_t vl = __riscv_vsetvl_e32m2(half - d);
      vfloat32m2_t s_lo = __riscv_vle32_v_f32m2(sc + d, vl);
      vfloat32m2_t z_lo = __riscv_vle32_v_f32m2(zp + d, vl);
      vfloat32m2_t s_hi = __riscv_vle32_v_f32m2(sc + half + d, vl);
      vfloat32m2_t z_hi = __riscv_vle32_v_f32m2(zp + half + d, vl);

      vfloat32m2_t acc_lo0 = __riscv_vle32_v_f32m2(c_buf[0] + d, vl);
      vfloat32m2_t acc_hi0 = __riscv_vle32_v_f32m2(c_buf[0] + half + d, vl);
      vfloat32m2_t acc_lo1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + half + d, vl) : acc_hi0;

      for (int64_t k = k0; k < k1; ++k) {
        vuint8mf2_t raw = __riscv_vle8_v_u8mf2(B + k * ldb + d, vl);
        vuint8mf2_t lo_u8 = __riscv_vand_vx_u8mf2(raw, 0x0Fu, vl);
        vuint8mf2_t hi_u8 = __riscv_vsrl_vx_u8mf2(raw, 4, vl);
        vint32m2_t lo_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(lo_u8, vl)), 8, vl);
        vint32m2_t hi_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(hi_u8, vl)), 8, vl);
        vfloat32m2_t b_lo = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(lo_i32, vl), s_lo, z_lo, vl);
        vfloat32m2_t b_hi = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(hi_i32, vl), s_hi, z_hi, vl);

        float a0 = A[0 * lda + k];
        acc_lo0 = __riscv_vfmacc_vf_f32m2(acc_lo0, a0, b_lo, vl);
        acc_hi0 = __riscv_vfmacc_vf_f32m2(acc_hi0, a0, b_hi, vl);
        if (block_m > 1) {
          float a1 = A[1 * lda + k];
          acc_lo1 = __riscv_vfmacc_vf_f32m2(acc_lo1, a1, b_lo, vl);
          acc_hi1 = __riscv_vfmacc_vf_f32m2(acc_hi1, a1, b_hi, vl);
        }
        if (block_m > 2) {
          float a2 = A[2 * lda + k];
          acc_lo2 = __riscv_vfmacc_vf_f32m2(acc_lo2, a2, b_lo, vl);
          acc_hi2 = __riscv_vfmacc_vf_f32m2(acc_hi2, a2, b_hi, vl);
        }
        if (block_m > 3) {
          float a3 = A[3 * lda + k];
          acc_lo3 = __riscv_vfmacc_vf_f32m2(acc_lo3, a3, b_lo, vl);
          acc_hi3 = __riscv_vfmacc_vf_f32m2(acc_hi3, a3, b_hi, vl);
        }
      }

      __riscv_vse32_v_f32m2(c_buf[0] + d, acc_lo0, vl);
      __riscv_vse32_v_f32m2(c_buf[0] + half + d, acc_hi0, vl);
      if (block_m > 1) {
        __riscv_vse32_v_f32m2(c_buf[1] + d, acc_lo1, vl);
        __riscv_vse32_v_f32m2(c_buf[1] + half + d, acc_hi1, vl);
      }
      if (block_m > 2) {
        __riscv_vse32_v_f32m2(c_buf[2] + d, acc_lo2, vl);
        __riscv_vse32_v_f32m2(c_buf[2] + half + d, acc_hi2, vl);
      }
      if (block_m > 3) {
        __riscv_vse32_v_f32m2(c_buf[3] + d, acc_lo3, vl);
        __riscv_vse32_v_f32m2(c_buf[3] + half + d, acc_hi3, vl);
      }
      d += static_cast<int>(vl);
    }
  }

  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n;) {
      const size_t vl = __riscv_vsetvl_e32m2(block_n - n);
      __riscv_vse32_v_f32m2(C + m * ldc + n, __riscv_vle32_v_f32m2(c_buf[m] + n, vl), vl);
      n += static_cast<int>(vl);
    }
  }
}

inline void int4pack_mm_tile_bf16_rvv(
    int block_m,
    int block_n,
    const uint16_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint16_t* __restrict__ ScaleAndZeros,
    uint16_t* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K,
    int64_t block_k) {
  const int half = block_n / 2;
  float c_buf[4][64];
  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n; ++n) {
      c_buf[m][n] = 0.0f;
    }
  }

  float sc[64], zp[64];
  for (int64_t k0 = 0, kb = 0; k0 < K; k0 += block_k, ++kb) {
    const uint16_t* sz = ScaleAndZeros + kb * ldc * 2;
    for (int n = 0; n < block_n; ++n) {
      sc[n] = bf16_to_f32_scalar(sz[n * 2]);
      zp[n] = bf16_to_f32_scalar(sz[n * 2 + 1]);
    }
    const int64_t k1 = std::min<int64_t>(K, k0 + block_k);
    for (int d = 0; d < half;) {
      const size_t vl = __riscv_vsetvl_e32m2(half - d);
      vfloat32m2_t s_lo = __riscv_vle32_v_f32m2(sc + d, vl);
      vfloat32m2_t z_lo = __riscv_vle32_v_f32m2(zp + d, vl);
      vfloat32m2_t s_hi = __riscv_vle32_v_f32m2(sc + half + d, vl);
      vfloat32m2_t z_hi = __riscv_vle32_v_f32m2(zp + half + d, vl);

      vfloat32m2_t acc_lo0 = __riscv_vle32_v_f32m2(c_buf[0] + d, vl);
      vfloat32m2_t acc_hi0 = __riscv_vle32_v_f32m2(c_buf[0] + half + d, vl);
      vfloat32m2_t acc_lo1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + half + d, vl) : acc_hi0;

      for (int64_t k = k0; k < k1; ++k) {
        vuint8mf2_t raw = __riscv_vle8_v_u8mf2(B + k * ldb + d, vl);
        vuint8mf2_t lo_u8 = __riscv_vand_vx_u8mf2(raw, 0x0Fu, vl);
        vuint8mf2_t hi_u8 = __riscv_vsrl_vx_u8mf2(raw, 4, vl);
        vint32m2_t lo_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(lo_u8, vl)), 8, vl);
        vint32m2_t hi_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(hi_u8, vl)), 8, vl);
        vfloat32m2_t b_lo = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(lo_i32, vl), s_lo, z_lo, vl);
        vfloat32m2_t b_hi = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(hi_i32, vl), s_hi, z_hi, vl);

        float a0 = bf16_to_f32_scalar(A[0 * lda + k]);
        acc_lo0 = __riscv_vfmacc_vf_f32m2(acc_lo0, a0, b_lo, vl);
        acc_hi0 = __riscv_vfmacc_vf_f32m2(acc_hi0, a0, b_hi, vl);
        if (block_m > 1) {
          float a1 = bf16_to_f32_scalar(A[1 * lda + k]);
          acc_lo1 = __riscv_vfmacc_vf_f32m2(acc_lo1, a1, b_lo, vl);
          acc_hi1 = __riscv_vfmacc_vf_f32m2(acc_hi1, a1, b_hi, vl);
        }
        if (block_m > 2) {
          float a2 = bf16_to_f32_scalar(A[2 * lda + k]);
          acc_lo2 = __riscv_vfmacc_vf_f32m2(acc_lo2, a2, b_lo, vl);
          acc_hi2 = __riscv_vfmacc_vf_f32m2(acc_hi2, a2, b_hi, vl);
        }
        if (block_m > 3) {
          float a3 = bf16_to_f32_scalar(A[3 * lda + k]);
          acc_lo3 = __riscv_vfmacc_vf_f32m2(acc_lo3, a3, b_lo, vl);
          acc_hi3 = __riscv_vfmacc_vf_f32m2(acc_hi3, a3, b_hi, vl);
        }
      }

      __riscv_vse32_v_f32m2(c_buf[0] + d, acc_lo0, vl);
      __riscv_vse32_v_f32m2(c_buf[0] + half + d, acc_hi0, vl);
      if (block_m > 1) {
        __riscv_vse32_v_f32m2(c_buf[1] + d, acc_lo1, vl);
        __riscv_vse32_v_f32m2(c_buf[1] + half + d, acc_hi1, vl);
      }
      if (block_m > 2) {
        __riscv_vse32_v_f32m2(c_buf[2] + d, acc_lo2, vl);
        __riscv_vse32_v_f32m2(c_buf[2] + half + d, acc_hi2, vl);
      }
      if (block_m > 3) {
        __riscv_vse32_v_f32m2(c_buf[3] + d, acc_lo3, vl);
        __riscv_vse32_v_f32m2(c_buf[3] + half + d, acc_hi3, vl);
      }
      d += static_cast<int>(vl);
    }
  }

  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n;) {
      const size_t vl = __riscv_vsetvl_e32m2(block_n - n);
      store_f32m2_as_bf16(C + m * ldc + n, __riscv_vle32_v_f32m2(c_buf[m] + n, vl), vl);
      n += static_cast<int>(vl);
    }
  }
}

#if defined(HAVE_RVV_ZVFH)
__attribute__((target("arch=+zvfh")))
inline void int4pack_mm_tile_fp16_zvfh(
    int block_m,
    int block_n,
    const uint16_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint16_t* __restrict__ ScaleAndZeros,
    uint16_t* __restrict__ C,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    int64_t K,
    int64_t block_k) {
  const int half = block_n / 2;
  float c_buf[4][64];
  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n; ++n) {
      c_buf[m][n] = 0.0f;
    }
  }

  float sc[64], zp[64];
  float a_buf[4];
  for (int64_t k0 = 0, kb = 0; k0 < K; k0 += block_k, ++kb) {
    const uint16_t* sz = ScaleAndZeros + kb * ldc * 2;
    // Convert 2 * block_n FP16 values to float via Zvfh, then deinterleave.
    float sz_f32[128];
    const int total_sz = block_n * 2;
    for (int i = 0; i < total_sz;) {
      const size_t vl = __riscv_vsetvl_e32m2(total_sz - i);
      vfloat16m1_t v16 = __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(sz + i, vl));
      __riscv_vse32_v_f32m2(sz_f32 + i, __riscv_vfwcvt_f_f_v_f32m2(v16, vl), vl);
      i += static_cast<int>(vl);
    }
    for (int n = 0; n < block_n; ++n) {
      sc[n] = sz_f32[n * 2];
      zp[n] = sz_f32[n * 2 + 1];
    }
    const int64_t k1 = (k0 + block_k < K) ? (k0 + block_k) : K;
    for (int d = 0; d < half;) {
      const size_t vl = __riscv_vsetvl_e32m2(half - d);
      vfloat32m2_t s_lo = __riscv_vle32_v_f32m2(sc + d, vl);
      vfloat32m2_t z_lo = __riscv_vle32_v_f32m2(zp + d, vl);
      vfloat32m2_t s_hi = __riscv_vle32_v_f32m2(sc + half + d, vl);
      vfloat32m2_t z_hi = __riscv_vle32_v_f32m2(zp + half + d, vl);

      vfloat32m2_t acc_lo0 = __riscv_vle32_v_f32m2(c_buf[0] + d, vl);
      vfloat32m2_t acc_hi0 = __riscv_vle32_v_f32m2(c_buf[0] + half + d, vl);
      vfloat32m2_t acc_lo1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi1 = (block_m > 1) ? __riscv_vle32_v_f32m2(c_buf[1] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi2 = (block_m > 2) ? __riscv_vle32_v_f32m2(c_buf[2] + half + d, vl) : acc_hi0;
      vfloat32m2_t acc_lo3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + d, vl) : acc_lo0;
      vfloat32m2_t acc_hi3 = (block_m > 3) ? __riscv_vle32_v_f32m2(c_buf[3] + half + d, vl) : acc_hi0;

      for (int64_t k = k0; k < k1; ++k) {
        uint16_t a_raw[4] = {A[0 * lda + k], 0, 0, 0};
        if (block_m > 1) a_raw[1] = A[1 * lda + k];
        if (block_m > 2) a_raw[2] = A[2 * lda + k];
        if (block_m > 3) a_raw[3] = A[3 * lda + k];
        vfloat16m1_t va16 = __riscv_vreinterpret_v_u16m1_f16m1(
            __riscv_vle16_v_u16m1(a_raw, static_cast<size_t>(block_m)));
        __riscv_vse32_v_f32m2(
            a_buf, __riscv_vfwcvt_f_f_v_f32m2(va16, static_cast<size_t>(block_m)),
            static_cast<size_t>(block_m));

        vuint8mf2_t raw = __riscv_vle8_v_u8mf2(B + k * ldb + d, vl);
        vuint8mf2_t lo_u8 = __riscv_vand_vx_u8mf2(raw, 0x0Fu, vl);
        vuint8mf2_t hi_u8 = __riscv_vsrl_vx_u8mf2(raw, 4, vl);
        vint32m2_t lo_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(lo_u8, vl)), 8, vl);
        vint32m2_t hi_i32 = __riscv_vsub_vx_i32m2(
            __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(hi_u8, vl)), 8, vl);
        vfloat32m2_t b_lo = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(lo_i32, vl), s_lo, z_lo, vl);
        vfloat32m2_t b_hi = __riscv_vfmadd_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(hi_i32, vl), s_hi, z_hi, vl);

        acc_lo0 = __riscv_vfmacc_vf_f32m2(acc_lo0, a_buf[0], b_lo, vl);
        acc_hi0 = __riscv_vfmacc_vf_f32m2(acc_hi0, a_buf[0], b_hi, vl);
        if (block_m > 1) {
          acc_lo1 = __riscv_vfmacc_vf_f32m2(acc_lo1, a_buf[1], b_lo, vl);
          acc_hi1 = __riscv_vfmacc_vf_f32m2(acc_hi1, a_buf[1], b_hi, vl);
        }
        if (block_m > 2) {
          acc_lo2 = __riscv_vfmacc_vf_f32m2(acc_lo2, a_buf[2], b_lo, vl);
          acc_hi2 = __riscv_vfmacc_vf_f32m2(acc_hi2, a_buf[2], b_hi, vl);
        }
        if (block_m > 3) {
          acc_lo3 = __riscv_vfmacc_vf_f32m2(acc_lo3, a_buf[3], b_lo, vl);
          acc_hi3 = __riscv_vfmacc_vf_f32m2(acc_hi3, a_buf[3], b_hi, vl);
        }
      }

      __riscv_vse32_v_f32m2(c_buf[0] + d, acc_lo0, vl);
      __riscv_vse32_v_f32m2(c_buf[0] + half + d, acc_hi0, vl);
      if (block_m > 1) {
        __riscv_vse32_v_f32m2(c_buf[1] + d, acc_lo1, vl);
        __riscv_vse32_v_f32m2(c_buf[1] + half + d, acc_hi1, vl);
      }
      if (block_m > 2) {
        __riscv_vse32_v_f32m2(c_buf[2] + d, acc_lo2, vl);
        __riscv_vse32_v_f32m2(c_buf[2] + half + d, acc_hi2, vl);
      }
      if (block_m > 3) {
        __riscv_vse32_v_f32m2(c_buf[3] + d, acc_lo3, vl);
        __riscv_vse32_v_f32m2(c_buf[3] + half + d, acc_hi3, vl);
      }
      d += static_cast<int>(vl);
    }
  }

  for (int m = 0; m < block_m; ++m) {
    for (int n = 0; n < block_n;) {
      const size_t vl = __riscv_vsetvl_e32m2(block_n - n);
      vfloat16m1_t v16 = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(c_buf[m] + n, vl), vl);
      __riscv_vse16_v_u16m1(C + m * ldc + n, __riscv_vreinterpret_v_f16m1_u16m1(v16), vl);
      n += static_cast<int>(vl);
    }
  }
}
#endif // HAVE_RVV_ZVFH

} // namespace at::native::rvv_quant

#endif // defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
