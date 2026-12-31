#pragma once

#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000

#include <riscv_vector.h>

#include <cstdint>

namespace at::native::rvv_gemm {

constexpr int64_t kGemmNr = 8;
constexpr int64_t kGemmKc = 256;

// Pack a (vl x kc) micro-panel of A^T into contiguous column-major layout
// a_pack[l * vl + ii] for 0 <= l < kc, 0 <= ii < vl.
inline void pack_a_trans_u16(
    size_t vl,
    int64_t kc,
    const uint16_t* a,
    int64_t lda,
    int64_t i0,
    int64_t l0,
    uint16_t* a_pack) {
  for (size_t ii = 0; ii < vl; ++ii) {
    const uint16_t* src = a + (i0 + static_cast<int64_t>(ii)) * lda + l0;
    uint16_t* dst = a_pack + static_cast<int64_t>(ii);
    for (int64_t l = 0; l < kc; ++l) {
      dst[l * static_cast<int64_t>(vl)] = src[l];
    }
  }
}

// ---------------- FP16 (Zvfh) leaf kernels ----------------
// Keep STL/parallel_for out of target-attributed functions to avoid GCC 14
// always_inline target-mismatch errors.
#if defined(HAVE_RVV_ZVFH)

__attribute__((target("arch=+zvfh")))
inline float fp16_dot_zvfh(
    const uint16_t* a,
    const uint16_t* b,
    int64_t len) {
  if (len <= 0) {
    return 0.0f;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e16m2(len - i);
    vfloat16m2_t va =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a + i, vl));
    vfloat16m2_t vb =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(b + i, vl));
    acc = __riscv_vfwmacc_vv_f32m4_tu(acc, va, vb, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax);
  return __riscv_vfmv_f_s_f32m1_f32(sum);
}

__attribute__((target("arch=+zvfh")))
inline void fp16_dot4_zvfh(
    const uint16_t* x,
    const uint16_t* a0,
    const uint16_t* a1,
    const uint16_t* a2,
    const uint16_t* a3,
    int64_t len,
    float out[4]) {
  if (len <= 0) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc3 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e16m2(len - i);
    vfloat16m2_t vx =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl));
    vfloat16m2_t v0 =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a0 + i, vl));
    vfloat16m2_t v1 =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a1 + i, vl));
    vfloat16m2_t v2 =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a2 + i, vl));
    vfloat16m2_t v3 =
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(a3 + i, vl));
    acc0 = __riscv_vfwmacc_vv_f32m4_tu(acc0, vx, v0, vl);
    acc1 = __riscv_vfwmacc_vv_f32m4_tu(acc1, vx, v1, vl);
    acc2 = __riscv_vfwmacc_vv_f32m4_tu(acc2, vx, v2, vl);
    acc3 = __riscv_vfwmacc_vv_f32m4_tu(acc3, vx, v3, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  out[0] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc0, zero, vlmax));
  out[1] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc1, zero, vlmax));
  out[2] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc2, zero, vlmax));
  out[3] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc3, zero, vlmax));
}

__attribute__((target("arch=+zvfh")))
inline void fp16_store_col_m2_f16(
    uint16_t* dst,
    vfloat32m2_t acc,
    float alpha,
    float beta,
    size_t vl) {
  if (alpha != 1.0f) {
    acc = __riscv_vfmul_vf_f32m2(acc, alpha, vl);
  }
  if (beta != 0.0f) {
    vfloat16m1_t vc16 =
        __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(dst, vl));
    vfloat32m2_t vc = __riscv_vfwcvt_f_f_v_f32m2(vc16, vl);
    acc = __riscv_vfmacc_vf_f32m2(acc, beta, vc, vl);
  }
  vfloat16m1_t out = __riscv_vfncvt_f_f_w_f16m1(acc, vl);
  __riscv_vse16_v_u16m1(dst, __riscv_vreinterpret_v_f16m1_u16m1(out), vl);
}

__attribute__((target("arch=+zvfh")))
inline void fp16_store_col_m2_f32(
    float* dst,
    vfloat32m2_t acc,
    float alpha,
    float beta,
    size_t vl) {
  if (alpha != 1.0f) {
    acc = __riscv_vfmul_vf_f32m2(acc, alpha, vl);
  }
  if (beta != 0.0f) {
    vfloat32m2_t vc = __riscv_vle32_v_f32m2(dst, vl);
    acc = __riscv_vfmacc_vf_f32m2(acc, beta, vc, vl);
  }
  __riscv_vse32_v_f32m2(dst, acc, vl);
}

__attribute__((target("arch=+zvfh")))
inline void fp16_pack_b_f16(
    bool transb,
    int64_t nr,
    int64_t kc,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    int64_t l0,
    _Float16* b_pack) {
  if (!transb) {
    if (nr == kGemmNr) {
      for (int64_t l = 0; l < kc; ++l) {
        _Float16* dst = b_pack + l * kGemmNr;
        const int64_t row = l0 + l;
        __builtin_memcpy(dst + 0, b_u16 + (j0 + 0) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 1, b_u16 + (j0 + 1) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 2, b_u16 + (j0 + 2) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 3, b_u16 + (j0 + 3) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 4, b_u16 + (j0 + 4) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 5, b_u16 + (j0 + 5) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 6, b_u16 + (j0 + 6) * ldb + row, sizeof(_Float16));
        __builtin_memcpy(dst + 7, b_u16 + (j0 + 7) * ldb + row, sizeof(_Float16));
      }
    } else {
      for (int64_t l = 0; l < kc; ++l) {
        _Float16* dst = b_pack + l * nr;
        const int64_t row = l0 + l;
        for (int64_t jj = 0; jj < nr; ++jj) {
          __builtin_memcpy(dst + jj, b_u16 + (j0 + jj) * ldb + row, sizeof(_Float16));
        }
      }
    }
  } else {
    for (int64_t l = 0; l < kc; ++l) {
      const uint16_t* src = b_u16 + (l0 + l) * ldb + j0;
      _Float16* dst = b_pack + l * nr;
      for (int64_t jj = 0; jj < nr; ++jj) {
        __builtin_memcpy(dst + jj, src + jj, sizeof(_Float16));
      }
    }
  }
}

__attribute__((target("arch=+zvfh")))
inline void fp16_panel_m2x8_zvfh(
    bool transa,
    bool transb,
    size_t vl,
    int64_t k,
    float alpha,
    float beta,
    const uint16_t* a_u16,
    int64_t lda,
    int64_t i0,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    uint16_t* a_pack,
    uint16_t* c_f16,
    float* c_f32,
    int64_t ldc) {
  _Float16 b_pack[kGemmKc * kGemmNr];

  vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c4 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c5 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

  for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
    const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
    const uint16_t* ap = nullptr;
    int64_t a_stride = 0;
    if (!transa) {
      ap = a_u16 + l0 * lda + i0;
      a_stride = lda;
    } else {
      pack_a_trans_u16(vl, kc, a_u16, lda, i0, l0, a_pack);
      ap = a_pack;
      a_stride = static_cast<int64_t>(vl);
    }
    fp16_pack_b_f16(transb, kGemmNr, kc, b_u16, ldb, j0, l0, b_pack);

    const _Float16* bp = b_pack;
    for (int64_t l = 0; l < kc; ++l) {
      vfloat16m1_t va =
          __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(ap, vl));
      c0 = __riscv_vfwmacc_vf_f32m2(c0, bp[0], va, vl);
      c1 = __riscv_vfwmacc_vf_f32m2(c1, bp[1], va, vl);
      c2 = __riscv_vfwmacc_vf_f32m2(c2, bp[2], va, vl);
      c3 = __riscv_vfwmacc_vf_f32m2(c3, bp[3], va, vl);
      c4 = __riscv_vfwmacc_vf_f32m2(c4, bp[4], va, vl);
      c5 = __riscv_vfwmacc_vf_f32m2(c5, bp[5], va, vl);
      c6 = __riscv_vfwmacc_vf_f32m2(c6, bp[6], va, vl);
      c7 = __riscv_vfwmacc_vf_f32m2(c7, bp[7], va, vl);
      ap += a_stride;
      bp += kGemmNr;
    }
  }

  if (c_f16 != nullptr) {
    uint16_t* dst = c_f16 + j0 * ldc + i0;
    fp16_store_col_m2_f16(dst + 0 * ldc, c0, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 1 * ldc, c1, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 2 * ldc, c2, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 3 * ldc, c3, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 4 * ldc, c4, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 5 * ldc, c5, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 6 * ldc, c6, alpha, beta, vl);
    fp16_store_col_m2_f16(dst + 7 * ldc, c7, alpha, beta, vl);
  } else {
    float* dst = c_f32 + j0 * ldc + i0;
    fp16_store_col_m2_f32(dst + 0 * ldc, c0, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 1 * ldc, c1, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 2 * ldc, c2, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 3 * ldc, c3, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 4 * ldc, c4, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 5 * ldc, c5, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 6 * ldc, c6, alpha, beta, vl);
    fp16_store_col_m2_f32(dst + 7 * ldc, c7, alpha, beta, vl);
  }
}

__attribute__((target("arch=+zvfh")))
inline void fp16_panel_m2_tail_zvfh(
    bool transa,
    bool transb,
    size_t vl,
    int64_t nr,
    int64_t k,
    float alpha,
    float beta,
    const uint16_t* a_u16,
    int64_t lda,
    int64_t i0,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    uint16_t* a_pack,
    uint16_t* c_f16,
    float* c_f32,
    int64_t ldc) {
  _Float16 b_pack[kGemmKc];

  for (int64_t jj = 0; jj < nr; ++jj) {
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
      const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
      const uint16_t* ap = nullptr;
      int64_t a_stride = 0;
      if (!transa) {
        ap = a_u16 + l0 * lda + i0;
        a_stride = lda;
      } else {
        pack_a_trans_u16(vl, kc, a_u16, lda, i0, l0, a_pack);
        ap = a_pack;
        a_stride = static_cast<int64_t>(vl);
      }
      fp16_pack_b_f16(transb, 1, kc, b_u16, ldb, j0 + jj, l0, b_pack);
      for (int64_t l = 0; l < kc; ++l) {
        vfloat16m1_t va =
            __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(ap, vl));
        acc = __riscv_vfwmacc_vf_f32m2(acc, b_pack[l], va, vl);
        ap += a_stride;
      }
    }
    if (c_f16 != nullptr) {
      fp16_store_col_m2_f16(c_f16 + (j0 + jj) * ldc + i0, acc, alpha, beta, vl);
    } else {
      fp16_store_col_m2_f32(c_f32 + (j0 + jj) * ldc + i0, acc, alpha, beta, vl);
    }
  }
}

#endif // defined(HAVE_RVV_ZVFH)

// ---------------- BF16 (pure RVV 1.0, no Zvfbfwma required) ----------------

inline float bf16_bits_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float val;
  __builtin_memcpy(&val, &u, sizeof(val));
  return val;
}

inline vfloat32m2_t bf16_load_widen_m2(const uint16_t* src, size_t vl) {
  vuint16m1_t v16 = __riscv_vle16_v_u16m1(src, vl);
  vuint32m2_t v32 = __riscv_vsll_vx_u32m2(__riscv_vwcvtu_x_x_v_u32m2(v16, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m2_f32m2(v32);
}

inline vfloat32m4_t bf16_load_widen_m4(const uint16_t* src, size_t vl) {
  vuint16m2_t v16 = __riscv_vle16_v_u16m2(src, vl);
  vuint32m4_t v32 = __riscv_vsll_vx_u32m4(__riscv_vwcvtu_x_x_v_u32m4(v16, vl), 16, vl);
  return __riscv_vreinterpret_v_u32m4_f32m4(v32);
}

inline float bf16_dot_rvv(
    const uint16_t* a,
    const uint16_t* b,
    int64_t len) {
  if (len <= 0) {
    return 0.0f;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e16m2(len - i);
    vfloat32m4_t va = bf16_load_widen_m4(a + i, vl);
    vfloat32m4_t vb = bf16_load_widen_m4(b + i, vl);
    acc = __riscv_vfmacc_vv_f32m4_tu(acc, va, vb, vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax);
  return __riscv_vfmv_f_s_f32m1_f32(sum);
}

inline void bf16_dot4_rvv(
    const uint16_t* x,
    const uint16_t* a0,
    const uint16_t* a1,
    const uint16_t* a2,
    const uint16_t* a3,
    int64_t len,
    float out[4]) {
  if (len <= 0) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc3 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e16m2(len - i);
    vfloat32m4_t vx = bf16_load_widen_m4(x + i, vl);
    acc0 = __riscv_vfmacc_vv_f32m4_tu(acc0, vx, bf16_load_widen_m4(a0 + i, vl), vl);
    acc1 = __riscv_vfmacc_vv_f32m4_tu(acc1, vx, bf16_load_widen_m4(a1 + i, vl), vl);
    acc2 = __riscv_vfmacc_vv_f32m4_tu(acc2, vx, bf16_load_widen_m4(a2 + i, vl), vl);
    acc3 = __riscv_vfmacc_vv_f32m4_tu(acc3, vx, bf16_load_widen_m4(a3 + i, vl), vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  out[0] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc0, zero, vlmax));
  out[1] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc1, zero, vlmax));
  out[2] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc2, zero, vlmax));
  out[3] = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(acc3, zero, vlmax));
}

inline void bf16_store_col_m2_bf16(
    uint16_t* dst,
    vfloat32m2_t acc,
    float alpha,
    float beta,
    size_t vl) {
  if (alpha != 1.0f) {
    acc = __riscv_vfmul_vf_f32m2(acc, alpha, vl);
  }
  if (beta != 0.0f) {
    vfloat32m2_t vc = bf16_load_widen_m2(dst, vl);
    acc = __riscv_vfmacc_vf_f32m2(acc, beta, vc, vl);
  }
  // Round-to-nearest-even float32 -> bfloat16 with NaN quietening (matches c10::BFloat16).
  vbool16_t is_nan = __riscv_vmfne_vv_f32m2_b16(acc, acc, vl);
  vuint32m2_t bits = __riscv_vreinterpret_v_f32m2_u32m2(acc);
  vuint32m2_t lsb = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(bits, 16, vl), 1u, vl);
  vuint32m2_t rounded = __riscv_vadd_vv_u32m2(bits, __riscv_vadd_vx_u32m2(lsb, 0x7fffu, vl), vl);
  vuint16m1_t out = __riscv_vnsrl_wx_u16m1(rounded, 16, vl);
  out = __riscv_vmerge_vxm_u16m1(out, 0x7fc0u, is_nan, vl);
  __riscv_vse16_v_u16m1(dst, out, vl);
}

inline void bf16_store_col_m2_f32(
    float* dst,
    vfloat32m2_t acc,
    float alpha,
    float beta,
    size_t vl) {
  if (alpha != 1.0f) {
    acc = __riscv_vfmul_vf_f32m2(acc, alpha, vl);
  }
  if (beta != 0.0f) {
    vfloat32m2_t vc = __riscv_vle32_v_f32m2(dst, vl);
    acc = __riscv_vfmacc_vf_f32m2(acc, beta, vc, vl);
  }
  __riscv_vse32_v_f32m2(dst, acc, vl);
}

inline void bf16_pack_b_f32(
    bool transb,
    int64_t nr,
    int64_t kc,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    int64_t l0,
    float* b_pack) {
  if (!transb) {
    if (nr == kGemmNr) {
      for (int64_t l = 0; l < kc; ++l) {
        float* dst = b_pack + l * kGemmNr;
        const int64_t row = l0 + l;
        dst[0] = bf16_bits_to_f32(b_u16[(j0 + 0) * ldb + row]);
        dst[1] = bf16_bits_to_f32(b_u16[(j0 + 1) * ldb + row]);
        dst[2] = bf16_bits_to_f32(b_u16[(j0 + 2) * ldb + row]);
        dst[3] = bf16_bits_to_f32(b_u16[(j0 + 3) * ldb + row]);
        dst[4] = bf16_bits_to_f32(b_u16[(j0 + 4) * ldb + row]);
        dst[5] = bf16_bits_to_f32(b_u16[(j0 + 5) * ldb + row]);
        dst[6] = bf16_bits_to_f32(b_u16[(j0 + 6) * ldb + row]);
        dst[7] = bf16_bits_to_f32(b_u16[(j0 + 7) * ldb + row]);
      }
    } else {
      for (int64_t l = 0; l < kc; ++l) {
        float* dst = b_pack + l * nr;
        const int64_t row = l0 + l;
        for (int64_t jj = 0; jj < nr; ++jj) {
          dst[jj] = bf16_bits_to_f32(b_u16[(j0 + jj) * ldb + row]);
        }
      }
    }
  } else {
    for (int64_t l = 0; l < kc; ++l) {
      const uint16_t* src = b_u16 + (l0 + l) * ldb + j0;
      float* dst = b_pack + l * nr;
      for (int64_t jj = 0; jj < nr; ++jj) {
        dst[jj] = bf16_bits_to_f32(src[jj]);
      }
    }
  }
}

inline void bf16_panel_m2x8_rvv(
    bool transa,
    bool transb,
    size_t vl,
    int64_t k,
    float alpha,
    float beta,
    const uint16_t* a_u16,
    int64_t lda,
    int64_t i0,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    uint16_t* a_pack,
    uint16_t* c_bf16,
    float* c_f32,
    int64_t ldc) {
  float b_pack[kGemmKc * kGemmNr];

  vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c4 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c5 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t c7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

  for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
    const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
    const uint16_t* ap = nullptr;
    int64_t a_stride = 0;
    if (!transa) {
      ap = a_u16 + l0 * lda + i0;
      a_stride = lda;
    } else {
      pack_a_trans_u16(vl, kc, a_u16, lda, i0, l0, a_pack);
      ap = a_pack;
      a_stride = static_cast<int64_t>(vl);
    }
    bf16_pack_b_f32(transb, kGemmNr, kc, b_u16, ldb, j0, l0, b_pack);

    const float* bp = b_pack;
    for (int64_t l = 0; l < kc; ++l) {
      vfloat32m2_t va = bf16_load_widen_m2(ap, vl);
      c0 = __riscv_vfmacc_vf_f32m2(c0, bp[0], va, vl);
      c1 = __riscv_vfmacc_vf_f32m2(c1, bp[1], va, vl);
      c2 = __riscv_vfmacc_vf_f32m2(c2, bp[2], va, vl);
      c3 = __riscv_vfmacc_vf_f32m2(c3, bp[3], va, vl);
      c4 = __riscv_vfmacc_vf_f32m2(c4, bp[4], va, vl);
      c5 = __riscv_vfmacc_vf_f32m2(c5, bp[5], va, vl);
      c6 = __riscv_vfmacc_vf_f32m2(c6, bp[6], va, vl);
      c7 = __riscv_vfmacc_vf_f32m2(c7, bp[7], va, vl);
      ap += a_stride;
      bp += kGemmNr;
    }
  }

  if (c_bf16 != nullptr) {
    uint16_t* dst = c_bf16 + j0 * ldc + i0;
    bf16_store_col_m2_bf16(dst + 0 * ldc, c0, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 1 * ldc, c1, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 2 * ldc, c2, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 3 * ldc, c3, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 4 * ldc, c4, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 5 * ldc, c5, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 6 * ldc, c6, alpha, beta, vl);
    bf16_store_col_m2_bf16(dst + 7 * ldc, c7, alpha, beta, vl);
  } else {
    float* dst = c_f32 + j0 * ldc + i0;
    bf16_store_col_m2_f32(dst + 0 * ldc, c0, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 1 * ldc, c1, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 2 * ldc, c2, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 3 * ldc, c3, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 4 * ldc, c4, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 5 * ldc, c5, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 6 * ldc, c6, alpha, beta, vl);
    bf16_store_col_m2_f32(dst + 7 * ldc, c7, alpha, beta, vl);
  }
}

inline void bf16_panel_m2_tail_rvv(
    bool transa,
    bool transb,
    size_t vl,
    int64_t nr,
    int64_t k,
    float alpha,
    float beta,
    const uint16_t* a_u16,
    int64_t lda,
    int64_t i0,
    const uint16_t* b_u16,
    int64_t ldb,
    int64_t j0,
    uint16_t* a_pack,
    uint16_t* c_bf16,
    float* c_f32,
    int64_t ldc) {
  float b_pack[kGemmKc];

  for (int64_t jj = 0; jj < nr; ++jj) {
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
      const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
      const uint16_t* ap = nullptr;
      int64_t a_stride = 0;
      if (!transa) {
        ap = a_u16 + l0 * lda + i0;
        a_stride = lda;
      } else {
        pack_a_trans_u16(vl, kc, a_u16, lda, i0, l0, a_pack);
        ap = a_pack;
        a_stride = static_cast<int64_t>(vl);
      }
      bf16_pack_b_f32(transb, 1, kc, b_u16, ldb, j0 + jj, l0, b_pack);
      for (int64_t l = 0; l < kc; ++l) {
        vfloat32m2_t va = bf16_load_widen_m2(ap, vl);
        acc = __riscv_vfmacc_vf_f32m2(acc, b_pack[l], va, vl);
        ap += a_stride;
      }
    }
    if (c_bf16 != nullptr) {
      bf16_store_col_m2_bf16(c_bf16 + (j0 + jj) * ldc + i0, acc, alpha, beta, vl);
    } else {
      bf16_store_col_m2_f32(c_f32 + (j0 + jj) * ldc + i0, acc, alpha, beta, vl);
    }
  }
}

// ---------------- FP32 (RVV 1.0) GEMM and GEMV leaf kernels ----------------

inline void pack_a_trans_f32(
    size_t vl,
    int64_t kc,
    const float* a,
    int64_t lda,
    int64_t i0,
    int64_t l0,
    float* a_pack) {
  for (size_t ii = 0; ii < vl; ++ii) {
    const float* src = a + (i0 + static_cast<int64_t>(ii)) * lda + l0;
    float* dst = a_pack + static_cast<int64_t>(ii);
    for (int64_t l = 0; l < kc; ++l) {
      dst[l * static_cast<int64_t>(vl)] = src[l];
    }
  }
}

inline void f32_pack_b(
    bool transb,
    int64_t nr,
    int64_t kc,
    const float* b,
    int64_t ldb,
    int64_t j0,
    int64_t l0,
    float* b_pack) {
  if (!transb) {
    for (int64_t l = 0; l < kc; ++l) {
      for (int64_t jj = 0; jj < nr; ++jj) {
        b_pack[l * nr + jj] = b[(j0 + jj) * ldb + (l0 + l)];
      }
    }
  } else {
    for (int64_t l = 0; l < kc; ++l) {
      const float* src = b + (l0 + l) * ldb + j0;
      float* dst = b_pack + l * nr;
      for (int64_t jj = 0; jj < nr; ++jj) {
        dst[jj] = src[jj];
      }
    }
  }
}

inline void f32_store_col_m2(
    float* dst,
    vfloat32m2_t acc,
    float alpha,
    float beta,
    size_t vl) {
  vfloat32m2_t res = __riscv_vfmul_vf_f32m2(acc, alpha, vl);
  if (beta != 0.0f) {
    vfloat32m2_t old_c = __riscv_vle32_v_f32m2(dst, vl);
    res = __riscv_vfmacc_vf_f32m2(res, beta, old_c, vl);
  }
  __riscv_vse32_v_f32m2(dst, res, vl);
}

inline void f32_panel_m2x8_rvv(
    bool transa,
    bool transb,
    size_t vl,
    int64_t k,
    float alpha,
    float beta,
    const float* a,
    int64_t lda,
    int64_t i0,
    const float* b,
    int64_t ldb,
    int64_t j0,
    float* a_pack,
    float* c,
    int64_t ldc) {
  vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc4 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc5 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
  vfloat32m2_t acc7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

  float b_pack[kGemmKc * kGemmNr];

  for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
    const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
    const float* ap = nullptr;
    int64_t a_stride = 0;
    if (!transa) {
      ap = a + l0 * lda + i0;
      a_stride = lda;
    } else {
      pack_a_trans_f32(vl, kc, a, lda, i0, l0, a_pack);
      ap = a_pack;
      a_stride = static_cast<int64_t>(vl);
    }
    f32_pack_b(transb, kGemmNr, kc, b, ldb, j0, l0, b_pack);

    const float* bp = b_pack;
    for (int64_t l = 0; l < kc; ++l) {
      vfloat32m2_t va = __riscv_vle32_v_f32m2(ap, vl);
      acc0 = __riscv_vfmacc_vf_f32m2(acc0, bp[0], va, vl);
      acc1 = __riscv_vfmacc_vf_f32m2(acc1, bp[1], va, vl);
      acc2 = __riscv_vfmacc_vf_f32m2(acc2, bp[2], va, vl);
      acc3 = __riscv_vfmacc_vf_f32m2(acc3, bp[3], va, vl);
      acc4 = __riscv_vfmacc_vf_f32m2(acc4, bp[4], va, vl);
      acc5 = __riscv_vfmacc_vf_f32m2(acc5, bp[5], va, vl);
      acc6 = __riscv_vfmacc_vf_f32m2(acc6, bp[6], va, vl);
      acc7 = __riscv_vfmacc_vf_f32m2(acc7, bp[7], va, vl);
      ap += a_stride;
      bp += kGemmNr;
    }
  }

  f32_store_col_m2(c + (j0 + 0) * ldc + i0, acc0, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 1) * ldc + i0, acc1, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 2) * ldc + i0, acc2, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 3) * ldc + i0, acc3, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 4) * ldc + i0, acc4, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 5) * ldc + i0, acc5, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 6) * ldc + i0, acc6, alpha, beta, vl);
  f32_store_col_m2(c + (j0 + 7) * ldc + i0, acc7, alpha, beta, vl);
}

inline void f32_panel_m2_tail_rvv(
    bool transa,
    bool transb,
    size_t vl,
    int64_t nr,
    int64_t k,
    float alpha,
    float beta,
    const float* a,
    int64_t lda,
    int64_t i0,
    const float* b,
    int64_t ldb,
    int64_t j0,
    float* a_pack,
    float* c,
    int64_t ldc) {
  float b_pack[kGemmKc];
  for (int64_t jj = 0; jj < nr; ++jj) {
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    for (int64_t l0 = 0; l0 < k; l0 += kGemmKc) {
      const int64_t kc = (k - l0 < kGemmKc) ? (k - l0) : kGemmKc;
      const float* ap = nullptr;
      int64_t a_stride = 0;
      if (!transa) {
        ap = a + l0 * lda + i0;
        a_stride = lda;
      } else {
        pack_a_trans_f32(vl, kc, a, lda, i0, l0, a_pack);
        ap = a_pack;
        a_stride = static_cast<int64_t>(vl);
      }
      f32_pack_b(transb, 1, kc, b, ldb, j0 + jj, l0, b_pack);
      for (int64_t l = 0; l < kc; ++l) {
        vfloat32m2_t va = __riscv_vle32_v_f32m2(ap, vl);
        acc = __riscv_vfmacc_vf_f32m2(acc, b_pack[l], va, vl);
        ap += a_stride;
      }
    }
    f32_store_col_m2(c + (j0 + jj) * ldc + i0, acc, alpha, beta, vl);
  }
}

// 4-row unrolled FP32 dot product for GEMV (n == 1, transa == Transpose)
inline void f32_dot4_rvv(
    const float* x,
    const float* a0,
    const float* a1,
    const float* a2,
    const float* a3,
    int64_t len,
    float out[4]) {
  if (len <= 0) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  vfloat32m4_t acc3 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e32m4(len - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
    acc0 = __riscv_vfmacc_vv_f32m4_tu(acc0, vx, __riscv_vle32_v_f32m4(a0 + i, vl), vl);
    acc1 = __riscv_vfmacc_vv_f32m4_tu(acc1, vx, __riscv_vle32_v_f32m4(a1 + i, vl), vl);
    acc2 = __riscv_vfmacc_vv_f32m4_tu(acc2, vx, __riscv_vle32_v_f32m4(a2 + i, vl), vl);
    acc3 = __riscv_vfmacc_vv_f32m4_tu(acc3, vx, __riscv_vle32_v_f32m4(a3 + i, vl), vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  out[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc0, vzero, vlmax));
  out[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc1, vzero, vlmax));
  out[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc2, vzero, vlmax));
  out[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc3, vzero, vlmax));
}

inline float f32_dot_rvv(const float* a, const float* b, int64_t len) {
  if (len <= 0) {
    return 0.0f;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int64_t i = 0; i < len;) {
    const size_t vl = __riscv_vsetvl_e32m4(len - i);
    acc = __riscv_vfmacc_vv_f32m4_tu(
        acc, __riscv_vle32_v_f32m4(a + i, vl), __riscv_vle32_v_f32m4(b + i, vl), vl);
    i += static_cast<int64_t>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, vzero, vlmax));
}

} // namespace at::native::rvv_gemm

#endif // defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
