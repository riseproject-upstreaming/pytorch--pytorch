#pragma once

#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

namespace at::native::rvv_conv {

// ---------------- Vectorized cadd for Unfold2d accumulate ----------------

inline void cadd_f32_rvv(
    float* z,
    const float* x,
    const float* y,
    int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
    vfloat32m4_t vy = __riscv_vle32_v_f32m4(y + i, vl);
    __riscv_vse32_v_f32m4(z + i, __riscv_vfadd_vv_f32m4(vx, vy, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void cadd_f64_rvv(
    double* z,
    const double* x,
    const double* y,
    int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e64m4(n - i);
    vfloat64m4_t vx = __riscv_vle64_v_f64m4(x + i, vl);
    vfloat64m4_t vy = __riscv_vle64_v_f64m4(y + i, vl);
    __riscv_vse64_v_f64m4(z + i, __riscv_vfadd_vv_f64m4(vx, vy, vl), vl);
    i += static_cast<int64_t>(vl);
  }
}

inline void cadd_bf16_rvv(
    uint16_t* z,
    const uint16_t* x,
    const uint16_t* y,
    int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vuint32m4_t xu = __riscv_vsll_vx_u32m4(__riscv_vwcvtu_x_x_v_u32m4(__riscv_vle16_v_u16m2(x + i, vl), vl), 16, vl);
    vuint32m4_t yu = __riscv_vsll_vx_u32m4(__riscv_vwcvtu_x_x_v_u32m4(__riscv_vle16_v_u16m2(y + i, vl), vl), 16, vl);
    vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(
        __riscv_vreinterpret_v_u32m4_f32m4(xu),
        __riscv_vreinterpret_v_u32m4_f32m4(yu), vl);
    vuint32m4_t bits = __riscv_vreinterpret_v_f32m4_u32m4(sum);
    vbool8_t is_nan = __riscv_vmfne_vv_f32m4_b8(sum, sum, vl);
    vuint32m4_t lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits, 16, vl), 1u, vl);
    vuint32m4_t rounded = __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(bits, 0x7FFFu, vl), lsb, vl);
    vuint16m2_t out = __riscv_vnsrl_wx_u16m2(rounded, 16, vl);
    out = __riscv_vmerge_vvm_u16m2(out, __riscv_vmv_v_x_u16m2(0x7FC0u, vl), is_nan, vl);
    __riscv_vse16_v_u16m2(z + i, out, vl);
    i += static_cast<int64_t>(vl);
  }
}

#if defined(HAVE_RVV_ZVFH)
__attribute__((target("arch=+zvfh")))
inline void cadd_fp16_zvfh(
    uint16_t* z,
    const uint16_t* x,
    const uint16_t* y,
    int64_t n) {
  for (int64_t i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(x + i, vl)), vl);
    vfloat32m4_t vy = __riscv_vfwcvt_f_f_v_f32m4(
        __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vle16_v_u16m2(y + i, vl)), vl);
    vfloat16m2_t out = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfadd_vv_f32m4(vx, vy, vl), vl);
    __riscv_vse16_v_u16m2(z + i, __riscv_vreinterpret_v_f16m2_u16m2(out), vl);
    i += static_cast<int64_t>(vl);
  }
}
#endif

// ---------------- Direct general depthwise Conv2d (FP32, RVV 1.0) ----------------
// Computes one output channel (out_h x out_w) from one input channel (in_h x in_w)
// with arbitrary kH, kW, dH, dW, padH, padW, dilH, dilW, and optional bias.
// For dW == 1, uses 100% unit-stride vle32 + vfmacc_vf across output_width.

inline void depthwise_conv2d_plane_f32_rvv(
    const float* __restrict__ in_plane,
    const float* __restrict__ weight_plane,
    float bias_val,
    float* __restrict__ out_plane,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    int64_t kH,
    int64_t kW,
    int64_t dH,
    int64_t dW,
    int64_t padH,
    int64_t padW,
    int64_t dilH,
    int64_t dilW) {
  for (int64_t oy = 0; oy < out_h; ++oy) {
    float* out_row = out_plane + oy * out_w;
    // Initialize output row with bias
    for (int64_t ox = 0; ox < out_w;) {
      const size_t vl = __riscv_vsetvl_e32m4(out_w - ox);
      __riscv_vse32_v_f32m4(out_row + ox, __riscv_vfmv_v_f_f32m4(bias_val, vl), vl);
      ox += static_cast<int64_t>(vl);
    }

    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t iy = oy * dH - padH + kh * dilH;
      if (iy < 0 || iy >= in_h) {
        continue;
      }
      const float* in_row = in_plane + iy * in_w;
      const float* w_row = weight_plane + kh * kW;

      if (dW == 1) {
        for (int64_t kw = 0; kw < kW; ++kw) {
          const float w = w_row[kw];
          const int64_t x_shift = kw * dilW - padW;
          const int64_t ox_start = std::max<int64_t>(0, -x_shift);
          const int64_t ox_end = std::min<int64_t>(out_w, in_w - x_shift);
          if (ox_start >= ox_end) {
            continue;
          }
          const float* src = in_row + ox_start + x_shift;
          float* dst = out_row + ox_start;
          const int64_t len = ox_end - ox_start;
          for (int64_t x = 0; x < len;) {
            const size_t vl = __riscv_vsetvl_e32m4(len - x);
            vfloat32m4_t vacc = __riscv_vle32_v_f32m4(dst + x, vl);
            vfloat32m4_t vin = __riscv_vle32_v_f32m4(src + x, vl);
            __riscv_vse32_v_f32m4(dst + x, __riscv_vfmacc_vf_f32m4(vacc, w, vin, vl), vl);
            x += static_cast<int64_t>(vl);
          }
        }
      } else {
        for (int64_t kw = 0; kw < kW; ++kw) {
          const float w = w_row[kw];
          const int64_t x_base = kw * dilW - padW;
          for (int64_t ox = 0; ox < out_w; ++ox) {
            const int64_t ix = ox * dW + x_base;
            if (ix >= 0 && ix < in_w) {
              out_row[ox] += in_row[ix] * w;
            }
          }
        }
      }
    }
  }
}

// ---------------- Direct 3x3 Conv2d (FP32, stride=1, pad=1, RVV 1.0) ----------------
// Computes one output channel (out_h x out_w) accumulating across C_in input channels,
// vectorizing across out_w with e32m4 unit-stride loads.
inline void direct_conv2d_3x3_s1p1_oc_f32_rvv(
    const float* __restrict__ in_data,
    const float* __restrict__ w_oc,
    float bias_val,
    float* __restrict__ out_plane,
    int64_t C_in,
    int64_t H,
    int64_t W) {
  const int64_t HW = H * W;
  for (int64_t i = 0; i < HW;) {
    const size_t vl = __riscv_vsetvl_e32m4(HW - i);
    __riscv_vse32_v_f32m4(out_plane + i, __riscv_vfmv_v_f_f32m4(bias_val, vl), vl);
    i += static_cast<int64_t>(vl);
  }
  for (int64_t ic = 0; ic < C_in; ++ic) {
    const float* in_plane = in_data + ic * HW;
    const float* w = w_oc + ic * 9;
    for (int64_t oy = 0; oy < H; ++oy) {
      float* out_row = out_plane + oy * W;
      for (int64_t kh = 0; kh < 3; ++kh) {
        const int64_t iy = oy - 1 + kh;
        if (iy < 0 || iy >= H) continue;
        const float* in_row = in_plane + iy * W;
        const float w0 = w[kh * 3 + 0];
        const float w1 = w[kh * 3 + 1];
        const float w2 = w[kh * 3 + 2];
        // kw = 0: ox in [1, W), ix = ox - 1
        for (int64_t ox = 1; ox < W;) {
          const size_t vl = __riscv_vsetvl_e32m4(W - ox);
          vfloat32m4_t acc = __riscv_vle32_v_f32m4(out_row + ox, vl);
          acc = __riscv_vfmacc_vf_f32m4(acc, w0, __riscv_vle32_v_f32m4(in_row + ox - 1, vl), vl);
          __riscv_vse32_v_f32m4(out_row + ox, acc, vl);
          ox += static_cast<int64_t>(vl);
        }
        // kw = 1: ox in [0, W), ix = ox
        for (int64_t ox = 0; ox < W;) {
          const size_t vl = __riscv_vsetvl_e32m4(W - ox);
          vfloat32m4_t acc = __riscv_vle32_v_f32m4(out_row + ox, vl);
          acc = __riscv_vfmacc_vf_f32m4(acc, w1, __riscv_vle32_v_f32m4(in_row + ox, vl), vl);
          __riscv_vse32_v_f32m4(out_row + ox, acc, vl);
          ox += static_cast<int64_t>(vl);
        }
        // kw = 2: ox in [0, W - 1), ix = ox + 1
        for (int64_t ox = 0; ox < W - 1;) {
          const size_t vl = __riscv_vsetvl_e32m4(W - 1 - ox);
          vfloat32m4_t acc = __riscv_vle32_v_f32m4(out_row + ox, vl);
          acc = __riscv_vfmacc_vf_f32m4(acc, w2, __riscv_vle32_v_f32m4(in_row + ox + 1, vl), vl);
          __riscv_vse32_v_f32m4(out_row + ox, acc, vl);
          ox += static_cast<int64_t>(vl);
        }
      }
    }
  }
}

} // namespace at::native::rvv_conv

#endif // defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
