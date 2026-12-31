# Check RISC-V compiler availability for RVV 1.0 compile-time support.
if(CMAKE_SYSTEM_NAME MATCHES "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
  include(CheckCXXSourceCompiles)

  set(RVV_CODE "
    #include <riscv_vector.h>
    #if !defined(__riscv_v_intrinsic) || __riscv_v_intrinsic < 12000
    #error \"RVV 1.0 intrinsics (>= 0.12) required\"
    #endif
    int main() {
      size_t vl = __riscv_vsetvlmax_e32m1();
      vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(0.0f, vl);
      return __riscv_vfmv_f_s_f32m1_f32(v) == 0.0f ? 0 : 1;
    }
  ")

  set(RVV_ZVFH_CODE "
    #include <riscv_vector.h>
    #if !defined(__riscv_v_intrinsic) || __riscv_v_intrinsic < 12000
    #error \"RVV 1.0 intrinsics (>= 0.12) required\"
    #endif
    __attribute__((target(\"arch=+zvfh\")))
    static float probe_zvfh(const _Float16* a, const _Float16* b, size_t n) {
      size_t vlmax = __riscv_vsetvlmax_e32m4();
      vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
      size_t vl = __riscv_vsetvl_e16m2(n);
      vfloat16m2_t va = __riscv_vle16_v_f16m2(a, vl);
      vfloat16m2_t vb = __riscv_vle16_v_f16m2(b, vl);
      acc = __riscv_vfwmacc_vv_f32m4_tu(acc, va, vb, vl);
      vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
      return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
    }
    int main() {
      _Float16 a[4] = {};
      return probe_zvfh(a, a, 4) == 0.0f ? 0 : 1;
    }
  ")

  set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
  set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX_FLAGS_INIT} -march=rv64gcv")
  check_cxx_source_compiles("${RVV_CODE}" CXX_RVV_FOUND)
  if(CXX_RVV_FOUND)
    message(STATUS "RVV support detected.")
    check_cxx_source_compiles("${RVV_ZVFH_CODE}" CXX_RVV_ZVFH_FOUND)
    if(CXX_RVV_ZVFH_FOUND)
      message(STATUS "RVV Zvfh support detected.")
    else()
      message(STATUS "No RVV Zvfh support on this compiler.")
    endif()
  else()
    message(STATUS "No RVV support on this compiler.")
  endif()
  set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})

  mark_as_advanced(CXX_RVV_FOUND CXX_RVV_ZVFH_FOUND)
endif()
