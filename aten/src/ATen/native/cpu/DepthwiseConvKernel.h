#pragma once

#include <ATen/native/DispatchStub.h>
#include <c10/util/ArrayRef.h>

/*
  Depthwise 3x3 Winograd convolution operator
*/

namespace at {
class Tensor;

namespace native {

using convolution_depthwise3x3_winograd_fn =
    Tensor (*)(const Tensor &, const Tensor &, const Tensor &, IntArrayRef, IntArrayRef, int64_t);

DECLARE_DISPATCH(convolution_depthwise3x3_winograd_fn, convolution_depthwise3x3_winograd_stub)

#if defined(HAVE_RVV_CPU_DEFINITION) && !defined(C10_MOBILE)
using convolution_depthwise_rvv_fn =
    Tensor (*)(const Tensor &, const Tensor &, const Tensor &, IntArrayRef, IntArrayRef, IntArrayRef, int64_t);
using convolution_direct_3x3_rvv_fn =
    Tensor (*)(const Tensor &, const Tensor &, const Tensor &);

DECLARE_DISPATCH(convolution_depthwise_rvv_fn, convolution_depthwise_rvv_stub)
DECLARE_DISPATCH(convolution_direct_3x3_rvv_fn, convolution_direct_3x3_rvv_stub)
#endif

}  // namespace native
}  // namespace at
