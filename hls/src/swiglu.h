// SwiGLU MLP with per-output-channel requant multipliers:
//   gate = requant8(Wg x, mg[], sg)   up = requant8(Wu x, mu[], su)
//   h    = requant8(LUT[gate + 128] * up, mh, sh)
//   out  = requant16(Wd h, md[], sd)
// Mirrors trm_int.swiglu. IN is the (padded) input width, OUT the output width.
#pragma once
#include "matvec.h"
#include "requant.h"
namespace trm {

struct SwiGluQ {
  mult_t mh;
  shift_t sg, su, sh, sd;
  mult_t m_in;      // int16 state -> int8 input
  shift_t s_in;
  ap_uint<4> rsh;   // residual sum is formed at s_state * 2^rsh
};

template <int IN, int OUT, int HID, int PE>
void swiglu(const q8_t x[IN], const q8_t Wg[HID][IN], const q8_t Wu[HID][IN],
            const q8_t Wd[OUT][HID], const q8_t lut[256], const mult_t mg[HID],
            const mult_t mu[HID], const mult_t md[OUT], const SwiGluQ& q, q16_t out[OUT]) {
  acc_t gate[HID], up[HID], down[OUT];
  q8_t h[HID];
#pragma HLS ARRAY_PARTITION variable = h type = cyclic factor = PE
  matvec<IN, HID, PE>(Wg, x, gate);
  matvec<IN, HID, PE>(Wu, x, up);
act:
  for (int i = 0; i < HID; ++i) {
#pragma HLS PIPELINE II = 1
    q8_t g = requant<8>(gate[i], mg[i], q.sg);
    q8_t u = requant<8>(up[i], mu[i], q.su);
    acc_t s = lut[(int)g + 128] * u;
    h[i] = requant<8>(s, q.mh, q.sh);
  }
  matvec<HID, OUT, PE>(Wd, h, down);
outq:
  for (int i = 0; i < OUT; ++i) {
#pragma HLS PIPELINE II = 1
    out[i] = requant<16>(down[i], md[i], q.sd);
  }
}

}  // namespace trm
