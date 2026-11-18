// SwiGLU MLP: out = requant16(Wd * requant8(silu(requant8(Wg x)) * requant8(Wu x))).
// SiLU is a 256-entry int8 table indexed by the int8 gate value.
#pragma once
#include "matvec.h"
#include "requant.h"
namespace trm {

struct SwiGluQ {
  mult_t mg, mu, mh, md;
  shift_t sg, su, sh, sd;
};

template <int IN, int HID, int PE>
void swiglu(const q8_t x[IN], const q8_t Wg[HID][IN], const q8_t Wu[HID][IN],
            const q8_t Wd[IN][HID], const q8_t silu_lut[256], const SwiGluQ& q,
            q16_t out[IN]) {
  acc_t gate[HID], up[HID], down[IN];
  q8_t h[HID];
#pragma HLS ARRAY_PARTITION variable = h type = cyclic factor = PE
  matvec<IN, HID, PE>(Wg, x, gate);
  matvec<IN, HID, PE>(Wu, x, up);
act:
  for (int i = 0; i < HID; ++i) {
#pragma HLS PIPELINE II = 1
    q8_t g = requant<8>(gate[i], q.mg, q.sg);
    q8_t u = requant<8>(up[i], q.mu, q.su);
    acc_t s = silu_lut[(int)g + 128] * u;
    h[i] = requant<8>(s, q.mh, q.sh);
  }
  matvec<HID, IN, PE>(Wd, h, down);
outq:
  for (int i = 0; i < IN; ++i) {
#pragma HLS PIPELINE II = 1
    out[i] = requant<16>(down[i], q.md, q.sd);
  }
}

}  // namespace trm
