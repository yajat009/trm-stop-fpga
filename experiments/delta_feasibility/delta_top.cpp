// Feasibility probe tops: one 256 -> 768 delta matvec with its own state
// (last-sent inputs and output accumulators), at PE = 32 and PE = 64.
// reset = 1 clears the state, so the next call sends every input (dense cost).
#include "delta_top.h"

using namespace trm;

template <int PE>
int delta_layer(const q8_t WT[D][CH_HID], const q8_t x[D], ap_uint<8> thr, bool reset,
                acc_t y_out[CH_HID], q8_t last[D], acc_t y[CH_HID]) {
  index_t idx[D];
  delta_t dv[D];
  if (reset) {
  clr_in:
    for (int i = 0; i < D; ++i) last[i] = 0;
  clr_out:
    for (int o = 0; o < CH_HID; o += PE) {
#pragma HLS PIPELINE II = 1
      for (int p = 0; p < PE; ++p) y[o + p] = 0;
    }
  }
  int n = delta_encode<D>(x, last, thr, idx, dv);
  delta_matvec<D, CH_HID, PE>(WT, idx, dv, n, y);
copy:
  for (int o = 0; o < CH_HID; o += PE) {
#pragma HLS PIPELINE II = 1
    for (int p = 0; p < PE; ++p) y_out[o + p] = y[o + p];
  }
  return n;
}

int top_delta_pe32(const q8_t WT[D][CH_HID], const q8_t x[D], ap_uint<8> thr, bool reset,
                   acc_t y_out[CH_HID]) {
#pragma HLS ARRAY_RESHAPE variable = WT type = cyclic factor = 32 dim = 2
#pragma HLS ARRAY_PARTITION variable = y_out type = cyclic factor = 32
  static q8_t last[D];
  static acc_t y[CH_HID];
#pragma HLS ARRAY_PARTITION variable = y type = cyclic factor = 32
  return delta_layer<32>(WT, x, thr, reset, y_out, last, y);
}

int top_delta_pe64(const q8_t WT[D][CH_HID], const q8_t x[D], ap_uint<8> thr, bool reset,
                   acc_t y_out[CH_HID]) {
#pragma HLS ARRAY_RESHAPE variable = WT type = cyclic factor = 64 dim = 2
#pragma HLS ARRAY_PARTITION variable = y_out type = cyclic factor = 64
  static q8_t last[D];
  static acc_t y[CH_HID];
#pragma HLS ARRAY_PARTITION variable = y type = cyclic factor = 64
  return delta_layer<64>(WT, x, thr, reset, y_out, last, y);
}

int top_delta_pe128(const q8_t WT[D][CH_HID], const q8_t x[D], ap_uint<8> thr, bool reset,
                    acc_t y_out[CH_HID]) {
#pragma HLS ARRAY_RESHAPE variable = WT type = cyclic factor = 128 dim = 2
#pragma HLS ARRAY_PARTITION variable = y_out type = cyclic factor = 128
  static q8_t last[D];
  static acc_t y[CH_HID];
#pragma HLS ARRAY_PARTITION variable = y type = cyclic factor = 128
  return delta_layer<128>(WT, x, thr, reset, y_out, last, y);
}

// Dense baselines with the same interface style, for a same-area comparison.
#include "matvec.h"
template <int PE>
void dense_layer(const q8_t W[CH_HID][D], const q8_t x[D], acc_t y[CH_HID]) {
  matvec<D, CH_HID, PE>(W, x, y);
}
void top_dense_pe64(const q8_t W[CH_HID][D], const q8_t x[D], acc_t y[CH_HID]) {
#pragma HLS ARRAY_RESHAPE variable = W type = cyclic factor = 64 dim = 2
#pragma HLS ARRAY_PARTITION variable = x type = cyclic factor = 64
  dense_layer<64>(W, x, y);
}
void top_dense_pe128(const q8_t W[CH_HID][D], const q8_t x[D], acc_t y[CH_HID]) {
#pragma HLS ARRAY_RESHAPE variable = W type = cyclic factor = 128 dim = 2
#pragma HLS ARRAY_PARTITION variable = x type = cyclic factor = 128
  dense_layer<128>(W, x, y);
}
