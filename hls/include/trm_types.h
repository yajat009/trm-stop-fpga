#pragma once
#include <ap_int.h>
namespace trm {
typedef ap_int<8>   q8_t;    // weights and matmul inputs
typedef ap_int<16>  q16_t;   // states z, y and residual stream
typedef ap_int<32>  acc_t;   // matmul accumulators
typedef ap_int<32>  mult_t;  // requant multiplier (positive)
typedef ap_uint<6>  shift_t; // requant shift, 1..63
typedef ap_uint<4>  digit_t; // Sudoku digit, 0 = empty
}  // namespace trm
