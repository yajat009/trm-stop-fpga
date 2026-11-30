#pragma once
#include "delta_matvec.h"
#include "trm_config.h"
int top_delta_pe32(const trm::q8_t WT[trm::D][trm::CH_HID], const trm::q8_t x[trm::D],
                   ap_uint<8> thr, bool reset, trm::acc_t y_out[trm::CH_HID]);
int top_delta_pe64(const trm::q8_t WT[trm::D][trm::CH_HID], const trm::q8_t x[trm::D],
                   ap_uint<8> thr, bool reset, trm::acc_t y_out[trm::CH_HID]);
int top_delta_pe128(const trm::q8_t WT[trm::D][trm::CH_HID], const trm::q8_t x[trm::D],
                    ap_uint<8> thr, bool reset, trm::acc_t y_out[trm::CH_HID]);
void top_dense_pe64(const trm::q8_t W[trm::CH_HID][trm::D], const trm::q8_t x[trm::D],
                    trm::acc_t y[trm::CH_HID]);
void top_dense_pe128(const trm::q8_t W[trm::CH_HID][trm::D], const trm::q8_t x[trm::D],
                     trm::acc_t y[trm::CH_HID]);
