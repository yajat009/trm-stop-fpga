#pragma once
#include "delta_matvec.h"
#include "trm_config.h"
int top_delta_pe32(const trm::q8_t WT[trm::D][trm::CH_HID], const trm::q8_t x[trm::D],
                   ap_uint<8> thr, bool reset, trm::acc_t y_out[trm::CH_HID]);
int top_delta_pe64(const trm::q8_t WT[trm::D][trm::CH_HID], const trm::q8_t x[trm::D],
                   ap_uint<8> thr, bool reset, trm::acc_t y_out[trm::CH_HID]);
