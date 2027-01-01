// Generated from the validation decision by choose.py
#pragma once
#include "digit.hpp"
constexpr int model_bytes=5576;
constexpr char model_file[]="models/shrink_160_int.dat";
inline int digit(const Byte* image, const void* model) {
    return integer_digit<6,4,160>(image,model);
}
