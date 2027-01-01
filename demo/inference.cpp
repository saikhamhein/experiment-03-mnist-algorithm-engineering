// Compile the original predictors and their packed weights into one WebAssembly module.
#include "../primary.hpp"
#include "../neural.hpp"

alignas(16) static const Byte integer_weights[] = {
    #embed "../models/shrink_160_int.dat"
};
alignas(16) static const Byte cnn_weights[] = {
    #embed "../models/cnn.dat"
};
static_assert(sizeof integer_weights == model_bytes);
static_assert(sizeof cnn_weights == 57640);

extern "C" {
    alignas(16) Byte image[28 * 28];

    int shrink_160_int() { return digit(image, integer_weights); }
    int cnn() { return convolutional<2, 16>(image, cnn_weights); }
}
