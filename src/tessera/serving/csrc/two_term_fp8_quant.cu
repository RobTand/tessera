#include "two_term_fp8_quant.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("packed", &tessera_two_term_fp8_quant::packed);
}
