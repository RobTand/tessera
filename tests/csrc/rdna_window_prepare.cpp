#include "rdna_window_prepare.cuh"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

PYBIND11_MODULE(rdna_window_host, m) {
    using namespace tessera::rdna::window;
    pybind11::class_<Prepared>(m, "Prepared", pybind11::module_local())
        .def("tensors", &Prepared::tensors).def_property_readonly("table", &Prepared::shared_table);
    m.def("prepare", &prepare_planes<0>);
}
