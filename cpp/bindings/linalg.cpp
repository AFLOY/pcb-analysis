// ``electrical._pcbcore.linalg``: sparse factorisations the Python solvers use
// directly.  ``SymmetricLdlt`` is present only in a build linked against MUMPS
// (``-DPCB_NATIVE_MUMPS=ON``); ``linalg.mumps_version`` is ``None`` otherwise.
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "arrays.hpp"
#include "pcbcore/errors.hpp"
#include "pcbcore/linalg/gmres.hpp"

#ifdef PCB_HAVE_MUMPS
#include "pcbcore/linalg/symmetric_ldlt.hpp"
#endif

namespace pcbcore_bindings {

namespace py = pybind11;

#ifdef PCB_HAVE_MUMPS
namespace {

using pcbcore::linalg::SymmetricLdlt;
using pcbcore::linalg::SymmetricOrdering;
using Complex = std::complex<double>;

SymmetricOrdering parse_ordering(const std::string& name) {
    if (name == "auto") {
        return SymmetricOrdering::automatic;
    }
    if (name == "amd") {
        return SymmetricOrdering::amd;
    }
    if (name == "metis") {
        return SymmetricOrdering::metis;
    }
    if (name == "scotch") {
        return SymmetricOrdering::scotch;
    }
    throw pcbcore::InvalidInput("ordering must be 'auto', 'amd', 'metis' or 'scotch'");
}

std::unique_ptr<SymmetricLdlt> make_ldlt(const std::int64_t size, const Input<std::int64_t>& row_start,
                                         const Input<std::int64_t>& column, const std::string& ordering,
                                         const int threads, const py::dict& controls) {
    if (row_start.ndim() != 1 || row_start.size() != size + 1 || column.ndim() != 1) {
        throw pcbcore::InvalidInput("row_start must have size + 1 entries and column must be 1-D");
    }
    if (column.size() != row_start.data()[size]) {
        throw pcbcore::InvalidInput("column must have row_start[-1] entries");
    }
    const SymmetricOrdering parsed = parse_ordering(ordering);
    std::vector<std::pair<int, int>> settings;
    for (const auto& item : controls) {
        settings.emplace_back(item.first.cast<int>(), item.second.cast<int>());
    }
    py::gil_scoped_release release;
    return std::make_unique<SymmetricLdlt>(size, row_start.data(), column.data(), parsed, threads, settings);
}

void factor_ldlt(SymmetricLdlt& ldlt, const Input<Complex>& values, const double pivot_threshold,
                 const int threads) {
    if (values.ndim() != 1 || values.size() != ldlt.nonzeros()) {
        throw pcbcore::InvalidInput("values must be 1-D with one entry per pattern entry");
    }
    py::gil_scoped_release release;
    ldlt.factor(values.data(), pivot_threshold, threads);
}

// Solves for a vector (n,) or a block (n, k); returns new arrays of the same shape.
py::array_t<Complex> solve_ldlt(SymmetricLdlt& ldlt, const py::array_t<Complex>& right_hand_sides,
                                const int threads) {
    const auto n = static_cast<py::ssize_t>(ldlt.size());
    if (right_hand_sides.ndim() == 1) {
        if (right_hand_sides.shape(0) != n) {
            throw pcbcore::InvalidInput("the right-hand side must have size() entries");
        }
        py::array_t<Complex> out(n);
        auto source = right_hand_sides.unchecked<1>();
        Complex* const target = out.mutable_data();
        for (py::ssize_t i = 0; i < n; ++i) {
            target[i] = source(i);
        }
        {
            py::gil_scoped_release release;
            ldlt.solve(target, 1, threads);
        }
        return out;
    }
    if (right_hand_sides.ndim() != 2 || right_hand_sides.shape(0) != n) {
        throw pcbcore::InvalidInput("right-hand sides must be (size(),) or (size(), k)");
    }
    const py::ssize_t columns = right_hand_sides.shape(1);
    // Column-major for MUMPS: an (n, k) array in Fortran order.
    py::array_t<Complex, py::array::f_style> out({n, columns});
    auto source = right_hand_sides.unchecked<2>();
    Complex* const target = out.mutable_data();
    for (py::ssize_t c = 0; c < columns; ++c) {
        for (py::ssize_t i = 0; i < n; ++i) {
            target[c * n + i] = source(i, c);
        }
    }
    {
        py::gil_scoped_release release;
        ldlt.solve(target, columns, threads);
    }
    return out;
}

}  // namespace
#endif

namespace {

using GmresComplex = std::complex<double>;

py::tuple py_arnoldi_orthogonalize(const py::array_t<GmresComplex, py::array::c_style | py::array::forcecast>& basis,
                                   const std::int64_t count,
                                   py::array_t<GmresComplex, py::array::c_style>& w,
                                   const int threads) {
    if (basis.ndim() != 2 || w.ndim() != 1) {
        throw pcbcore::InvalidInput("basis must be 2-D and w must be 1-D");
    }
    const auto n = static_cast<std::int64_t>(basis.shape(1));
    if (w.shape(0) != n) {
        throw pcbcore::InvalidInput("w length must match basis.shape[1]");
    }
    if (count < 0 || count > static_cast<std::int64_t>(basis.shape(0))) {
        throw pcbcore::InvalidInput("count must lie in [0, basis.shape[0]]");
    }
    if (!w.writeable()) {
        throw pcbcore::InvalidInput("w must be writeable");
    }
    py::array_t<GmresComplex> h_col(static_cast<py::ssize_t>(count));
    const GmresComplex* const v_ptr = basis.data();
    GmresComplex* const w_ptr = w.mutable_data();
    GmresComplex* const h_ptr = h_col.mutable_data();
    double h0 = 0.0;
    double h1 = 0.0;
    {
        py::gil_scoped_release release;
        pcbcore::linalg::arnoldi_orthogonalize_cgs2(v_ptr, count, n, w_ptr, h_ptr, h0, h1, threads);
    }
    return py::make_tuple(std::move(h_col), h0, h1);
}

void py_combine_basis(const py::array_t<GmresComplex, py::array::c_style | py::array::forcecast>& basis,
                      const py::array_t<GmresComplex, py::array::c_style | py::array::forcecast>& y,
                      py::array_t<GmresComplex, py::array::c_style>& x,
                      const int threads) {
    if (basis.ndim() != 2 || y.ndim() != 1 || x.ndim() != 1) {
        throw pcbcore::InvalidInput("basis must be 2-D and y, x must be 1-D");
    }
    const auto count = static_cast<std::int64_t>(y.shape(0));
    const auto n = static_cast<std::int64_t>(basis.shape(1));
    if (count > static_cast<std::int64_t>(basis.shape(0)) || x.shape(0) != n) {
        throw pcbcore::InvalidInput("basis, y and x shapes do not match");
    }
    if (!x.writeable()) {
        throw pcbcore::InvalidInput("x must be writeable");
    }
    const GmresComplex* const v_ptr = basis.data();
    const GmresComplex* const y_ptr = y.data();
    GmresComplex* const x_ptr = x.mutable_data();
    {
        py::gil_scoped_release release;
        pcbcore::linalg::combine_basis(v_ptr, count, n, y_ptr, x_ptr, threads);
    }
}

}  // namespace

void register_linalg(py::module_& m) {
    m.def("arnoldi_orthogonalize", &py_arnoldi_orthogonalize, py::arg("basis"), py::arg("count"), py::arg("w"),
          py::arg("threads") = 1,
          "Orthogonalize w in-place against basis[:count] via parallel DGKS CGS2, returning (h_col, h0, h1).");
    m.def("combine_basis", &py_combine_basis, py::arg("basis"), py::arg("y"), py::arg("x"), py::arg("threads") = 1,
          "Accumulate x += y @ basis[:len(y)] in parallel.");
#ifdef PCB_HAVE_MUMPS
    m.attr("mumps_version") = pcbcore::linalg::mumps_version();
    py::class_<SymmetricLdlt>(m, "SymmetricLdlt",
                              "LDL^T of a complex symmetric sparse matrix by MUMPS: the upper triangle's "
                              "pattern is analysed at construction, factor() takes its values")
        .def(py::init(&make_ldlt), py::arg("size"), py::arg("row_start"), py::arg("column"),
             py::arg("ordering") = "metis", py::arg("threads") = 1, py::arg("controls") = py::dict())
        .def("factor", &factor_ldlt, py::arg("values"), py::arg("pivot_threshold") = 0.01, py::arg("threads") = 1)
        .def("solve", &solve_ldlt, py::arg("right_hand_sides"), py::arg("threads") = 1)
        .def_property_readonly("size", &SymmetricLdlt::size)
        .def_property_readonly("nonzeros", &SymmetricLdlt::nonzeros)
        .def_property_readonly("factored", &SymmetricLdlt::factored)
        .def_property_readonly("factor_entries", &SymmetricLdlt::factor_entries)
        .def_property_readonly("analysis_seconds", &SymmetricLdlt::analysis_seconds)
        .def_property_readonly("factor_seconds", &SymmetricLdlt::factor_seconds)
        .def("info", &SymmetricLdlt::info, py::arg("k"), "MUMPS INFOG(k), one-based");
#else
    m.attr("mumps_version") = py::none();
#endif
}

}  // namespace pcbcore_bindings
