// xaglab GF(2) bit-packed dense linear algebra core (C++17).
//
// Dense bit-packed matrices over GF(2) with uint64 words, incremental row
// insertion into row-echelon form, rank, solve, nullspace, and full-state
// checkpoint/rollback so a search move can be applied and reverted cheaply.
//
// All vectors are indexed by logical columns 0..ncols-1 (e.g. addresses) and
// packed into nwords = ceil(ncols/64) uint64 words, little-endian bit order
// (column c -> word c>>6, bit c&63).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

static inline int nwords_for(int ncols) {
  return (ncols + 63) / 64;
}

class GF2Elim {
public:
  int ncols;
  int nwords;
  int rank_ = 0;

  std::vector<uint64_t> basis;   // basis[prow * nwords + w]
  std::vector<int> pivot;        // pivot[prow] = column
  std::vector<int> col_row;      // col_row[c] = prow with pivot at c, or -1
  // undo log: (column, previous col_row[column]) for rollback
  std::vector<std::pair<int,int>> undo_log;

  struct Checkpoint {
    int basis_words;
    int pivot_size;
    int rank;
    int log_size;
  };

  explicit GF2Elim(int ncols_)
      : ncols(ncols_), nwords(nwords_for(ncols_)), col_row(ncols, -1) {}

  GF2Elim(const GF2Elim&) = default;
  GF2Elim& operator=(const GF2Elim&) = default;
  GF2Elim(GF2Elim&&) = default;
  GF2Elim& operator=(GF2Elim&&) = default;

  int rank() const { return rank_; }

  GF2Elim copy() const { return *this; }

  // Snapshot the current state; returns an opaque cookie for rollback.
  Checkpoint checkpoint() const {
    return {rank_ * nwords, (int)pivot.size(), rank_, (int)undo_log.size()};
  }

  // Revert to a previously taken checkpoint.  Undoes all inserts after the
  // checkpoint in O(undone inserts) without copying the basis.
  void rollback(const Checkpoint& cp) {
    while ((int)undo_log.size() > cp.log_size) {
      auto [col, old] = undo_log.back();
      undo_log.pop_back();
      col_row[col] = old;
    }
    basis.resize(cp.basis_words);
    pivot.resize(cp.pivot_size);
    rank_ = cp.rank;
  }

  void load(const GF2Elim& other) {
    ncols = other.ncols;
    nwords = other.nwords;
    rank_ = other.rank_;
    basis = other.basis;
    pivot = other.pivot;
    col_row = other.col_row;
  }

  // Insert packed row (nwords). Optional mask (nwords); empty mask = no mask.
  // Returns true iff the row increased the rank.
  // Elimination proceeds highest-set-bit first (standard GF(2) echelon).
  bool insert(const std::vector<uint64_t>& row,
              const std::vector<uint64_t>* mask = nullptr) {
    if ((int)row.size() < nwords) throw std::invalid_argument("row too short");
    std::vector<uint64_t> tmp(nwords, 0);
    if (mask && !mask->empty()) {
      if ((int)mask->size() < nwords) throw std::invalid_argument("mask too short");
      for (int w = 0; w < nwords; ++w) tmp[w] = row[w] & (*mask)[w];
    } else {
      for (int w = 0; w < nwords; ++w) tmp[w] = row[w];
    }
    // highest-set-bit first elimination
    for (;;) {
      // find highest set column in tmp
      int c = -1;
      for (int w = nwords - 1; w >= 0; --w) {
        uint64_t v = tmp[w];
        if (!v) continue;
        c = (w * 64) + (63 - __builtin_clzll(v));
        break;
      }
      if (c < 0) return false; // reduced to zero: dependent
      int prow = col_row[c];
      if (prow >= 0) {
        const uint64_t* br = &basis[prow * nwords];
        for (int w2 = 0; w2 < nwords; ++w2) tmp[w2] ^= br[w2];
      } else {
        undo_log.push_back({c, col_row[c]});
        col_row[c] = rank_;
        pivot.push_back(c);
        basis.resize((rank_ + 1) * nwords);
        uint64_t* dst = &basis[rank_ * nwords];
        for (int w2 = 0; w2 < nwords; ++w2) dst[w2] = tmp[w2];
        ++rank_;
        return true;
      }
    }
  }

  // Insert row given as sorted column indices.
  bool insert_cols(const std::vector<int>& cols,
                   const std::vector<uint64_t>* mask = nullptr) {
    std::vector<uint64_t> row(nwords, 0);
    for (int c : cols) {
      if (c < 0 || c >= ncols) throw std::out_of_range("column out of range");
      int w = c >> 6, b = c & 63;
      row[w] |= (1ULL << b);
    }
    return insert(row, mask);
  }

  bool dependent(const std::vector<uint64_t>& row,
                 const std::vector<uint64_t>* mask = nullptr) {
    return !insert(row, mask);
  }

  std::vector<int> solve_basis(const std::vector<uint64_t>& y) const {
    std::vector<uint64_t> tmp(nwords);
    for (int w = 0; w < nwords; ++w) tmp[w] = y[w];
    std::vector<int> coeff(rank_, 0);
    for (int prow = rank_ - 1; prow >= 0; --prow) {
      int c = pivot[prow];
      int w = c >> 6, b = c & 63;
      if (!((tmp[w] >> b) & 1ULL)) continue;
      coeff[prow] = 1;
      const uint64_t* br = &basis[prow * nwords];
      for (int w2 = 0; w2 < nwords; ++w2) tmp[w2] ^= br[w2];
    }
    for (int w = 0; w < nwords; ++w) if (tmp[w]) return {};
    return coeff;
  }

  std::vector<std::vector<uint64_t>> nullspace() const {
    std::vector<std::vector<uint64_t>> out;
    std::vector<char> is_pivot(ncols, 0);
    for (int c : pivot) is_pivot[c] = 1;
    for (int c = 0; c < ncols; ++c) {
      if (is_pivot[c]) continue;
      std::vector<uint64_t> v(nwords, 0);
      int w = c >> 6, b = c & 63;
      v[w] |= (1ULL << b);
      for (int prow = 0; prow < rank_; ++prow) {
        int pc = pivot[prow];
        int pw = pc >> 6, pb = pc & 63;
        const uint64_t* br = &basis[prow * nwords];
        if ((br[w] >> b) & 1ULL) v[pw] |= (1ULL << pb);
      }
      out.push_back(std::move(v));
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// Deficit: D = rank([B;P;T]) - rank([B;P]), care-mask aware.
// ---------------------------------------------------------------------------

struct DeficitResult {
  int D;
  int rank_BP;
  int rank_BPT;
};

DeficitResult compute_deficit(int ncols,
                              const std::vector<std::vector<int>>& B_rows,
                              const std::vector<std::vector<int>>& P_rows,
                              const std::vector<std::vector<int>>& T_rows,
                              const std::vector<int>& care_cols) {
  int nw = nwords_for(ncols);
  GF2Elim elim(ncols);
  std::vector<uint64_t> care;
  bool have_care = !care_cols.empty();
  if (have_care) {
    care.assign(nw, 0);
    for (int c : care_cols) {
      if (c < 0 || c >= ncols) throw std::out_of_range("care column out of range");
      care[c >> 6] |= (1ULL << (c & 63));
    }
  }
  const std::vector<uint64_t>* cmask = have_care ? &care : nullptr;
  for (auto& r : B_rows) elim.insert_cols(r, cmask);
  GF2Elim snap_B = elim.copy();
  int rank_B = elim.rank();
  for (auto& r : P_rows) elim.insert_cols(r, cmask);
  int rank_BP = elim.rank();
  GF2Elim snap_BP = elim.copy();
  for (auto& r : T_rows) elim.insert_cols(r, cmask);
  int rank_BPT = elim.rank();
  (void)snap_B; (void)snap_BP; (void)rank_B;
  return {rank_BPT - rank_BP, rank_BP, rank_BPT};
}

// ---------------------------------------------------------------------------
// solve_outputs: solve [A | P] x = t for each target t, restricted to cared
// columns. Returns per-target (list of original column indices used, solvable).
// Each basis row carries an expression (XOR of original columns) so the
// returned coefficients are over the original columns.
// ---------------------------------------------------------------------------

struct BasisRow {
  std::vector<uint64_t> data;  // nwords
  std::vector<uint64_t> expr;  // nwords, XOR of original columns
  int orig_col;
  int pindex;
};

std::vector<std::pair<std::vector<int>, bool>> solve_outputs(
    int ncols,
    const std::vector<std::vector<int>>& A_cols,
    const std::vector<std::vector<int>>& P_cols,
    const std::vector<std::vector<int>>& targets,
    const std::vector<int>& care_cols) {

  int nw = nwords_for(ncols);
  std::vector<uint64_t> care;
  bool have_care = !care_cols.empty();
  if (have_care) {
    care.assign(nw, 0);
    for (int c : care_cols) {
      if (c < 0 || c >= ncols) throw std::out_of_range("care column out of range");
      care[c >> 6] |= (1ULL << (c & 63));
    }
  }
  const std::vector<uint64_t>* cmask = have_care ? &care : nullptr;

  auto pack = [&](const std::vector<int>& cols) {
    std::vector<uint64_t> data(nw, 0), expr(nw, 0);
    for (int c : cols) {
      int w = c >> 6, b = c & 63;
      data[w] |= (1ULL << b);
      expr[w] |= (1ULL << b);
    }
    if (cmask) for (int w2 = 0; w2 < nw; ++w2) {
      data[w2] &= (*cmask)[w2];
      expr[w2] &= (*cmask)[w2];
    }
    return std::make_pair(std::move(data), std::move(expr));
  };

  std::vector<BasisRow> rows;
  std::vector<int> col_row(ncols, -1);

  auto insert_basis = [&](const std::vector<int>& cols, int orig_col, int pindex) -> bool {
    auto [data, expr] = pack(cols);
    for (int c = 0; c < ncols; ++c) {
      int w = c >> 6, b = c & 63;
      if (!((data[w] >> b) & 1ULL)) continue;
      int prow = col_row[c];
      if (prow >= 0) {
        for (int w2 = 0; w2 < nw; ++w2) {
          data[w2] ^= rows[prow].data[w2];
          expr[w2] ^= rows[prow].expr[w2];
        }
      } else {
        col_row[c] = (int)rows.size();
        rows.push_back({std::move(data), std::move(expr), orig_col, pindex});
        return true;
      }
    }
    return false;
  };

  for (auto& r : A_cols) insert_basis(r, -2, -1);
  for (size_t i = 0; i < P_cols.size(); ++i) insert_basis(P_cols[i], -1, (int)i);

  std::vector<std::pair<std::vector<int>, bool>> results;
  results.reserve(targets.size());
  for (auto& t : targets) {
    auto [data, expr] = pack(t);
    std::vector<uint64_t> used_expr(nw, 0);
    bool ok = true;
    for (int c = 0; c < ncols && ok; ++c) {
      int w = c >> 6, b = c & 63;
      if (!((data[w] >> b) & 1ULL)) continue;
      int prow = col_row[c];
      if (prow < 0) { ok = false; break; }
      for (int w2 = 0; w2 < nw; ++w2) {
        data[w2] ^= rows[prow].data[w2];
        used_expr[w2] ^= rows[prow].expr[w2];
      }
    }
    if (!ok) { results.emplace_back(std::vector<int>{}, false); continue; }
    bool zero = true;
    for (int w2 = 0; w2 < nw; ++w2) if (data[w2]) { zero = false; break; }
    if (!zero) { results.emplace_back(std::vector<int>{}, false); continue; }
    std::vector<int> coeffs;
    for (int c = 0; c < ncols; ++c) {
      int w = c >> 6, b = c & 63;
      if ((used_expr[w] >> b) & 1ULL) coeffs.push_back(c);
    }
    results.emplace_back(std::move(coeffs), true);
  }
  return results;
}

PYBIND11_MODULE(_gf2_core, m) {
  m.doc() = "xaglab bit-packed GF(2) engine";
  py::class_<DeficitResult>(m, "DeficitResult")
    .def_readonly("D", &DeficitResult::D)
    .def_readonly("rank_BP", &DeficitResult::rank_BP)
    .def_readonly("rank_BPT", &DeficitResult::rank_BPT)
    .def("__repr__", [](const DeficitResult& r){
      return "DeficitResult(D=" + std::to_string(r.D) +
             ", rank_BP=" + std::to_string(r.rank_BP) +
             ", rank_BPT=" + std::to_string(r.rank_BPT) + ")";
    });
  py::class_<GF2Elim::Checkpoint>(m, "Checkpoint")
    .def_readonly("basis_words", &GF2Elim::Checkpoint::basis_words)
    .def_readonly("pivot_size", &GF2Elim::Checkpoint::pivot_size)
    .def_readonly("rank", &GF2Elim::Checkpoint::rank)
    .def_readonly("log_size", &GF2Elim::Checkpoint::log_size);

  py::class_<GF2Elim>(m, "GF2Elim")
    .def(py::init<int>())
    .def("rank", &GF2Elim::rank)
    .def("insert", &GF2Elim::insert_cols, py::arg("cols"), py::arg("mask")=std::vector<uint64_t>())
    .def("dependent", &GF2Elim::dependent, py::arg("row"), py::arg("mask")=std::vector<uint64_t>())
    .def("copy", &GF2Elim::copy)
    .def("load", &GF2Elim::load)
    .def("checkpoint", &GF2Elim::checkpoint)
    .def("rollback", &GF2Elim::rollback)
    .def("solve_basis", &GF2Elim::solve_basis)
    .def("nullspace", &GF2Elim::nullspace)
    .def_readonly("ncols", &GF2Elim::ncols)
    .def_readonly("nwords", &GF2Elim::nwords)
    ;
  m.def("compute_deficit", &compute_deficit,
        py::arg("ncols"), py::arg("B_rows"), py::arg("P_rows"), py::arg("T_rows"),
        py::arg("care_cols")=std::vector<int>(),
        "D = rank([B;P;T]) - rank([B;P]), care-mask aware.");
  m.def("solve_outputs", &solve_outputs,
        py::arg("ncols"), py::arg("A_cols"), py::arg("P_cols"), py::arg("targets"),
        py::arg("care_cols")=std::vector<int>(),
        "Solve [A|P] x = t for each target; returns (coeff columns, solvable).");
}
