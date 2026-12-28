// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "Observable.h"

#include <cmath>
#include <stdexcept>

// -----------------------------------------------------------------------
// Output
// -----------------------------------------------------------------------

Output::Output(const std::string &filename, bool open_here) {
  if (!open_here) return;
  file_ = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (file_ < 0) {
    throw std::runtime_error("Output: cannot create " + filename);
  }
}

Output::~Output() {
  if (active()) H5Fclose(file_);
}

void Output::write_attribute(const std::string &name,
                             const std::string &value) {
  if (!active()) return;

  // A fixed-length string type of the value's size
  hid_t type = H5Tcopy(H5T_C_S1);
  H5Tset_size(type, value.size() > 0 ? value.size() : 1);
  H5Tset_strpad(type, H5T_STR_NULLTERM);
  hid_t space = H5Screate(H5S_SCALAR);

  // Replace an existing attribute of that name
  if (H5Aexists(file_, name.c_str()) > 0) {
    H5Adelete(file_, name.c_str());
  }
  hid_t attr =
      H5Acreate2(file_, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr, type, value.c_str());

  H5Aclose(attr);
  H5Sclose(space);
  H5Tclose(type);
}

// -----------------------------------------------------------------------
// FieldBins: hybrid exact/log bin edges (pure geometry, no FFT needed)
// -----------------------------------------------------------------------

FieldBins::FieldBins(const ModelA &model) {
  const PetscInt N = model.data.NX;
  const double kf = 2.0 * M_PI / model.data.LX;
  const double a_lat = model.data.LX / N;
  const double kNyq = M_PI / a_lat;
  const double ratio = pow(10.0, 1.0 / 20.0); // 20 bins per decade

  // Exact part: one bin per lattice shell |n|^2 = 1..10 (7 is not a sum of
  // three squares). Since |n|^2 is an integer, the edge sqrt(|n|^2 + 0.5)*kf
  // lies strictly between neighbouring shells. The first edge 0.5*kf
  // excludes k = 0.
  const int exact_n2[] = {1, 2, 3, 4, 5, 6, 8, 9, 10};
  edges.push_back(0.5 * kf);
  for (int n2 : exact_n2) edges.push_back(sqrt(n2 + 0.5) * kf);

  // Log part: multiply by ratio until kNyq
  double edge = edges.back() * ratio;
  while (edge < kNyq) {
    edges.push_back(edge);
    edge *= ratio;
  }
  edges.push_back(kNyq);

  // Merge the final bin if it is narrower than half a log step
  if (edges.size() >= 3) {
    const double last = edges[edges.size() - 1];
    const double prev = edges[edges.size() - 2];
    if (last / prev < sqrt(ratio)) edges.erase(edges.end() - 2);
  }
  nbins = static_cast<int>(edges.size()) - 1;

  // Bin table, mode count and mean |k| per bin (time-independent); the edges
  // above are kept for the output, the table uses the same edges in units of
  // kf (identical bins: tests/shellbins_check.cxx)
  table = ShellBinTable(static_cast<int>(N));
  if (table.nbins() != nbins) {
    throw std::runtime_error("FieldBins: ShellBinTable and the field bin "
                             "edges disagree on the number of bins");
  }
  table.shells(kf, Nshell, kbins);
}

// -----------------------------------------------------------------------
// MeasureContext
// -----------------------------------------------------------------------

MeasureContext::MeasureContext(ModelA *m)
    : model(m), N(m->data.NX), bins(*m) {
  if (m->data.NX != m->data.NY || m->data.NX != m->data.NZ) {
    throw std::runtime_error("Measurer: Nx, Ny and Nz must be equal");
  }

  // The half-spectrum weights (SpecBox::weight) assume an even N
  if (m->data.NX % 2 != 0) {
    throw std::runtime_error("Measurer: N must be even");
  }
}

Transform3D &MeasureContext::fft() {
  if (!fft_) {
    const auto backend = model->data.ahandler.fft_backend == "cufftmp"
                             ? Transform3D::Backend::CufftMp
                             : Transform3D::Backend::Gather;
    fft_ = std::make_unique<Transform3D>(model->domain, N, backend);
  }
  return *fft_;
}
