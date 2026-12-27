// Shared pieces of the 3D measurements: filling this rank's block of
// Transform3D from a field component (bare, or a charge contracted with the
// local spin), writing a block back into a component, binning spectra over a
// box of modes, the decay of a spectrum under the lattice diffusion, and the
// one reduce of per-bin partial sums onto rank 0. See MeasureKernels.h.

// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "MeasureKernels.h"
#include "O4Charges.h"
#include "O4AlgebraHelper.h"
#include <algorithm>
#include <cmath>
#include <initializer_list>

#ifdef SFGPU_KOKKOS
// GPU kernel: copy the field component c of the solution U into this rank's
// block q of Transform3D
static PetscErrorCode field_component_kokkos(DM da, Vec U, PetscInt c,
                                             const Transform3D::Block &q) {
  PetscFunctionBeginUser;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));

  ConstNodeView u;
  PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, U, &u));
  BlockView qv(q.data, q.zm, q.ym, q.xm);

  Kokkos::parallel_for(
      "FieldComponent",
      SitePolicy({zs, ys, xs}, {zs + zm, ys + ym, xs + xm}),
      KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
        qv(k - zs, j - ys, i - xs) = u(k, j, i, c);
      });
  Kokkos::fence();

  PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, U, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif


// Per-bin partial sums of all ranks summed on rank 0, with one reduce: the
// vectors are concatenated, reduced and unpacked again on rank 0 (the other
// ranks keep their partial sums)
void reduce_to_root(std::initializer_list<double *> parts,
                           size_t len) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);

  // Concatenate
  std::vector<double> buf;
  buf.reserve(parts.size() * len);
  for (double *p : parts) buf.insert(buf.end(), p, p + len);

  // Sum on rank 0
  MPI_Reduce(rank == 0 ? MPI_IN_PLACE : buf.data(), buf.data(),
             static_cast<int>(buf.size()), MPI_DOUBLE, MPI_SUM, 0,
             PETSC_COMM_WORLD);

  // Unpack on rank 0
  if (rank != 0) return;
  size_t off = 0;
  for (double *p : parts) {
    std::copy(buf.begin() + off, buf.begin() + off + len, p);
    off += len;
  }
}


// -----------------------------------------------------------------------
// Host binning over this rank's box of two spectra: accumulate |pi|^2, |A|^2,
// Re[pi*conj(A)] per bin (ShellBins gives the bin of a mode, the box its
// global indices and weight). Im[pi*conj(A)] is exactly zero for real fields
// (Hermitian symmetry) and is not stored.
// -----------------------------------------------------------------------
void field_binning_host(const std::complex<double> *ft_pi,
                               const std::complex<double> *ft_A,
                               const SpecBox box, double scale,
                               const ShellBins sb,
                               double *Ppipi, double *PAA, double *ReC) {
  for (size_t idx = 0; idx < box.size(); idx++) {
    // Global mode, its bin and weight
    int kx, ky, kz;
    box.mode(idx, kx, ky, kz);
    const int b = sb.bin(kx, ky, kz);
    if (b < 0) continue;
    const double w = box.weight(kx) * scale;

    // Accumulate
    Ppipi[b] += w * std::norm(ft_pi[idx]);
    PAA[b]   += w * std::norm(ft_A[idx]);
    const std::complex<double> c = ft_pi[idx] * std::conj(ft_A[idx]);
    ReC[b]   += w * c.real();
  }
}

// Host binning of one spectrum over this rank's box:
// P += scale * weight * |ft|^2 per bin
void field_binning_single_host(const std::complex<double> *ft,
                                      const SpecBox box, double scale,
                                      const ShellBins sb, double *P) {
  for (size_t idx = 0; idx < box.size(); idx++) {
    int kx, ky, kz;
    box.mode(idx, kx, ky, kz);
    const int b = sb.bin(kx, ky, kz);
    if (b < 0) continue;
    P[b] += box.weight(kx) * scale * std::norm(ft[idx]);
  }
}

#ifdef SFGPU_CUFFT
// -----------------------------------------------------------------------
// GPU binning kernels for the field spectra, over this rank's box
// -----------------------------------------------------------------------
using ModeRange = Kokkos::RangePolicy<Kokkos::IndexType<size_t>>;

void field_binning_kokkos(const cufftDoubleComplex *ft_pi,
                                 const cufftDoubleComplex *ft_A,
                                 const SpecBox box, double scale,
                                 const ShellBins sb,
                                 const Kokkos::View<double *> &Ppipi,
                                 const Kokkos::View<double *> &PAA,
                                 const Kokkos::View<double *> &ReC) {
  Kokkos::parallel_for(
      "FieldBinning", ModeRange(0, box.size()),
      KOKKOS_LAMBDA(size_t idx) {
        // Global mode, its bin and weight
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        const int b = sb.bin(kx, ky, kz);
        if (b < 0) return;
        const double w = box.weight(kx) * scale;

        // Accumulate
        const cufftDoubleComplex zp = ft_pi[idx];
        const cufftDoubleComplex za = ft_A[idx];
        Kokkos::atomic_add(&Ppipi(b), w * (zp.x * zp.x + zp.y * zp.y));
        Kokkos::atomic_add(&PAA(b),   w * (za.x * za.x + za.y * za.y));
        Kokkos::atomic_add(&ReC(b),   w * (zp.x * za.x + zp.y * za.y));
      });
  Kokkos::fence();
}

// GPU binning of one spectrum: P += scale * weight * |ft|^2 per bin
void field_binning_single_kokkos(const cufftDoubleComplex *ft,
                                        const SpecBox box, double scale,
                                        const ShellBins sb,
                                        const Kokkos::View<double *> &P) {
  Kokkos::parallel_for(
      "FieldBinningSingle", ModeRange(0, box.size()),
      KOKKOS_LAMBDA(size_t idx) {
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        const int b = sb.bin(kx, ky, kz);
        if (b < 0) return;
        const cufftDoubleComplex z = ft[idx];
        Kokkos::atomic_add(&P(b), box.weight(kx) * scale *
                                      (z.x * z.x + z.y * z.y));
      });
  Kokkos::fence();
}
#endif

// -----------------------------------------------------------------------
// GPU kernel for A_a(x) = contract_rho(n(x), rho(x))[a] with local
// n_a(x) = phi_a(x)/|phi(x)|, matching computeSliceAveragePhase. With dual,
// V_a(x) = contract_rho(n(x), dualize_rho(rho(x)))[a] instead.
// -----------------------------------------------------------------------
#ifdef SFGPU_KOKKOS
static PetscErrorCode Avec_component_local_kokkos(DM da, Vec U, PetscInt a,
                                                  bool dual,
                                                  const Transform3D::Block &q) {
  PetscFunctionBeginUser;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));

  ConstNodeView u;
  PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, U, &u));
  BlockView qv(q.data, q.zm, q.ym, q.xm);

  constexpr PetscInt oA = ModelAData::OffsetA;
  constexpr PetscInt Nphi = ModelAData::Nphi;
  Kokkos::parallel_for(
      "AvecComponentLocal",
      SitePolicy({zs, ys, xs}, {zs + zm, ys + ym, xs + xm}),
      KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
        // Local unit vector n = phi/|phi|
        double n[Nphi];
        double phi2 = 0.0;
        for (int l = 0; l < Nphi; l++) {
          n[l] = u(k, j, i, l);
          phi2 += n[l] * n[l];
        }
        if (phi2 > 100.0 * 2.2250738585072014e-308) { // ~numeric_limits<double>::min()
          const double inv = 1.0 / sqrt(phi2);
          for (int l = 0; l < Nphi; l++) n[l] *= inv;
        } else {
          n[0] = 1.0; n[1] = 0.0; n[2] = 0.0; n[3] = 0.0;
        }
        // The six stored charges, dualized for V
        double r[6], rd[6];
        for (int l = 0; l < 6; l++) r[l] = u(k, j, i, oA + l);
        if (dual) O4Charges::dualize_rho(r, rd);
        const double result = O4Charges::contract_rho(n, dual ? rd : r, a);
        qv(k - zs, j - ys, i - xs) = result;
      });
  Kokkos::fence();

  PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, U, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

// q = A_a(x) = contract_rho(n(x), rho(x))[a] with the local direction
// n(x) = phi(x)/|phi(x)| of the solution-like vector U, or with dual the
// vector density V_a(x) = contract_rho(n(x), dualize_rho(rho(x)))[a]
void rotated_charge_component(DM da, Vec U, PetscInt a, bool dual,
                                     const Transform3D::Block &q) {
#ifdef SFGPU_KOKKOS
  if (is_kokkos_vec(U)) {
    Avec_component_local_kokkos(da, U, a, dual, q);
    return;
  }
#endif
  PetscInt xs, ys, zs, xm, ym, zm;
  DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm);
  PetscScalar ****u;
  DMDAVecGetArrayDOFRead(da, U, &u);
  for (PetscInt k = zs; k < zs + zm; k++) {
    for (PetscInt j = ys; j < ys + ym; j++) {
      for (PetscInt i = xs; i < xs + xm; i++) {
        // Local unit vector n = phi/|phi|
        double n[ModelAData::Nphi];
        double phi2 = 0.0;
        for (int l = 0; l < ModelAData::Nphi; l++) {
          n[l] = u[k][j][i][l];
          phi2 += n[l] * n[l];
        }
        if (phi2 > 100.0 * std::numeric_limits<double>::min()) {
          const double inv = 1.0 / sqrt(phi2);
          for (int l = 0; l < ModelAData::Nphi; l++) n[l] *= inv;
        } else {
          n[0] = 1.0; n[1] = 0.0; n[2] = 0.0; n[3] = 0.0;
        }
        // The six stored charges, dualized for V
        double r[6], rd[6];
        for (int l = 0; l < 6; l++) r[l] = u[k][j][i][ModelAData::OffsetA + l];
        if (dual) O4Charges::dualize_rho(r, rd);
        const double result = O4Charges::contract_rho(n, dual ? rd : r, a);
        q.data[blk_idx(q, i, j, k)] = result;
      }
    }
  }
  DMDAVecRestoreArrayDOFRead(da, U, &u);
}

// -----------------------------------------------------------------------
// computeFieldSpectra: power spectra of phi_a and locally-rotated A_a
// with hybrid exact/log binning.
// phi_a(x) is the raw field component.
// A_a(x) = contract_rho(n(x), rho(x))[a] with n(x) = phi(x)/|phi(x)|,
// matching the local decomposition in computeSliceAveragePhase.
// -----------------------------------------------------------------------

// -----------------------------------------------------------------------
// Analytical coarsening for simple dissipation (preserve_norm = false), see
// Measurer::setupAnalyticalCoarsening
// -----------------------------------------------------------------------

// Eigenvalues (2 - 2 cos(2 pi m / N)) / h^2, m = 0..N-1, of the 3-point
// second difference along one axis, as in the diffusion stencil
std::vector<double> laplacian_1d(PetscInt N, double h) {
  std::vector<double> lam(N);
  for (PetscInt m = 0; m < N; m++) {
    lam[m] = (2. - 2. * cos(2. * M_PI * static_cast<double>(m) / N)) / (h * h);
  }
  return lam;
}

// work = (ft(k) exp(-coef_tau lambda(k)) + zero_shift [k = 0]) * inv_ntot
// over this rank's box of the spectrum. Host version.
void decay_spectrum_host(const std::complex<double> *ft,
                                std::complex<double> *work, const SpecBox box,
                                const std::vector<double> &lx,
                                const std::vector<double> &ly,
                                const std::vector<double> &lz,
                                double coef_tau, double zero_shift,
                                double inv_ntot) {
  for (size_t idx = 0; idx < box.size(); idx++) {
    int kx, ky, kz;
    box.mode(idx, kx, ky, kz);
    const double f = exp(-coef_tau * (lx[kx] + ly[ky] + lz[kz]));
    work[idx] = ft[idx] * (f * inv_ntot);
  }

  // The uniform drive, at k = 0 if this rank holds it
  if (box.has_zero()) work[0] += zero_shift * inv_ntot;
}

#ifdef SFGPU_CUFFT
// Device version of decay_spectrum_host. A free function because nvcc does
// not allow lambdas in private member functions.
void decay_spectrum_kokkos(const cufftDoubleComplex *ft,
                                  cufftDoubleComplex *work, const SpecBox box,
                                  const std::vector<double> &lx_h,
                                  const std::vector<double> &ly_h,
                                  const std::vector<double> &lz_h,
                                  double coef_tau, double zero_shift,
                                  double inv_ntot) {
  const PetscInt N = box.N;
  Kokkos::View<double *> lx("lx", N), ly("ly", N), lz("lz", N);
  {
    auto hx = Kokkos::create_mirror_view(lx);
    auto hy = Kokkos::create_mirror_view(ly);
    auto hz = Kokkos::create_mirror_view(lz);
    for (PetscInt m = 0; m < N; m++) {
      hx(m) = lx_h[m];
      hy(m) = ly_h[m];
      hz(m) = lz_h[m];
    }
    Kokkos::deep_copy(lx, hx);
    Kokkos::deep_copy(ly, hy);
    Kokkos::deep_copy(lz, hz);
  }
  const bool zero_here = box.has_zero();
  Kokkos::parallel_for(
      "DecaySpectrum", Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0, box.size()),
      KOKKOS_LAMBDA(size_t idx) {
        // Global mode and its decay factor
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        const double f =
            Kokkos::exp(-coef_tau * (lx(kx) + ly(ky) + lz(kz))) * inv_ntot;

        // Decayed mode, plus the uniform drive at k = 0
        cufftDoubleComplex w;
        w.x = ft[idx].x * f;
        w.y = ft[idx].y * f;
        if (zero_here && idx == 0) {
          w.x += zero_shift * inv_ntot;
        }
        work[idx] = w;
      });
  Kokkos::fence();
}
#endif

// Copy component c of the solution-like vector U into this rank's block q
void get_field_component(DM da, Vec U, PetscInt c,
                                const Transform3D::Block &q) {
#ifdef SFGPU_KOKKOS
  if (is_kokkos_vec(U)) {
    field_component_kokkos(da, U, c, q);
    return;
  }
#endif
  PetscInt xs, ys, zs, xm, ym, zm;
  DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm);
  PetscScalar ****u;
  DMDAVecGetArrayDOFRead(da, U, &u);
  for (PetscInt k = zs; k < zs + zm; k++)
    for (PetscInt j = ys; j < ys + ym; j++)
      for (PetscInt i = xs; i < xs + xm; i++)
        q.data[blk_idx(q, i, j, k)] = u[k][j][i][c];
  DMDAVecRestoreArrayDOFRead(da, U, &u);
}

#ifdef SFGPU_KOKKOS
// GPU kernel: write this rank's block q into component c of U, leaving the
// other components unchanged
static PetscErrorCode set_field_component_kokkos(DM da, Vec U, PetscInt c,
                                                 const Transform3D::Block &q) {
  PetscFunctionBeginUser;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));
  NodeView u;
  PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, U, &u));
  BlockView qv(q.data, q.zm, q.ym, q.xm);
  Kokkos::parallel_for(
      "SetFieldComponent",
      SitePolicy({zs, ys, xs}, {zs + zm, ys + ym, xs + xm}),
      KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
        u(k, j, i, c) = qv(k - zs, j - ys, i - xs);
      });
  Kokkos::fence();
  PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, U, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

// Write this rank's block q into component c of U
void set_field_component(DM da, Vec U, PetscInt c,
                                const Transform3D::Block &q) {
#ifdef SFGPU_KOKKOS
  if (is_kokkos_vec(U)) {
    set_field_component_kokkos(da, U, c, q);
    return;
  }
#endif
  PetscInt xs, ys, zs, xm, ym, zm;
  DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm);
  PetscScalar ****u;
  DMDAVecGetArrayDOF(da, U, &u);
  for (PetscInt k = zs; k < zs + zm; k++)
    for (PetscInt j = ys; j < ys + ym; j++)
      for (PetscInt i = xs; i < xs + xm; i++)
        u[k][j][i][c] = q.data[blk_idx(q, i, j, k)];
  DMDAVecRestoreArrayDOF(da, U, &u);
}

