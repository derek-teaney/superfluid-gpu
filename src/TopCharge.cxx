// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "TopCharge.h"
#include "MeasureKernels.h"
#include "Profiling.h"
#include "O4AlgebraHelper.h"
#include <cmath>

// -----------------------------------------------------------------------
// Observable interface
// -----------------------------------------------------------------------

void TopCharge::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;

  // Radial shells of width dk = 2 pi/L (LX == LY == LZ since NX == NY == NZ).
  // The largest |k| in units of dk is sqrt(3) N/2, so
  // floor(sqrt(3) N/2 + 0.5) + 1 shells with centres m dk
  topcharge_dk = 2.0 * M_PI / model->data.LX;
  const double rmax = sqrt(3.0) * (0.5 * static_cast<double>(N));
  NtopchargeBins = static_cast<int>(floor(rmax + 0.5)) + 1;
  topcharge_Sk.assign(NtopchargeBins, 0.);
  topcharge_kbins.assign(NtopchargeBins, 0.);
  topcharge_Nshell.assign(NtopchargeBins, 0.);
  for (int m = 0; m < NtopchargeBins; m++) {
    topcharge_kbins[m] = m * topcharge_dk;
  }

  // Datasets: S(k) and the zero mode [re, im] per row, bins once
  const size_t nbins = static_cast<size_t>(NtopchargeBins);
  std::array<size_t, 1> NN1{nbins};
  sk_ds = out.dataset<1>(NN1, "topcharge_Sk");
  kbins_ds = out.dataset<1>(NN1, "topcharge_kbins");
  nshell_ds = out.dataset<1>(NN1, "topcharge_Nshell");
  NN1 = {2};
  zero_ds = out.dataset<1>(NN1, "topcharge_zeromode");
}

void TopCharge::measure(MeasureContext &ctx, Vec field) {
  xf = &ctx.fft();
  computeTopChargeFourier(&field);
}

void TopCharge::write(Output &out, const std::string &prefix) {
  (void)out;
  (void)prefix;

  // Bin centres and mode counts once
  if (!static_written) {
    kbins_ds->row = topcharge_kbins;
    kbins_ds->fill();
    nshell_ds->row = topcharge_Nshell;
    nshell_ds->fill();
    static_written = true;
  }

  // S(k) and the zero mode
  sk_ds->row = topcharge_Sk;
  sk_ds->fill();
  zero_ds->row[0] = topcharge_zero.real();
  zero_ds->row[1] = topcharge_zero.imag();
  zero_ds->fill();
}

// -----------------------------------------------------------------------
// The measurement (moved unchanged from Measurer)
// -----------------------------------------------------------------------

////////////////////////////////////////////////////////////////////////
// Topological charge density computation
//
// q(x) = 1/(12 pi^2) eps^{abcd} phi_a (dx phi_b)(dy phi_c)(dz phi_d)
//       = 1/(12 pi^2) det[ phi , dx phi , dy phi , dz phi ]
//
// with centered finite differences d_i phi = (phi(x+e_i) - phi(x-e_i))/(2 h_i)

// Determinant of a 4x4 matrix whose rows are (r0, r1, r2, r3).
// This equals the fully-antisymmetric contraction
//   eps^{abcd} r0_a r1_b r2_c r3_d   with eps^{0123} = +1.
#ifdef SFGPU_KOKKOS
O4_FUNCTION
#else
static inline
#endif
double det4x4(const double r0[4], const double r1[4],
              const double r2[4], const double r3[4]) {
  // 3x3 minor of rows (r1, r2, r3) over columns (c0, c1, c2).
  // Written out explicitly (no lambda) so it compiles on CUDA devices.
  const double m123 = r1[1] * (r2[2] * r3[3] - r2[3] * r3[2]) -
                      r1[2] * (r2[1] * r3[3] - r2[3] * r3[1]) +
                      r1[3] * (r2[1] * r3[2] - r2[2] * r3[1]);
  const double m023 = r1[0] * (r2[2] * r3[3] - r2[3] * r3[2]) -
                      r1[2] * (r2[0] * r3[3] - r2[3] * r3[0]) +
                      r1[3] * (r2[0] * r3[2] - r2[2] * r3[0]);
  const double m013 = r1[0] * (r2[1] * r3[3] - r2[3] * r3[1]) -
                      r1[1] * (r2[0] * r3[3] - r2[3] * r3[0]) +
                      r1[3] * (r2[0] * r3[1] - r2[1] * r3[0]);
  const double m012 = r1[0] * (r2[1] * r3[2] - r2[2] * r3[1]) -
                      r1[1] * (r2[0] * r3[2] - r2[2] * r3[0]) +
                      r1[2] * (r2[0] * r3[1] - r2[1] * r3[0]);
  return r0[0] * m123 - r0[1] * m023 + r0[2] * m013 - r0[3] * m012;
}

// Radial shell m of the mode (kz, ky, kx) of the r2c half spectrum: modes
// with |k| = m*dk (rounded) share a shell, the last shell collects the corners
#ifdef SFGPU_KOKKOS
O4_FUNCTION
#else
static inline
#endif
int shell_index(int kz, int ky, int kx, int Nlat, int nbins) {
  const int half = Nlat / 2;
  const int mz = (kz <= half) ? kz : kz - Nlat;
  const int my = (ky <= half) ? ky : ky - Nlat;
  const double r = sqrt(static_cast<double>(kx * kx + my * my + mz * mz));
  const int m = static_cast<int>(floor(r + 0.5));
  return (m < nbins) ? m : nbins - 1;
}

#ifdef SFGPU_KOKKOS
// GPU kernel: compute q(x) at each owned site into this rank's block q of
// Transform3D. localU is the ghosted solution.
static PetscErrorCode topcharge_kernel_kokkos(DM da, Vec localU,
                                              const Transform3D::Block &q,
                                              double prefac,
                                              double inv2hx, double inv2hy,
                                              double inv2hz) {
  PetscFunctionBeginUser;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));

  ConstNodeView u;
  PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, localU, &u));
  BlockView qv(q.data, q.zm, q.ym, q.xm);

  Kokkos::parallel_for(
      "TopChargeDensity",
      SitePolicy({zs, ys, xs}, {zs + zm, ys + ym, xs + xm}),
      KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
        constexpr int Nphi = ModelAData::Nphi;
        double phi[Nphi], Dx[Nphi], Dy[Nphi], Dz[Nphi];
        for (int a = 0; a < Nphi; a++) {
          phi[a] = u(k, j, i, a);
          Dx[a] = (u(k, j, i + 1, a) - u(k, j, i - 1, a)) * inv2hx;
          Dy[a] = (u(k, j + 1, i, a) - u(k, j - 1, i, a)) * inv2hy;
          Dz[a] = (u(k + 1, j, i, a) - u(k - 1, j, i, a)) * inv2hz;
        }
        qv(k - zs, j - ys, i - xs) = prefac * det4x4(phi, Dx, Dy, Dz);
      });
  Kokkos::fence();

  PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, localU, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#endif

#ifdef SFGPU_CUFFT
// GPU kernel: bin scale*|ft(k)|^2 of this rank's box of the spectrum ft
// (device memory) into the radial shells with atomic adds. The shells count
// the modes of the half spectrum (kx <= N/2) once each, as before, so in a
// full spectrum the modes with kx > N/2 are skipped. A free function because
// nvcc rejects device lambdas in private members.
static void radial_binning_kokkos(const cufftDoubleComplex *ft,
                                  const SpecBox box, int nbins, double scale,
                                  const Kokkos::View<double *> &Sk,
                                  const Kokkos::View<double *> &Ns) {
  const int Nlat = box.N;
  Kokkos::parallel_for(
      "RadialBinning",
      Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0, box.size()),
      KOKKOS_LAMBDA(size_t idx) {
        // Global mode of this entry; half-spectrum modes only
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        if (kx > Nlat / 2) return;

        // Its shell
        const int m = shell_index(kz, ky, kx, Nlat, nbins);
        const cufftDoubleComplex z = ft[idx];
        Kokkos::atomic_add(&Sk(m), scale * (z.x * z.x + z.y * z.y));
        Kokkos::atomic_add(&Ns(m), 1.0);
      });
  Kokkos::fence();
}
#endif

// Bin scale*|ft(k)|^2 of this rank's box of the spectrum ft (host memory)
// into the radial shells (half-spectrum modes only, as in the kernel)
static void radial_binning_host(const std::complex<double> *ft,
                                const SpecBox box, int nbins, double scale,
                                double *Sk, double *Ns) {
  for (size_t idx = 0; idx < box.size(); idx++) {
    // Global mode of this entry; half-spectrum modes only
    int kx, ky, kz;
    box.mode(idx, kx, ky, kz);
    if (kx > box.N / 2) continue;

    // Its shell
    const int m = shell_index(kz, ky, kx, box.N, nbins);
    Sk[m] += scale * std::norm(ft[idx]);
    Ns[m] += 1.0;
  }
}

PetscErrorCode TopCharge::radialSpectrum(double *Sk, double *Nshell,
                                        std::complex<double> *zero) {
  PetscFunctionBeginUser;
  // Transform q (collective); each rank holds its box of the spectrum
  const Transform3D::Spectrum ft = xf->forward();
  const SpecBox box = ft.box;

  // S(k) = <|q(k)|^2> per shell with q(k) = (1/N^3) \sum_x e^{-ikx} q(x)
  const int nbins = NtopchargeBins;
  const double ntot = static_cast<double>(xf->nsites());
  const double scale = 1.0 / (ntot * ntot);
  std::fill(Sk, Sk + nbins, 0.0);
  std::fill(Nshell, Nshell + nbins, 0.0);
  double z0[2] = {0., 0.};  // q(k = 0) from the rank that holds it

#ifdef SFGPU_CUFFT
  if (xf->device()) {
    // Binning on the device; only the shells come back to the host
    Kokkos::View<double *> Sk_dev("Sk", nbins);
    Kokkos::View<double *> Ns_dev("Nshell", nbins);
    radial_binning_kokkos(ft.dev, box, nbins, scale, Sk_dev, Ns_dev);
    auto Sk_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Sk_dev);
    auto Ns_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Ns_dev);
    for (int m = 0; m < nbins; m++) {
      Sk[m] = Sk_host(m);
      Nshell[m] = Ns_host(m);
    }
    if (box.has_zero()) {
      cudaMemcpy(z0, ft.dev, sizeof(z0), cudaMemcpyDeviceToHost);
    }
  } else
#endif
  {
    radial_binning_host(ft.host, box, nbins, scale, Sk, Nshell);
    if (box.has_zero()) {
      z0[0] = ft.host[0].real();
      z0[1] = ft.host[0].imag();
    }
  }

  // Shell sums and the zero mode on rank 0
  std::vector<double> zero_part(z0, z0 + 2);
  zero_part.resize(nbins, 0.);
  reduce_to_root({Sk, Nshell, zero_part.data()}, nbins);
  if (!xf->root()) {
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  *zero = std::complex<double>(zero_part[0], zero_part[1]) / ntot;

  for (int m = 0; m < nbins; m++) {
    if (Nshell[m] > 0.0) {
      Sk[m] /= Nshell[m];
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

void TopCharge::computeTopChargeFourier(Vec *solution) {
  const Transform3D::Block &qb = xf->block();

  DM &da = model->domain;
  Vec localU;
  DMGetLocalVector(da, &localU);
  ghost_exchange(da, *solution, localU);

  const auto &data = model->data;
  const double inv2hx = 1.0 / (2.0 * data.hX());
  const double inv2hy = 1.0 / (2.0 * data.hY());
  const double inv2hz = 1.0 / (2.0 * data.hZ());
  const double prefac = 1.0 / (12.0 * M_PI * M_PI);

#ifdef SFGPU_KOKKOS
  if (is_kokkos_vec(*solution)) {
    topcharge_kernel_kokkos(da, localU, qb, prefac, inv2hx, inv2hy, inv2hz);
  } else
#endif
  {
    PetscInt xs, ys, zs, xm, ym, zm;
    DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm);
    G_node ***fld;
    DMDAVecGetArrayRead(da, localU, &fld);
    for (PetscInt k = zs; k < zs + zm; k++) {
      for (PetscInt j = ys; j < ys + ym; j++) {
        for (PetscInt i = xs; i < xs + xm; i++) {
          double phi[ModelAData::Nphi], Dx[ModelAData::Nphi],
              Dy[ModelAData::Nphi], Dz[ModelAData::Nphi];
          for (int a = 0; a < ModelAData::Nphi; a++) {
            phi[a] = fld[k][j][i].f[a];
            Dx[a] = (fld[k][j][i + 1].f[a] - fld[k][j][i - 1].f[a]) * inv2hx;
            Dy[a] = (fld[k][j + 1][i].f[a] - fld[k][j - 1][i].f[a]) * inv2hy;
            Dz[a] = (fld[k + 1][j][i].f[a] - fld[k - 1][j][i].f[a]) * inv2hz;
          }
          qb.data[blk_idx(qb, i, j, k)] = prefac * det4x4(phi, Dx, Dy, Dz);
        }
      }
    }
    DMDAVecRestoreArrayRead(da, localU, &fld);
  }
  DMRestoreLocalVector(da, &localU);

  radialSpectrum(topcharge_Sk.data(), topcharge_Nshell.data(),
                 &topcharge_zero);
}

