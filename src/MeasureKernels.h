#ifndef MEASUREKERNELS_H
#define MEASUREKERNELS_H

// Shared pieces of the 3D measurements (the observables in Observable.h):
//   - fill this rank's block of Transform3D from component c of a field, or
//     from a charge contracted with the local spin n = phi/|phi|, and write
//     a block back into a component;
//   - bin spectra over this rank's box of modes (SpecBox) into the field
//     bins (ShellBins), on the host or the device;
//   - decay a spectrum under the lattice diffusion (analytical coarsening,
//     the flow of the charge kick);
//   - sum per-bin partial sums of all ranks onto rank 0 with one reduce.
// Every routine has a host loop and, with Kokkos, a device kernel.

#include "ModelA.h"
#include "ShellBins.h"
#include "SpecBox.h"
#include "Transform3D.h"

#include <complex>
#include <initializer_list>
#include <vector>

#ifdef SFGPU_CUFFT
#include <cufft.h>
#endif

// Index of site (i, j, k) in this rank's block of Transform3D (x fastest)
inline size_t blk_idx(const Transform3D::Block &q, PetscInt i, PetscInt j,
                      PetscInt k) {
  return (static_cast<size_t>(k - q.zs) * q.ym + (j - q.ys)) * q.xm + (i - q.xs);
}

#ifdef SFGPU_KOKKOS
// This rank's block of Transform3D as a view, indexed (k - zs, j - ys, i - xs)
using BlockView =
    Kokkos::View<PetscScalar ***, Kokkos::LayoutRight, KokkosMemSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
#endif

// Per-bin partial sums of all ranks summed on rank 0 (each part has len
// entries), with one reduce
void reduce_to_root(std::initializer_list<double *> parts, size_t len);

// Component c of the solution-like vector U into the block q, and back
void get_field_component(DM da, Vec U, PetscInt c, const Transform3D::Block &q);
void set_field_component(DM da, Vec U, PetscInt c, const Transform3D::Block &q);

// A_a(x) = contract_rho(n(x), rho(x))[a] with n(x) = phi(x)/|phi(x)| into
// the block q; with dual, V_a(x) (the dual charges) instead
void rotated_charge_component(DM da, Vec U, PetscInt a, bool dual,
                              const Transform3D::Block &q);

// Binning over this rank's box: |pi|^2, |A|^2 and Re[pi A*] per bin of two
// spectra, or |ft|^2 of one; each term is scale * weight * value
void field_binning_host(const std::complex<double> *ft_pi,
                        const std::complex<double> *ft_A, const SpecBox box,
                        double scale, const ShellBins sb, double *Ppipi,
                        double *PAA, double *ReC);
void field_binning_single_host(const std::complex<double> *ft,
                               const SpecBox box, double scale,
                               const ShellBins sb, double *P);
#ifdef SFGPU_CUFFT
void field_binning_kokkos(const cufftDoubleComplex *ft_pi,
                          const cufftDoubleComplex *ft_A, const SpecBox box,
                          double scale, const ShellBins sb,
                          const Kokkos::View<double *> &Ppipi,
                          const Kokkos::View<double *> &PAA,
                          const Kokkos::View<double *> &ReC);
void field_binning_single_kokkos(const cufftDoubleComplex *ft,
                                 const SpecBox box, double scale,
                                 const ShellBins sb,
                                 const Kokkos::View<double *> &P);
#endif

// Eigenvalues (2 - 2 cos(2 pi m / N)) / h^2 of the 3-point second difference
std::vector<double> laplacian_1d(PetscInt N, double h);

// work = (ft(k) exp(-coef_tau lambda(k)) + zero_shift [k = 0]) * inv_ntot
// over this rank's box of the spectrum
void decay_spectrum_host(const std::complex<double> *ft,
                         std::complex<double> *work, const SpecBox box,
                         const std::vector<double> &lx,
                         const std::vector<double> &ly,
                         const std::vector<double> &lz, double coef_tau,
                         double zero_shift, double inv_ntot);
#ifdef SFGPU_CUFFT
void decay_spectrum_kokkos(const cufftDoubleComplex *ft,
                           cufftDoubleComplex *work, const SpecBox box,
                           const std::vector<double> &lx_h,
                           const std::vector<double> &ly_h,
                           const std::vector<double> &lz_h, double coef_tau,
                           double zero_shift, double inv_ntot);
#endif

#endif
