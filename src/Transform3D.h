#ifndef TRANSFORM3D_H
#define TRANSFORM3D_H

// One owner of the 3D Fourier transforms of the measurements: the 1-dof DMDA
// with the layout of the model's domain, the scratch vector the caller fills,
// the gather to rank 0 in natural ordering, the r2c/c2r plans (FFTW on the
// host, cuFFT on the device) and one work spectrum.
//
// Convention (as before): forward() returns the unnormalised half spectrum
//   W(k) = sum_x e^{-i k.x} W(x),  idx = (kz N + ky) (N/2 + 1) + kx,
// so callers divide by N^3 (and by N^6 for powers). The inverse is the
// unnormalised c2r transform.
//
// Where the data live is decided here: if the scratch vector is a Kokkos
// vector the gathered volume is on rank 0's GPU and the transform is cuFFT,
// otherwise everything is on the host with FFTW. Spectrum says which.
//
// Collective calls (all ranks): forward(), inverse_to_scratch(),
// gather_to(). Rank-0 calls: forward(const double *), keep(), inverse(),
// work(). nmodes() is 0 on the other ranks.

#include "measurer_fft_3d.h"

#include <petscdm.h>
#include <petscdmda.h>
#include <petscvec.h>

#include <complex>
#include <memory>
#include <vector>

#ifdef SFGPU_CUFFT
#include <cufft.h>
#endif

class Transform3D {
public:
  // A half spectrum on rank 0: exactly one of host and dev is set
  struct Spectrum {
    const std::complex<double> *host = nullptr;
#ifdef SFGPU_CUFFT
    const cufftDoubleComplex *dev = nullptr;
    bool on_device() const { return dev != nullptr; }
#else
    bool on_device() const { return false; }
#endif
  };

  // A writable half spectrum (work buffers, kept spectra)
  struct Buffer {
    std::complex<double> *host = nullptr;
#ifdef SFGPU_CUFFT
    cufftDoubleComplex *dev = nullptr;
    bool on_device() const { return dev != nullptr; }
#else
    bool on_device() const { return false; }
#endif
  };

  Transform3D(DM da, PetscInt N);
  ~Transform3D();
  Transform3D(const Transform3D &) = delete;
  Transform3D &operator=(const Transform3D &) = delete;

  PetscInt N() const { return N_; }
  bool root() const { return rank_ == 0; }
  size_t nsites() const { return static_cast<size_t>(N_) * N_ * N_; }
  size_t nmodes() const { return root() ? fft_->size_out() : 0; }

  // The 1-dof DMDA and its global vector, which the caller fills
  DM dm1() const { return da1_; }
  Vec scratch() const { return qglob_; }

  // Gather the scratch vector to rank 0 and transform it (collective). The
  // spectrum is valid on rank 0 until the next transform.
  Spectrum forward();

  // Transform a full volume already on rank 0's GPU (rank 0 only)
#ifdef SFGPU_CUFFT
  Spectrum forward(const double *d_volume);
#endif

  // Copy the last forward spectrum into dst (rank 0 only)
  void keep(Buffer dst) const;

  // A buffer of nmodes() modes in the memory of the last forward transform,
  // owned here and allocated on first use (rank 0 only). There is one work
  // spectrum; it is not used by Transform3D itself.
  Buffer work();

  // Allocate a buffer of n spectra in the memory of the last forward
  // transform (rank 0 only); the caller frees it with free_buffer
  Buffer alloc(size_t nspectra) const;
  static void free_buffer(Buffer &b);

  // Inverse c2r of the half spectrum src (overwritten on the device) into the
  // full volume on rank 0, then scattered back into the distributed scratch
  // vector (collective; src is used on rank 0 only)
  void inverse_to_scratch(Buffer src);

  // Inverse c2r of src (device, overwritten) into a full volume on rank 0's
  // GPU (rank 0 only)
#ifdef SFGPU_CUFFT
  void inverse(cufftDoubleComplex *src, double *d_volume);
#endif

  // Gather the scratch vector and copy the full volume into the device
  // buffer dst on rank 0 (collective; dst is used on rank 0 only)
#ifdef SFGPU_CUFFT
  void gather_to(double *d_dst);
#endif

  // Whether the last forward transform ran on the device
  bool last_on_device() const { return last_dev_; }

private:
  Vec gather();      // scratch to rank 0 in natural ordering (collective)
  void scatter_back(); // the full volume on rank 0 back into scratch

  PetscInt N_;
  PetscMPIInt rank_ = 0;
  DM da1_ = nullptr;
  Vec qglob_ = nullptr;    // distributed scratch vector
  Vec qnat_ = nullptr;     // natural ordering (more than one rank)
  Vec qseq_ = nullptr;     // the full volume on rank 0 (more than one rank)
  VecScatter toZero_ = nullptr;
  std::unique_ptr<measurer_fft_3d> fft_;  // rank 0
  Spectrum last_;
  bool last_dev_ = false;
  Buffer work_;
  std::vector<std::complex<double>> work_host_;
};

#endif
