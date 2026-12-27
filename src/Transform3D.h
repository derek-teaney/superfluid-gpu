#ifndef TRANSFORM3D_H
#define TRANSFORM3D_H

// One owner of the 3D Fourier transforms of the measurements: this rank's
// block of one field component (the caller fills it), the gather of the
// blocks to rank 0 in natural ordering and the scatter back, the r2c/c2r
// plans (FFTW on the host, cuFFT on the device) and one work spectrum.
//
// The block is a plain array over this rank's owned box of the domain,
// x fastest: q[((k - zs) ym + (j - ys)) xm + (i - xs)]. The gather sends each
// block to rank 0 (MPI, device pointers if MPI is GPU-aware) and unpacks it
// there into natural order, idx = i + N j + N^2 k, from the box corners; no
// one-component DMDA, natural-ordering vector or PETSc ordering is needed.
//
// Convention (as before): forward() returns the unnormalised spectrum
//   W(k) = sum_x e^{-i k.x} W(x)
// over this rank's box of modes (SpecBox.h), so callers divide by N^3 (and by
// N^6 for powers). Here rank 0 holds the whole half spectrum,
// idx = (kz N + ky) (N/2 + 1) + kx, and the other ranks an empty box; code
// that reads spectra loops over box() and sums its bins over the ranks. The
// inverse is the unnormalised c2r transform.
//
// Where the data live is decided here: if the domain has Kokkos vectors the
// block and the gathered volume are in Kokkos memory (rank 0's GPU in the
// cuFFT build, where the transform is cuFFT), otherwise everything is on the
// host with FFTW. Spectrum says which.
//
// Backends: Gather (above; the default, and the only one on the host) or
// CufftMp (build option SFGPU_CUFFTMP, input fft_backend = "cufftmp"): one
// distributed complex-to-complex cuFFTMp transform over the GPUs, whose
// input and output distributions are the DMDA's own boxes, so every rank
// holds the full spectrum (half = false) over its own box of modes and
// nothing is gathered. The block is copied into one NVSHMEM buffer (real
// part; imaginary part 0), transformed in place, and read from there. The
// inverse takes the real part. Full-volume calls (forward(const double *),
// inverse(), gather_to(), used by the charge kick) need the Gather backend.
//
// Collective calls (all ranks): forward(), inverse_to_scratch(),
// gather_to(). keep(), work() and alloc() act on this rank's box (empty off
// rank 0). Rank-0 calls: forward(const double *), inverse().

#include "SpecBox.h"
#include "measurer_fft_3d.h"

#include <petscdm.h>
#include <petscdmda.h>
#include <petscvec.h>

#include <complex>
#include <memory>
#include <vector>

#ifdef SFGPU_CUFFTMP
#include <cufftMp.h>
#endif
#ifdef SFGPU_CUFFT
#include <cufft.h>
#endif

class Transform3D {
public:
  // This rank's part of a spectrum: at most one of host and dev is set
  // (neither for an empty box)
  struct Spectrum {
    SpecBox box;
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

  // This rank's owned box and its array, which the caller fills
  struct Block {
    double *data = nullptr;
    bool kokkos = false; // in Kokkos memory (else host)
    PetscInt xs = 0, ys = 0, zs = 0, xm = 0, ym = 0, zm = 0;
    size_t size() const { return static_cast<size_t>(xm) * ym * zm; }
  };

  enum class Backend { Gather, CufftMp };

  Transform3D(DM da, PetscInt N, Backend backend = Backend::Gather);
  ~Transform3D();
  Transform3D(const Transform3D &) = delete;
  Transform3D &operator=(const Transform3D &) = delete;

  PetscInt N() const { return N_; }
  bool root() const { return rank_ == 0; }
  size_t nsites() const { return static_cast<size_t>(N_) * N_ * N_; }
  size_t nmodes() const { return box_.size(); }

  // This rank's box of modes, the same for every spectrum
  const SpecBox &box() const { return box_; }

  // Whether the spectra are in device memory (on every rank)
  bool device() const { return device_; }

  // The backend, and whether full volumes on rank 0 are available (the
  // calls the charge kick needs)
  Backend backend() const { return backend_; }
  bool full_volumes() const { return backend_ == Backend::Gather; }

  // This rank's block, which the caller fills
  const Block &block() const { return block_; }

  // Gather the blocks to rank 0 and transform (collective). The spectrum is
  // valid on rank 0 until the next transform.
  Spectrum forward();

  // Transform a full volume already on rank 0's GPU (rank 0 only); the
  // spectrum is the whole half spectrum
#ifdef SFGPU_CUFFT
  Spectrum forward(const double *d_volume);
#endif

  // Copy this rank's part of the last forward spectrum into dst
  void keep(Buffer dst) const;

  // A buffer of nmodes() modes in the memory of the spectra, owned here and
  // allocated on first use. There is one work spectrum; it is not used by
  // Transform3D itself.
  Buffer work();

  // Allocate a buffer of n spectra of nmodes() modes in the memory of the
  // spectra; the caller frees it with free_buffer
  Buffer alloc(size_t nspectra) const;
  static void free_buffer(Buffer &b);

  // Inverse c2r of the spectrum src (this rank's box; overwritten on the
  // device) back into the blocks (collective)
  void inverse_to_scratch(Buffer src);

  // Inverse c2r of src (device, overwritten) into a full volume on rank 0's
  // GPU (rank 0 only)
#ifdef SFGPU_CUFFT
  void inverse(cufftDoubleComplex *src, double *d_volume);
#endif

  // Gather the blocks into the device buffer dst on rank 0 (collective; dst
  // is used on rank 0 only)
#ifdef SFGPU_CUFFT
  void gather_to(double *d_dst);
#endif

  // Whether the last forward transform ran on the device
  bool last_on_device() const { return last_dev_; }

private:
  void gather_into(double *dst); // blocks to dst on rank 0 (collective)
  void scatter_back();           // natural_ on rank 0 back into the blocks

  // Arrays in the memory of the block (Kokkos or host)
  double *alloc_doubles(size_t n) const;
  void free_doubles(double *&p) const;

  // Point-to-point transfer of n doubles of the block memory, through a host
  // buffer if MPI is not GPU-aware
  void send(const double *p, size_t n, int to);
  void recv(double *p, size_t n, int from);

  // cuFFTMp: forward and inverse in place on this rank's box
  void mp_setup();
  Spectrum mp_forward();
  void mp_inverse(Buffer src);
  void need_full_volumes(const char *what) const;

  PetscInt N_;
  Backend backend_ = Backend::Gather;
  PetscMPIInt rank_ = 0;
  PetscMPIInt size_ = 1;
  bool device_ = false;              // block and volume on the GPU (cuFFT)
  Block block_;
  SpecBox box_;                      // this rank's modes
  std::vector<PetscInt> boxes_;      // rank 0: xs, ys, zs, xm, ym, zm per rank
  double *natural_ = nullptr;        // rank 0: full volume (the block if 1 rank)
  double *staging_ = nullptr;        // rank 0: one block of another rank
  std::vector<double> bounce_;       // host copy without GPU-aware MPI
  std::unique_ptr<measurer_fft_3d> fft_;  // rank 0
  Spectrum last_;
  bool last_dev_ = false;
  Buffer work_;
  std::vector<std::complex<double>> work_host_;

#ifdef SFGPU_CUFFTMP
  // cuFFTMp: the plan (Z2Z, made once) and its NVSHMEM buffer, this rank's
  // box of complex values
  MPI_Comm mp_comm_ = MPI_COMM_NULL;
  cufftHandle mp_plan_ = 0;
  cudaLibXtDesc *mp_desc_ = nullptr;
  cufftDoubleComplex *mp_buf_ = nullptr;
#endif
};

#endif
