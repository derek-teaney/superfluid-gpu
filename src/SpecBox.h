#ifndef SPECBOX_H
#define SPECBOX_H

// The part of a 3D spectrum that one rank holds: a box of global mode
// indices, kx fastest in memory,
//   idx = ((kz - lo[2]) n[1] + (ky - lo[1])) n[0] + (kx - lo[0]).
// Array indices run over [0, N) along ky and kz; along kx over [0, N/2] for
// the r2c half spectrum (half = true) or over [0, N) for a full spectrum.
// In the half spectrum the modes with 0 < kx < N/2 stand for themselves and
// their mirror -k, so a sum over all of k-space gives them weight 2 (N is
// even: kx = N/2 is its own mirror).
//
// The gather backend: rank 0 holds the whole half spectrum, lo = 0 and
// n = (N/2 + 1, N, N), which is the layout of measurer_fft_3d; the other
// ranks hold an empty box. The cuFFTMp backend gives every rank the full
// spectrum over its own DMDA box (half = false).
//
// SpecBox is a small value type, passed by value into host loops and device
// kernels.

#include <cstddef>

#ifdef SFGPU_KOKKOS
#include <Kokkos_Core.hpp>
#define SPECBOX_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#define SPECBOX_FUNCTION inline
#endif

struct SpecBox {
  int N = 0;               // lattice size
  int lo[3] = {0, 0, 0};   // first global index along kx, ky, kz
  int n[3] = {0, 0, 0};    // extent along kx, ky, kz
  bool half = true;        // r2c half spectrum (else full)

  // Number of modes held
  SPECBOX_FUNCTION std::size_t size() const {
    return static_cast<std::size_t>(n[0]) * n[1] * n[2];
  }

  // Global array indices of the mode at local index idx
  SPECBOX_FUNCTION void mode(std::size_t idx, int &kx, int &ky,
                             int &kz) const {
    kx = lo[0] + static_cast<int>(idx % n[0]);
    const std::size_t r = idx / n[0];
    ky = lo[1] + static_cast<int>(r % n[1]);
    kz = lo[2] + static_cast<int>(r / n[1]);
  }

  // Weight of a mode in a sum over all of k-space
  SPECBOX_FUNCTION double weight(int kx) const {
    return (half && kx > 0 && kx < N / 2) ? 2.0 : 1.0;
  }

  // Whether this box holds k = 0, which is then at local index 0
  SPECBOX_FUNCTION bool has_zero() const {
    return size() > 0 && lo[0] == 0 && lo[1] == 0 && lo[2] == 0;
  }

  // The whole half spectrum of an N^3 lattice
  static SpecBox whole_half(int N) {
    SpecBox b;
    b.N = N;
    b.n[0] = N / 2 + 1;
    b.n[1] = N;
    b.n[2] = N;
    return b;
  }

  // An empty box (a rank that holds no modes)
  static SpecBox empty(int N) {
    SpecBox b;
    b.N = N;
    return b;
  }
};

#endif
