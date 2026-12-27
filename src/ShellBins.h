#ifndef SHELLBINS_H
#define SHELLBINS_H

// Radial bins of the 3D spectra, computed on the fly from the integer wave
// vector of a mode (Measurer field spectra and charge-kick correlations).
//
// Bins (unchanged from the former per-mode map): edges in units of the
// fundamental k_f = 2 pi/(N a)
//   0.5, sqrt(|n|^2 + 0.5) for the nine exact shells |n|^2 = 1..6, 8, 9, 10,
//   then 20 per decade up to the Nyquist edge N/2 (last bin merged if it is
//   narrower than half a log step).
// A mode with integer wave vector (m_x, m_y, m_z), m_i in (-N/2, N/2], has
// s = m_x^2 + m_y^2 + m_z^2. Its bin is bin_of_s[s] for s < (N/2)^2 and -1
// otherwise (s = 0 also gives -1): one byte per s, 200 kB at N = 900, instead
// of 20 bytes per mode.
//
// ShellBins is a small value type, passed by value into host loops and device
// kernels. ShellBinTable owns the table on the host (and with Kokkos on the
// device) and hands out ShellBins views of either copy.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef SFGPU_KOKKOS
#include <Kokkos_Core.hpp>
#define SHELLBINS_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#define SHELLBINS_FUNCTION inline
#endif

struct ShellBins {
  int N = 0;                       // lattice size
  int half = 0;                    // N/2
  int nxh = 0;                     // N/2 + 1, length of the kx axis
  int nbins = 0;                   // number of radial bins
  long smax = 0;                   // (N/2)^2, first s without a bin
  const std::int8_t *bin_of_s = nullptr;  // host or device copy

  // Bin of the mode with array indices (kx, ky, kz) in [0, N) (kx in
  // [0, N/2] for the half spectrum): -1 if it belongs to no bin
  SHELLBINS_FUNCTION int bin(int kx, int ky, int kz) const {
    const long mx = (kx <= half) ? kx : kx - N;
    const long my = (ky <= half) ? ky : ky - N;
    const long mz = (kz <= half) ? kz : kz - N;
    const long s = mx * mx + my * my + mz * mz;
    return (s < smax) ? bin_of_s[s] : -1;
  }

  // Same for the flat half-spectrum index idx = (kz N + ky) nxh + kx
  SHELLBINS_FUNCTION int bin(std::size_t idx) const {
    const int kx = static_cast<int>(idx % nxh);
    const std::size_t r = idx / nxh;
    return bin(kx, static_cast<int>(r % N), static_cast<int>(r / N));
  }

  // Weight of a half-spectrum mode in a sum over all of k-space: modes with
  // 0 < kx < N/2 stand for themselves and their mirror -k
  SHELLBINS_FUNCTION double weight(int kx) const {
    return (kx > 0 && kx < half) ? 2.0 : 1.0;
  }
  SHELLBINS_FUNCTION double weight(std::size_t idx) const {
    return weight(static_cast<int>(idx % nxh));
  }
};

class ShellBinTable {
public:
  ShellBinTable() = default;

  // Build the edges and the table for an N^3 lattice
  explicit ShellBinTable(int N) : N_(N) {
    const double ratio = std::pow(10.0, 1.0 / 20.0);
    const double kNyq = 0.5 * N;          // pi/a in units of k_f

    // Edges in units of k_f: the exact shells, then 20 per decade
    const int exact_n2[] = {1, 2, 3, 4, 5, 6, 8, 9, 10};
    edges_.push_back(0.5);
    for (int n2 : exact_n2) edges_.push_back(std::sqrt(n2 + 0.5));

    // Log part: multiply by ratio up to the Nyquist edge
    double edge = edges_.back() * ratio;
    while (edge < kNyq) {
      edges_.push_back(edge);
      edge *= ratio;
    }
    edges_.push_back(kNyq);

    // Merge the final bin if it is narrower than half a log step
    if (edges_.size() >= 3) {
      const double last = edges_[edges_.size() - 1];
      const double prev = edges_[edges_.size() - 2];
      if (last / prev < std::sqrt(ratio)) edges_.erase(edges_.end() - 2);
    }

    // Number of bins
    nbins_ = static_cast<int>(edges_.size()) - 1;

    // One byte per s = |m|^2 < (N/2)^2: compare s with the squared edges
    const long smax = static_cast<long>(N / 2) * (N / 2);
    table_.assign(smax, -1);

    // Walk up in s, advancing the bin when s passes the next squared edge
    int b = -1;
    for (long s = 0; s < smax; s++) {
      while (b + 1 <= nbins_ - 1 && s >= edges_[b + 1] * edges_[b + 1]) b++;
      table_[s] = (s >= edges_[0] * edges_[0]) ? static_cast<std::int8_t>(b) : -1;
    }
  }

  int nbins() const { return nbins_; }

  // Edges in units of the lattice wave number: multiply by k_f
  const std::vector<double> &edges_kf() const { return edges_; }

  // Value view of the host table
  ShellBins host() const { return make(table_.data()); }

#ifdef SFGPU_KOKKOS
  // Value view of the device table, copied to the device on first use (after
  // Kokkos is initialised)
  ShellBins device() const {
    if (dev_.data() == nullptr) {

      // Allocate on the device, fill a host mirror, copy
      dev_ = Kokkos::View<std::int8_t *>("bin_of_s", table_.size());
      auto h = Kokkos::create_mirror_view(dev_);
      for (std::size_t s = 0; s < table_.size(); s++) h(s) = table_[s];
      Kokkos::deep_copy(dev_, h);
    }
    return make(dev_.data());
  }
#endif

  // Mode count per bin (full k-space weight) and mean |k| per bin, from one
  // pass over the half spectrum in storage order (kf = 2 pi/(N a))
  void shells(double kf, std::vector<double> &Nshell,
              std::vector<double> &kmean) const {
    const ShellBins sb = host();
    Nshell.assign(nbins_, 0.0);
    kmean.assign(nbins_, 0.0);

    // Weighted mode count and |k| sum per bin
    const int half = N_ / 2;
    for (int kz = 0; kz < N_; kz++) {
      const int mz = (kz <= half) ? kz : kz - N_;
      for (int ky = 0; ky < N_; ky++) {
        const int my = (ky <= half) ? ky : ky - N_;
        for (int kx = 0; kx < sb.nxh; kx++) {
          const int b = sb.bin(kx, ky, kz);
          if (b < 0) continue;
          const double km =
              kf * std::sqrt(static_cast<double>(kx * kx + my * my + mz * mz));
          Nshell[b] += sb.weight(kx);
          kmean[b] += sb.weight(kx) * km;
        }
      }
    }

    // Mean |k| per bin
    for (int b = 0; b < nbins_; b++)
      if (Nshell[b] > 0.0) kmean[b] /= Nshell[b];
  }

private:
  ShellBins make(const std::int8_t *p) const {
    ShellBins sb;
    sb.N = N_;
    sb.half = N_ / 2;
    sb.nxh = N_ / 2 + 1;
    sb.nbins = nbins_;
    sb.smax = static_cast<long>(N_ / 2) * (N_ / 2);
    sb.bin_of_s = p;
    return sb;
  }

  int N_ = 0;
  int nbins_ = 0;
  std::vector<double> edges_;
  std::vector<std::int8_t> table_;
#ifdef SFGPU_KOKKOS
  mutable Kokkos::View<std::int8_t *> dev_;
#endif
};

#endif
