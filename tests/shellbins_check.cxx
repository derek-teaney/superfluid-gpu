// Check of ShellBins against the former per-mode bin map of Measurer
// (field_bin_map, field_weight, field_kmag; code e97a75e, measurer.h).
// For every mode of the half spectrum: same bin and same weight; per bin:
// Nshell and mean |k| identical to the last bit. Host only, no Kokkos:
//
//   g++ -O2 -std=c++17 -I src tests/shellbins_check.cxx -o shellbins_check
//   ./shellbins_check 64 128 512
//
// Prints PASS/FAIL per N.
#include "ShellBins.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// The former construction, transcribed (a = 1)
static void old_map(int N, std::vector<int> &map, std::vector<double> &weight,
                    std::vector<double> &Nshell, std::vector<double> &kbins,
                    int &nbins) {
  const double a_lat = 1.0;
  const double kf = 2.0 * M_PI / (N * a_lat);
  const double kNyq = M_PI / a_lat;
  const double ratio = pow(10.0, 1.0 / 20.0);
  std::vector<double> e;
  const int exact_n2[] = {1, 2, 3, 4, 5, 6, 8, 9, 10};
  e.push_back(0.5 * kf);
  for (int n2 : exact_n2) e.push_back(sqrt(n2 + 0.5) * kf);
  double edge = e.back() * ratio;
  while (edge < kNyq) {
    e.push_back(edge);
    edge *= ratio;
  }
  e.push_back(kNyq);
  if (e.size() >= 3) {
    const double last = e[e.size() - 1], prev = e[e.size() - 2];
    if (last / prev < sqrt(ratio)) e.erase(e.end() - 2);
  }
  nbins = static_cast<int>(e.size()) - 1;

  // per-mode map, as in the Measurer constructor
  const int nxh = N / 2 + 1, half = N / 2;
  const size_t nhalf = static_cast<size_t>(N) * N * nxh;
  map.resize(nhalf);
  weight.resize(nhalf);
  std::vector<double> kmag(nhalf);
  for (int kz = 0; kz < N; kz++) {
    const int mz = (kz <= half) ? kz : kz - N;
    for (int ky = 0; ky < N; ky++) {
      const int my = (ky <= half) ? ky : ky - N;
      for (int kx = 0; kx < nxh; kx++) {
        const size_t idx = (static_cast<size_t>(kz) * N + ky) * nxh + kx;
        const double km =
            kf * sqrt(static_cast<double>(kx * kx + my * my + mz * mz));
        kmag[idx] = km;
        int b = -1;
        if (km >= e[0] && km < e[nbins]) {
          int lo = 0, hi = nbins;
          while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (km >= e[mid]) lo = mid; else hi = mid;
          }
          b = lo;
        }
        map[idx] = b;
        weight[idx] = (kx > 0 && kx < half) ? 2.0 : 1.0;
      }
    }
  }
  Nshell.assign(nbins, 0.0);
  kbins.assign(nbins, 0.0);
  for (size_t idx = 0; idx < nhalf; idx++) {
    const int b = map[idx];
    if (b >= 0) {
      Nshell[b] += weight[idx];
      kbins[b] += weight[idx] * kmag[idx];
    }
  }
  for (int b = 0; b < nbins; b++)
    if (Nshell[b] > 0.0) kbins[b] /= Nshell[b];
}

int main(int argc, char **argv) {
  int fails = 0;
  for (int i = 1; i < argc; i++) {
    const int N = std::atoi(argv[i]);

    // former map
    std::vector<int> map;
    std::vector<double> w, Ns, kb;
    int nb_old;
    old_map(N, map, w, Ns, kb, nb_old);

    // new table
    ShellBinTable t(N);
    const ShellBins sb = t.host();
    std::vector<double> Ns2, kb2;
    t.shells(2.0 * M_PI / N, Ns2, kb2);

    // every mode: bin and weight
    size_t nbad = 0, nbadw = 0;
    for (size_t idx = 0; idx < map.size(); idx++) {
      if (sb.bin(idx) != map[idx]) {
        if (nbad < 5) std::printf("  N=%d idx=%zu old bin %d new %d\n", N, idx, map[idx], sb.bin(idx));
        nbad++;
      }
      if (sb.weight(idx) != w[idx]) nbadw++;
    }

    // per bin: exact equality
    size_t nbadN = 0, nbadk = 0;
    if (t.nbins() == nb_old) {
      for (int b = 0; b < nb_old; b++) {
        if (Ns2[b] != Ns[b]) nbadN++;
        if (kb2[b] != kb[b]) nbadk++;
      }
    }
    const bool ok = (t.nbins() == nb_old) && !nbad && !nbadw && !nbadN && !nbadk;
    std::printf("N=%d: %zu modes, nbins old %d new %d, bin mismatches %zu, weight %zu, "
                "Nshell %zu, kbins %zu, table %ld bytes: %s\n",
                N, map.size(), nb_old, t.nbins(), nbad, nbadw, nbadN, nbadk,
                static_cast<long>(sb.smax), ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  return fails ? 1 : 0;
}
