// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "ChargeKick.h"
#include "MeasureKernels.h"

#include <stdexcept>

// -----------------------------------------------------------------------
// Observable interface
// -----------------------------------------------------------------------

void ChargeKick::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;
  fb = &ctx.bins;
  const auto &ah = model->data.ahandler;
  const size_t nb = static_cast<size_t>(fb->nbins);
  const size_t nflow = ah.kick_flow_l2.size();

  // Time and eps; bins and norms
  std::array<size_t, 1> NN1{1};
  time_ds = out.dataset<1>(NN1, "kick_time");
  eps_ds = out.dataset<1>(NN1, "kick_eps");
  NN1 = {nb};
  kbins_ds = out.dataset<1>(NN1, "kick_kbins");
  nshell_ds = out.dataset<1>(NN1, "kick_Nshell");
  std::array<size_t, 2> K2{2, nb};
  N_ds = out.dataset<2>(K2, "kick_N");

  // Charge response
  K2 = {4, nb};
  X_ds = out.dataset<2>(K2, "kick_X");

  // Twist response, bare and flowed
  if (ah.kick_twist) {
    K2 = {2, nb};
    XT0_ds = out.dataset<2>(K2, "kick_XT0");
    if (nflow > 0) {
      K2 = {2 * nflow, nb};
      XT_ds = out.dataset<2>(K2, "kick_XT");
      NN1 = {nflow};
      Z_ds = out.dataset<1>(NN1, "kick_Z");
      l2_ds = out.dataset<1>(NN1, "kick_l2");
    }
  }
}

void ChargeKick::measure(MeasureContext &ctx, Vec field) {
  xf = &ctx.fft();

  // The first measurement is the initial state: keep its charges
  if (!started_) {
    setupChargeKick(&field, eps_);
    started_ = true;
  }
  measure_charge_kick(&field);
}

void ChargeKick::write(Output &out, const std::string &prefix) {
  (void)out;
  (void)prefix;
  const auto &ah = model->data.ahandler;

  // eps, bins, norms and flow lengths once
  if (!static_written) {
    eps_ds->row[0] = kick_eps;
    eps_ds->fill();
    kbins_ds->row = fb->kbins;
    kbins_ds->fill();
    nshell_ds->row = fb->Nshell;
    nshell_ds->fill();
    N_ds->row = kick_N;
    N_ds->fill();
    if (l2_ds) {
      l2_ds->row = ah.kick_flow_l2;
      l2_ds->fill();
    }
    static_written = true;
  }

  // Time and the responses
  time_ds->row[0] = model->data.atime.t();
  time_ds->fill();
  X_ds->row = kick_X;
  X_ds->fill();
  if (XT0_ds) {
    XT0_ds->row = kick_XT0;
    XT0_ds->fill();
  }
  if (XT_ds) {
    XT_ds->row = kick_XT;
    XT_ds->fill();
    Z_ds->row = kick_Z;
    Z_ds->fill();
  }
}

// -----------------------------------------------------------------------
// Charge kick: response of the charges and of the twist to a small random
// initial charge (see ChargeKick.h). All the work
// after the gathers is done on rank 0's GPU on the full periodic lattice, so
// the flow and the twist of the flowed field need no further communication.
// -----------------------------------------------------------------------
#ifdef SFGPU_CUFFT
using KickRange = Kokkos::RangePolicy<Kokkos::IndexType<size_t>>;

// out(b) += scale * weight * Re[f(k) g(k)*] over the box of the spectra
static void kick_corr_kokkos(const cufftDoubleComplex *f,
                             const cufftDoubleComplex *g, const SpecBox box,
                             double scale, const ShellBins sb,
                             const Kokkos::View<double *> &out) {
  Kokkos::parallel_for(
      "KickCorr", KickRange(0, box.size()), KOKKOS_LAMBDA(size_t idx) {
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        const int b = sb.bin(kx, ky, kz);
        if (b < 0) return;
        const cufftDoubleComplex zf = f[idx];
        const cufftDoubleComplex zg = g[idx];
        Kokkos::atomic_add(&out(b), box.weight(kx) * scale *
                                        (zf.x * zg.x + zf.y * zg.y));
      });
  Kokkos::fence();
}

// dst = src * factor (half spectrum)
static void kick_scale_kokkos(const cufftDoubleComplex *src,
                              cufftDoubleComplex *dst, size_t nmodes,
                              double factor) {
  Kokkos::parallel_for(
      "KickScale", KickRange(0, nmodes), KOKKOS_LAMBDA(size_t idx) {
        dst[idx].x = src[idx].x * factor;
        dst[idx].y = src[idx].y * factor;
      });
  Kokkos::fence();
}

// u_a /= |u| at every site (four fields of ntot values one after the other)
static void kick_normalize_kokkos(double *u, size_t ntot) {
  Kokkos::parallel_for(
      "KickNormalize", KickRange(0, ntot), KOKKOS_LAMBDA(size_t x) {
        // |u|^2 at this site
        double r2 = 0.;
        for (int a = 0; a < 4; a++) r2 += u[a * ntot + x] * u[a * ntot + x];

        // Divide by |u| (sites with u = 0 stay 0)
        if (r2 > 0.) {
          const double inv = 1. / Kokkos::sqrt(r2);
          for (int a = 0; a < 4; a++) u[a * ntot + x] *= inv;
        }
      });
  Kokkos::fence();
}

// <u.u>, volume average
static double kick_norm2_kokkos(const double *u, size_t ntot) {
  double sum = 0.;
  Kokkos::parallel_reduce(
      "KickNorm2", KickRange(0, ntot),
      KOKKOS_LAMBDA(size_t x, double &acc) {
        for (int a = 0; a < 4; a++) acc += u[a * ntot + x] * u[a * ntot + x];
      },
      sum);
  return sum / static_cast<double>(ntot);
}

// Twist of u for charge c on the periodic N^3 lattice (natural ordering
// x = i + N j + N^2 k), lattice spacing 1: the ideal-step rate of rho_c at
// H = 0 with phi -> u (see Stepper.cxx, IdealPV2::step_no_reject)
static void kick_twist_kokkos(const double *u, double *T, size_t N, int c) {
  const size_t ntot = N * N * N;

  // Which pair of field components (a, b) the charge c rotates
  int a, b;
  if (c < 3) {
    a = 0;
    b = c + 1;
  } else {
    const int s = c - 3;
    a = 1 + (s + 1) % 3;
    b = 1 + (s + 2) % 3;
  }
  const double *ua = u + a * ntot;
  const double *ub = u + b * ntot;

  Kokkos::parallel_for(
      "KickTwist", KickRange(0, ntot), KOKKOS_LAMBDA(size_t x) {
        // Site indices and the six periodic neighbours
        const size_t i = x % N, j = (x / N) % N, k = x / (N * N);
        const size_t ip = (i + 1) % N, im = (i + N - 1) % N;
        const size_t jp = (j + 1) % N, jm = (j + N - 1) % N;
        const size_t kp = (k + 1) % N, km = (k + N - 1) % N;
        const size_t xs[6] = {ip + N * j + N * N * k, im + N * j + N * N * k,
                              i + N * jp + N * N * k, i + N * jm + N * N * k,
                              i + N * j + N * N * kp, i + N * j + N * N * km};

        // Lattice Laplacians of u_a and u_b
        double la = -6. * ua[x], lb = -6. * ub[x];
        for (int d = 0; d < 6; d++) {
          la += ua[xs[d]];
          lb += ub[xs[d]];
        }

        // Twist: the ideal-step rate of rho_c with phi -> u
        T[x] = ua[x] * lb - ub[x] * la;
      });
  Kokkos::fence();
}
#endif

// Component c of the solution to rank 0 in natural ordering, copied into
// the device buffer dst (rank 0 only). Collective.
void ChargeKick::kickGatherComponent(Vec *solution, PetscInt c, double *dst) {
  // Component c to rank 0 (all ranks take part), copied into dst there
  get_field_component(model->domain, *solution, c, xf->block());
#ifdef SFGPU_CUFFT
  xf->gather_to(dst);
#else
  (void)dst;
#endif
}

#ifdef SFGPU_CUFFT
// work = ft / ntot for |k| < kmax, 0 otherwise, over the box of the spectrum
static void kick_bandlimit_kokkos(const cufftDoubleComplex *ft,
                                  cufftDoubleComplex *work, const SpecBox box,
                                  double kmax) {
  const int N = box.N;
  const double inv_ntot = 1. / (static_cast<double>(N) * N * N);
  const double kf = 2. * Kokkos::numbers::pi_v<double> / N;
  Kokkos::parallel_for(
      "KickBandLimit", KickRange(0, box.size()), KOKKOS_LAMBDA(size_t idx) {
        // Integer wave vector of this mode
        int kx, ky, kz;
        box.mode(idx, kx, ky, kz);
        const double nx = (kx <= N / 2) ? kx : (double)kx - (double)N,
                     ny = (ky <= N / 2) ? ky : (double)ky - (double)N,
                     nz = (kz <= N / 2) ? kz : (double)kz - (double)N;
        const double k = kf * Kokkos::sqrt(nx * nx + ny * ny + nz * nz);

        // Keep (and normalise for the inverse FFT) or drop
        const double f = (k < kmax) ? inv_ntot : 0.;
        work[idx].x = ft[idx].x * f;
        work[idx].y = ft[idx].y * f;
      });
  Kokkos::fence();
}
#endif

void band_limit_charges(MeasureContext &ctx, Vec *solution, double kmax) {
#ifndef SFGPU_CUFFT
  (void)ctx;
  (void)solution;
  (void)kmax;
  throw std::runtime_error("charge_kick_kmax needs the cuFFT build");
#else
  Transform3D *xf = &ctx.fft();
  DM &da = ctx.model->domain;
  for (int c = 0; c < 6; c++) {
    // Charge c to rank 0 and its spectrum
    const PetscInt comp = ModelAData::OffsetA + c;
    get_field_component(da, *solution, comp, xf->block());
    const Transform3D::Spectrum ft = xf->forward();

    // Drop |k| >= kmax (this rank's box), transform back and return to the
    // solution
    Transform3D::Buffer w;
    if (!xf->device()) {
      throw std::runtime_error("charge_kick_kmax: field not on the device");
    }
    if (ft.box.size() > 0) {
      w = xf->work();
      kick_bandlimit_kokkos(ft.dev, w.dev, ft.box, kmax);
    }
    xf->inverse_to_scratch(w);
    set_field_component(da, *solution, comp, xf->block());
  }
#endif
}

void ChargeKick::freeChargeKick() {
#ifdef SFGPU_CUFFT
  for (cufftDoubleComplex **p : {&d_kick_eta, &d_kick_nk}) {
    if (*p) cudaFree(*p);
    *p = nullptr;
  }
  for (double **p : {&d_kick_u, &d_kick_T}) {
    if (*p) cudaFree(*p);
    *p = nullptr;
  }
#endif
}

void ChargeKick::setupChargeKick(Vec *solution, double eps) {
#ifndef SFGPU_CUFFT
  (void)solution;
  (void)eps;
  throw std::runtime_error("charge kick diagnostics need the cuFFT build");
#else
  if (eps == 0.) {
    throw std::runtime_error("charge kick: charge_amplitude must not be 0");
  }
  freeChargeKick();
  kick_eps = eps;

  // Output arrays
  const auto &ah = model->data.ahandler;
  const int nb = fb->nbins;
  const size_t nflow = ah.kick_flow_l2.size();
  kick_N.assign(2 * nb, 0.);
  kick_X.assign(4 * nb, 0.);
  kick_XT0.assign(2 * nb, 0.);
  kick_XT.assign(2 * nflow * nb, 0.);
  kick_Z.assign(nflow, 0.);

  // Device buffers on rank 0: eta and one real field always; for the twist
  // also the unit field, its spectra and a work spectrum
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  const size_t ntot = static_cast<size_t>(N) * N * N;
  // The kick works on full volumes on rank 0: whole half spectra there
  const SpecBox kbox = SpecBox::whole_half(N);
  const size_t nmodes = (rank == 0) ? kbox.size() : 0;
  if (rank == 0) {
    bool ok = cudaMalloc(&d_kick_eta, 6 * nmodes * sizeof(cufftDoubleComplex)) ==
                  cudaSuccess &&
              cudaMalloc(&d_kick_T, ntot * sizeof(double)) == cudaSuccess;
    if (ah.kick_twist) {
      ok = ok &&
           cudaMalloc(&d_kick_nk, 4 * nmodes * sizeof(cufftDoubleComplex)) ==
               cudaSuccess &&
           cudaMalloc(&d_kick_u, 4 * ntot * sizeof(double)) == cudaSuccess;
    }
    if (!ok) {
      throw std::runtime_error("charge kick: cudaMalloc failed (memory)");
    }
  }
  // eta_c(k) = rho_c(k, 0)/eps for the six charges, and the norms kick_N
  const double scale = 1. / (static_cast<double>(ntot) * ntot);
  for (int c = 0; c < 6; c++) {
    kickGatherComponent(solution, ModelAData::OffsetA + c, d_kick_T);
    if (rank == 0) {
      const cufftDoubleComplex *ft = xf->forward(d_kick_T).dev;
      kick_scale_kokkos(ft, d_kick_eta + c * nmodes, nmodes, 1. / eps);

      Kokkos::View<double *> out("kickN", nb);
      kick_corr_kokkos(d_kick_eta + c * nmodes, d_kick_eta + c * nmodes,
                       kbox, scale, fb->table.device(), out);
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
      for (int b = 0; b < nb; b++) kick_N[(c < 3 ? 0 : 1) * nb + b] += h(b);
    }
  }
#endif
}

void ChargeKick::measure_charge_kick(Vec *solution) {
#ifndef SFGPU_CUFFT
  (void)solution;
  throw std::runtime_error("charge kick diagnostics need the cuFFT build");
#else
  if (kick_eps == 0.) {
    throw std::runtime_error("charge kick: setupChargeKick was not called");
  }
  const auto &ah = model->data.ahandler;
  const int nb = fb->nbins;
  const size_t nflow = ah.kick_flow_l2.size();
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  const size_t ntot = static_cast<size_t>(N) * N * N;
  const SpecBox kbox = SpecBox::whole_half(N);  // full volumes on rank 0
  const size_t nmodes = (rank == 0) ? kbox.size() : 0;
  const double scale = 1. / (static_cast<double>(ntot) * ntot);
  std::fill(kick_X.begin(), kick_X.end(), 0.);
  std::fill(kick_XT0.begin(), kick_XT0.end(), 0.);
  std::fill(kick_XT.begin(), kick_XT.end(), 0.);
  std::fill(kick_Z.begin(), kick_Z.end(), 0.);

  // out[row * nb + b] += corr(f, eta_c)
  auto corr_into = [&](const cufftDoubleComplex *f, int c,
                       std::vector<double> &out, size_t row) {
    Kokkos::View<double *> v("kickX", nb);
    kick_corr_kokkos(f, d_kick_eta + c * nmodes, kbox, scale,
                     fb->table.device(), v);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    for (int b = 0; b < nb; b++) out[row * nb + b] += h(b);
  };

  // 1. Charge response: diagonal (rows 0, 1) and axial-vector cross terms
  //    (row 2: response in A_l to the kick in V_l; row 3: the reverse)
  for (int c = 0; c < 6; c++) {
    kickGatherComponent(solution, ModelAData::OffsetA + c, d_kick_T);
    if (rank == 0) {
      const cufftDoubleComplex *ft = xf->forward(d_kick_T).dev;
      corr_into(ft, c, kick_X, c < 3 ? 0 : 1);
      corr_into(ft, c < 3 ? c + 3 : c - 3, kick_X, c < 3 ? 2 : 3);
    }
  }
  if (!ah.kick_twist) return;

  // 2. Unit field n on rank 0, bare twist
  for (int a = 0; a < ModelAData::Nphi; a++) {
    kickGatherComponent(solution, a, rank == 0 ? d_kick_u + a * ntot : nullptr);
  }
  if (rank != 0) return;
  kick_normalize_kokkos(d_kick_u, ntot);
  for (int c = 0; c < 6; c++) {
    kick_twist_kokkos(d_kick_u, d_kick_T, N, c);
    corr_into(xf->forward(d_kick_T).dev, c, kick_XT0, c < 3 ? 0 : 1);
  }
  if (nflow == 0) return;

  // 3. Flowed field u(k) = exp(-l2 khat^2/2) n(k), its norm and twist
  for (int a = 0; a < ModelAData::Nphi; a++) {
    const cufftDoubleComplex *ft = xf->forward(d_kick_u + a * ntot).dev;
    cudaMemcpy(d_kick_nk + a * nmodes, ft, nmodes * sizeof(cufftDoubleComplex),
               cudaMemcpyDeviceToDevice);
  }
  const auto &data = model->data;
  const std::vector<double> lx = laplacian_1d(N, data.hX());
  const std::vector<double> ly = laplacian_1d(N, data.hY());
  const std::vector<double> lz = laplacian_1d(N, data.hZ());
  cufftDoubleComplex *work = xf->work().dev;
  for (size_t l = 0; l < nflow; l++) {
    for (int a = 0; a < ModelAData::Nphi; a++) {
      decay_spectrum_kokkos(d_kick_nk + a * nmodes, work, kbox, lx, ly, lz,
                            0.5 * ah.kick_flow_l2[l], 0.,
                            1. / static_cast<double>(ntot));
      xf->inverse(work, d_kick_u + a * ntot);
    }
    kick_Z[l] = kick_norm2_kokkos(d_kick_u, ntot);
    for (int c = 0; c < 6; c++) {
      kick_twist_kokkos(d_kick_u, d_kick_T, N, c);
      corr_into(xf->forward(d_kick_T).dev, c, kick_XT,
                2 * l + (c < 3 ? 0 : 1));
    }
  }
#endif
}
