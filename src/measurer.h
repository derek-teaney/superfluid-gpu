#ifndef MEASURER
#define MEASURER

#include "ModelA.h"
#include "ShellBins.h"
#include "Transform3D.h"
#include "nvector.h"
#include <array>
#include <complex>
#include <fftw3.h>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef SFGPU_CUFFT
#include <cufft.h>
#endif

////////////////////////////////////////////////////////////////////////
// Class to compute the fourier transform of the 1d array. The fourier transform
// is defined as 1/N \sum_x e^{ikx} W(x) = W(k) where W(x) is the array of size
// N and W(k) is the complex array of size N/2 + 1
class measurer_fft {

private:
  // Create the storage space for the plan
  std::vector<double> in_ptr;
  std::vector<std::complex<double>> out_ptr;
  fftw_plan plan;

public:
  measurer_fft(const size_t N) : in_ptr(N, 0.), out_ptr(N / 2 + 1, 0.) {
    // Create the plane for the fourier transform
    plan = fftw_plan_dft_r2c_1d(
        N, in_ptr.data(), reinterpret_cast<fftw_complex *>(out_ptr.data()),
        FFTW_MEASURE);
  }
  ~measurer_fft() { fftw_destroy_plan(plan); }

  void execute_row(double *in, std::complex<double> *out) {
    for (size_t i = 0; i < in_ptr.size(); i++) {
      in_ptr[i] = in[i];
    }
    fftw_execute(plan);
    for (size_t i = 0; i < out_ptr.size(); i++) {
      out[i] = out_ptr[i] / static_cast<double>(in_ptr.size());
    }
  }

  // Compute the fourier transform of an array in
  void execute(nvector<double, 2> &in, nvector<std::complex<double>, 2> &out) {
    for (size_t i = 0; i < in.N[0]; i++) {
      execute_row(&in(i, 0), &out(i, 0));
    }
  }
};

////////////////////////////////////////////////////////////////////////
// Computes slices of the fields and their fourier transforms
//
// The fields are labelled by U = phi, A, V, and phi2 and hence has dimensions
// NObs = Nphi +  NA +  NV  + 1 respectively.  The field phi2 is the square of
// the  field phi_a.
//
// Our fourier transform conventions are  (1/N_x) \sum_x e^{ikx} W(x) = W(k)
// where W(x)  is the average of the fields over the y and z directions, i.e.
// W(x) = 1/N_y * 1/N_z \sum_{y,z} U(x,y,z)
//
// The array wallX has dimensions NObs x N and contains the slices of the fields
// in the x direction. The array wallX_k has dimensions NObs x N/2 + 1 and
// contains the fourier transform of the slices of the fields in the x
// direction.
//
// The fields are rotated in the direction of the vev and the rotated fields are
// stored in the array wallX_rotated. The array wallXPhase has dimensions
// NObsPhase x N and contains the slices of the fields in the x direction of the
// rotated fields.  Finally the array wallXPhase_k has dimensions NObsPhase x
// N/2 + 1 and contains the fourier transform of the slices of the fields in the
// x direction of the rotated fields.
//
// The rotated fields are define as follows: The zero mode of the field phi
// defines a unit four vector n_a. The rotated fields are defined as follows:
//
// sigma = n_a phi_a,
// pi_b = phi_a - sigma n_b,
// A_a = rho_{ab} n_b,
// V_a = rhotilde_{ab} n_b,
// phi2.
//
// Here rho_{ab} is the field A_a and V_a are the
// axial and vector densities respectively and rhotilde_{ab} is the dual of the
// field rho_{ab}, i.e. multiplied by the epsilon tensor epsilon_{abcd} which
// swaps the vector and axial vector pieces.  Thus the dimension of the rotated
// fields is NObsPhase = 3*Nphi + 2 where Nphi is the number of scalar fields.
class Measurer {
public:
  // Arrays of size Nobs contain X=(phi[1..Nphi], q[1...Nq], phi2)
  static const PetscInt NObs =
      ModelAData::Nphi + ModelAData::NA + ModelAData::NV + 1;

  // Scalar data this is k=0 mode by itself
  static const PetscInt NScalars = NObs;
  std::vector<PetscScalar> OAverage;

  // Total energy of the ideal (Hamiltonian) sector,
  //   E = sum_x [ (A^2 + V^2) / (2 chi) + (grad phi)^2 / 2 - H phi_0 ],
  // with forward differences for grad phi. In superfluid mode H is the
  // effective field H * sigma/f used by the ideal step. Valid on rank 0 only.
  PetscScalar energy = 0.;
  // Volume averages of n_0^p, p = 1..4, n = phi/|phi| (rank 0 after the
  // reduction), and the site histogram of n_0 on [-1, 1] normalised as a
  // probability density (see computeN0Stats)
  std::vector<double> n0moments = std::vector<double>(4, 0.);
  std::vector<double> n0hist;
  // <n_0 A^2>/chi^2 and <n_0 (grad n)^2> (see computeN0Relation)
  std::vector<double> n0relation = std::vector<double>(2, 0.);

  // Spherically-averaged Fourier readout of the topological charge density
  // q(x) of the O(4) field (see computeTopChargeFourier in measurer.cxx).
  int NtopchargeBins = 0;
  double topcharge_dk = 0.;             // radial bin width = 2*pi/L
  std::vector<double> topcharge_Sk;     // S(k) = <|qtilde|^2> per radial shell
  std::vector<double> topcharge_kbins;  // |k| bin centers, = m*dk
  std::vector<double> topcharge_Nshell; // number of modes per shell
  std::complex<double> topcharge_zero{0., 0.}; // qtilde(k=0), DC component

  // Radially binned 3D power spectra of phi_a(x) and the locally-rotated
  // A_a(x) = contract_rho(n(x), rho(x))[a] with n(x) = phi(x)/|phi(x)|,
  // matching computeSliceAveragePhase.  Uses hybrid exact/log binning: one
  // bin per lattice shell |n|^2 = 1..10, then 20 bins per decade up to k_Nyq.
  // All quantities are traces over the internal index a.
  // Convention: f(k) = (1/N^3) Σ_x e^{-ikx} f(x), matching wallX_k.
  int NFieldBins = 0;
  std::vector<double> field_bin_edges; // NFieldBins+1 edges in |k|
  std::vector<double> field_kbins;    // mean |k| per bin (from mode sum)
  std::vector<double> field_Nshell;   // mode count per bin (full k-space weight)
  std::vector<double> field_Pphi;     // mean |phi(k)|^2 per bin, summed over a
  std::vector<double> field_PAA;      // mean |A(k)|^2 per bin, summed over a
  std::vector<double> field_ReC;      // mean Re[phi_a(k) A_a(k)*] per bin
  std::vector<double> field_PVV;      // mean |V_a(k)|^2 per bin (only with
                                      // vector_spectra)

  // Fixed-frame spectra (fixed_frame_spectra), same bins and convention, mean
  // per mode and per component: phi_0 (along H); the transverse phi_1..3;
  // the stored axial charges rho_0i (A_i, i = 1..3) and vector charges
  // (V_i); Re[A_i(k) V_i(k)*] summed over like index
  std::vector<double> fixed_Pphi0;
  std::vector<double> fixed_PphiT;
  std::vector<double> fixed_PA;
  std::vector<double> fixed_PV;
  std::vector<double> fixed_ReAV;

  // Charge-kick diagnostics (setupChargeKick, measure_charge_kick), binned
  // like the field spectra; each entry is sum over the shell of
  // weight * Re[f(k) eta_c(k)*] / N^6 (no division by the mode count), with
  // eta_c = initial charge c divided by kick_eps (c = 0..2 axial, 3..5 vector).
  double kick_eps = 0.;
  std::vector<double> kick_N;   // 2 x nb: sum |eta|^2, axial and vector
  std::vector<double> kick_X;   // 4 x nb: rho_A.eta_A, rho_V.eta_V,
                                //         rho_A.eta_V, rho_V.eta_A
  std::vector<double> kick_XT0; // 2 x nb: T_A[n].eta_A, T_V[n].eta_V
  std::vector<double> kick_XT;  // (2 Nflow) x nb: the same for each flowed u
  std::vector<double> kick_Z;   // Nflow: <u.u> of the flowed unit field

  // Radial bins of the field spectra and the kick correlations, computed
  // per mode on the fly from a one-byte table indexed by |n|^2 (ShellBins.h)
  ShellBinTable field_bins;

  // First dimension is NObs, last is spatial index x=0...N
  nvector<PetscScalar, 2> wallX;
  nvector<PetscScalar, 2> wallY;
  nvector<PetscScalar, 2> wallZ;

  // First dimension is NObs, last dimension is fourier index k=0..N/2+1
  nvector<std::complex<double>, 2> wallX_k;
  nvector<std::complex<double>, 2> wallY_k;
  nvector<std::complex<double>, 2> wallZ_k;

  // First dimension is NObsRotated, last dimension is fourier index.
  // Array of size NobsRotate contains XPhase = (sigma, pi[1..Nphi],
  // q[1..2*Nphi], phi2)
  static const PetscInt NObsRotated = 3 * ModelAData::Nphi + 2;
  nvector<std::complex<double>, 2> wallX_k_rotated;
  nvector<std::complex<double>, 2> wallY_k_rotated;
  nvector<std::complex<double>, 2> wallZ_k_rotated;

  // Array of size NobsPhase contains XPhase = (sigma, pi[1..Nphi],
  // q[1..2*Nphi], phi2)
  // The first dimension is NObsPhase, the second domenions is the spatial index
  static const PetscInt NObsPhase = 3 * ModelAData::Nphi + 2;
  nvector<PetscScalar, 2> wallXPhase;
  nvector<PetscScalar, 2> wallYPhase;
  nvector<PetscScalar, 2> wallZPhase;

  // First dimension is NObsPhase, last dimension is the fourier index 0..N/2+1
  nvector<std::complex<double>, 2> wallXPhase_k;
  nvector<std::complex<double>, 2> wallYPhase_k;
  nvector<std::complex<double>, 2> wallZPhase_k;

public:
  Measurer(ModelA *ptr) : model(ptr) {
    N = model->data.NX;
    if (model->data.NX != model->data.NY || model->data.NX != model->data.NZ) {
      PetscPrintf(
          PETSC_COMM_WORLD,
          "Nx, Ny, and Nz must be equal for the correlation analysis to work");
      throw(
          "Nx, Ny, and Nz must be equal for the correlation analysis to work");
    }

    // Only need the fft for derived observables
    int rank = -1;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    if (rank == 0) {
       fftw = std::make_unique<measurer_fft>(N);
    }


    wallX.resize(NObs, N);
    wallY.resize(NObs, N);
    wallZ.resize(NObs, N);

    wallX_k.resize(NObs, N / 2 + 1);
    wallY_k.resize(NObs, N / 2 + 1);
    wallZ_k.resize(NObs, N / 2 + 1);

    wallX_k_rotated.resize(NObsRotated, N / 2 + 1);
    wallY_k_rotated.resize(NObsRotated, N / 2 + 1);
    wallZ_k_rotated.resize(NObsRotated, N / 2 + 1);

    wallXPhase.resize(NObsPhase, N);
    wallYPhase.resize(NObsPhase, N);
    wallZPhase.resize(NObsPhase, N);

    wallXPhase_k.resize(NObsPhase, N / 2 + 1);
    wallYPhase_k.resize(NObsPhase, N / 2 + 1);
    wallZPhase_k.resize(NObsPhase, N / 2 + 1);

    // Set up the radial binning for the spherically averaged topological
    // charge spectrum.  The bin width is the reciprocal-lattice spacing
    // dk = 2*pi/L (LX == LY == LZ here since NX == NY == NZ).  The largest
    // possible |k| integer magnitude is sqrt(3)*(N/2), so we need
    // floor(sqrt(3)*N/2 + 0.5)+1 bins with center |k|_m = m*dk.
    topcharge_dk = 2.0 * M_PI / model->data.LX;
    const double rmax = sqrt(3.0) * (0.5 * static_cast<double>(N));
    NtopchargeBins = static_cast<int>(floor(rmax + 0.5)) + 1;
    topcharge_Sk.assign(NtopchargeBins, 0.);
    topcharge_kbins.assign(NtopchargeBins, 0.);
    topcharge_Nshell.assign(NtopchargeBins, 0.);
    for (int m = 0; m < NtopchargeBins; m++) {
      topcharge_kbins[m] = m * topcharge_dk;
    }
    // Field-spectra hybrid exact/log bin edges (pure geometry, no FFT needed)
    {
      const double kf = 2.0 * M_PI / model->data.LX;
      const double a_lat = model->data.LX / N;
      const double kNyq = M_PI / a_lat;
      const double ratio = pow(10.0, 1.0 / 20.0); // 20 bins per decade
      // Exact part: one bin per lattice shell |n|^2 = 1..10 (7 is not a sum
      // of three squares). Since |n|^2 is an integer, the edge
      // sqrt(|n|^2 + 0.5)*kf lies strictly between neighbouring shells. The
      // first edge 0.5*kf excludes k = 0.
      const int exact_n2[] = {1, 2, 3, 4, 5, 6, 8, 9, 10};
      field_bin_edges.push_back(0.5 * kf);
      for (int n2 : exact_n2)
        field_bin_edges.push_back(sqrt(n2 + 0.5) * kf);
      // Log part: multiply by ratio until kNyq
      double edge = field_bin_edges.back() * ratio;
      while (edge < kNyq) {
        field_bin_edges.push_back(edge);
        edge *= ratio;
      }
      field_bin_edges.push_back(kNyq);
      // Merge final bin if narrower than half a log step
      if (field_bin_edges.size() >= 3) {
        const double last = field_bin_edges[field_bin_edges.size() - 1];
        const double prev = field_bin_edges[field_bin_edges.size() - 2];
        if (last / prev < sqrt(ratio))
          field_bin_edges.erase(field_bin_edges.end() - 2);
      }
      NFieldBins = static_cast<int>(field_bin_edges.size()) - 1;
      field_kbins.assign(NFieldBins, 0.0);
      field_Nshell.assign(NFieldBins, 0.0);
      field_Pphi.assign(NFieldBins, 0.0);
      field_PAA.assign(NFieldBins, 0.0);
      field_ReC.assign(NFieldBins, 0.0);
      field_PVV.assign(NFieldBins, 0.0);
      for (auto *v : {&fixed_Pphi0, &fixed_PphiT, &fixed_PA, &fixed_PV,
                      &fixed_ReAV}) {
        v->assign(NFieldBins, 0.0);
      }

      // Bin table, mode count and mean |k| per bin (time-independent); the
      // edges above are kept for the output, the table uses the same edges in
      // units of kf (identical bins: tests/shellbins_check.cxx)
      field_bins = ShellBinTable(N);
      if (field_bins.nbins() != NFieldBins) {
        throw std::runtime_error("Measurer: ShellBinTable and the field bin "
                                 "edges disagree on the number of bins");
      }
      field_bins.shells(kf, field_Nshell, field_kbins);
    }
    // The 3D FFT machinery is set up on first use (setupSpectra / setupFieldBins)
  }

  virtual ~Measurer() {
    finalizeAnalyticalCoarsening();
    freeChargeKick();
    Transform3D::free_buffer(field_keep);
  }

  // Takes the vector, solution,  and computes the walls and their fourier
  // transforms and the rotated versions.  On output the arrays wallX, wallX_k,
  // wallX_rotated, as well as Y and Z are filled with the data. This can be
  // accessed to write the data to disk.
  void measure(Vec *solution) {
    int rank = -1;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);

    computeSliceAverages(solution);
    const auto &ah = model->data.ahandler;
    if (ah.measure_nmoments || ah.n0_histogram_bins > 0) {
      computeN0Stats(solution);
    }
    if (ah.measure_n0relation) {
      computeN0Relation(solution);
    }

    // Take the FFT and other steps based on the data collected
    if (rank == 0) {
      computeDerivedObs();
    }
  }

  // Computes the topological charge density q(x), its 3D FFT and the
  // spherically averaged power spectrum S(k) together with the zero mode.
  // computeTopChargeFourier is collective (it reduces q(x) to rank 0) so this
  // must be called on all ranks; the FFT/binning happens internally on rank 0.
  void measure_topcharge(Vec *solution) {
    computeTopChargeFourier(solution);
  }

  // Computes radially binned 3D power spectra of phi_a and the locally
  // rotated A_a (and V_a with vector_spectra). Collective, like
  // measure_topcharge.
  void measure_field_spectra(Vec *solution) { computeFieldSpectra(solution); }

  // Spectra of the stored components in the fixed frame (fixed_* datasets).
  // Collective.
  void measure_fixed_frame_spectra(Vec *solution) {
    computeFixedFrameSpectra(solution);
  }

  // Exact coarsening for simple dissipation (preserve_norm = false). The
  // coarsening diffusion is then linear: every Fourier mode of a field
  // component decays as exp(-c lambda(k) tau), with the lattice Laplacian
  // lambda(k) = sum_d (2 - 2 cos k_d)/h_d^2 of the diffusion stencil and
  // c = Gamma for phi, D for the charges; the source Gamma H sigma/f moves
  // the zero mode of phi_0 linearly in tau. setupAnalyticalCoarsening stores
  // the spectra of all Ndof components of U on rank 0 (in device memory if U
  // is a Kokkos vector); analyticalCoarsenedField writes the exactly diffused
  // field at diffusion time tau into out. All three are collective.
  void setupAnalyticalCoarsening(Vec *U);
  void analyticalCoarsenedField(double tau, Vec *out);
  void finalizeAnalyticalCoarsening();

  // Charge kick. setupChargeKick stores eta_c(k) = rho_c(k, t=0)/eps for the
  // six charges on rank 0 (device memory; GPU build only) and the norms
  // kick_N. measure_charge_kick fills kick_X and, with kick_twist, kick_XT0,
  // kick_XT and kick_Z. The twist of a field u for charge c is the rate of
  // change of rho_c in the ideal step at H = 0 with phi replaced by u:
  //   axial l:  u_0 lap u_l - u_l lap u_0,
  //   vector s: u_s1 lap u_s2 - u_s2 lap u_s1  (s1 = s+1, s2 = s+2 mod 3),
  // so that d rho/dt (ideal, H = 0) = f^2 T[n]. u = n (bare) or n flowed to
  // u(k) = exp(-l2 khat^2 / 2) n(k). Collective.
  void setupChargeKick(Vec *solution, double eps);
  // Removes from the six charges of solution every Fourier mode with
  // |k| >= kmax (|k| = 2 pi |n| / L; the k = 0 mode is kept). Linear, so
  // +eps and -eps stay exact negatives. Collective; GPU build only.
  void bandLimitCharges(Vec *solution, double kmax);
  void measure_charge_kick(Vec *solution);

  ModelA *getModel() { return model; }
  PetscInt getN() { return N; }
  int getNTopchargeBins() { return NtopchargeBins; }
  int getNFieldBins() { return NFieldBins; }
  double getTopchargeDk() { return topcharge_dk; }

private:
  // Slice averages, phase slice averages and energy: on the device if the
  // solution is a Kokkos vector, otherwise with the host loops below
  void computeSliceAverages(Vec *solution);
  void computeSliceAverage(Vec *solution);
  void computeEnergy(G_node ***fld);
  void computeSliceAveragePhase(Vec *solution);
  void computeDerivedObs();
  void computeTopChargeFourier(Vec *solution);
  void computeFieldSpectra(Vec *solution);
  void computeFixedFrameSpectra(Vec *solution);
  void computeN0Stats(Vec *solution);
  void computeN0Relation(Vec *solution);
  void setupFieldBins();

  // phi_a(k) kept while A_a(k) is computed (rank 0, in the memory of the
  // transforms; computeFieldSpectra)
  Transform3D::Buffer field_keep;

  // The 3D transforms of the measurements: 1-dof DMDA and scratch vector,
  // gather to rank 0, plans and a work spectrum (made by setupSpectra).
  // radialSpectrum transforms the scratch vector and bins |q(k)|^2 into the
  // topological-charge shells; Sk, Nshell and zero are set on rank 0.
  std::unique_ptr<Transform3D> xf;
  PetscErrorCode setupSpectra();
  PetscErrorCode radialSpectrum(double *Sk, double *Nshell,
                                std::complex<double> *zero);

  // Analytical coarsening (rank 0): the half spectra of all Ndof components
  // at tau = 0, one after the other, in the memory of the transforms
  Transform3D::Buffer coarse_ft;

  // Charge kick buffers on rank 0 (device): eta (6 spectra), the unit
  // field or its flowed version (4 real fields), their spectra (4) and one
  // real work field; the work spectrum is the one of Transform3D
#ifdef SFGPU_CUFFT
  cufftDoubleComplex *d_kick_eta = nullptr;
  cufftDoubleComplex *d_kick_nk = nullptr;
  double *d_kick_u = nullptr;
  double *d_kick_T = nullptr;
#endif
  void kickGatherComponent(Vec *solution, PetscInt c, double *dst);
  void freeChargeKick();

  ModelA *model;
  PetscInt N;

  // FFT engine using the fftw3 library
  std::unique_ptr<measurer_fft> fftw;
};

#endif
