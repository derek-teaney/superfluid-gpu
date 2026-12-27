#ifndef CHARGEKICK_H
#define CHARGEKICK_H

// ChargeKick (saveFrequencyKick > 0): response of the charges and of the
// twist to a small random initial charge. At its first measurement (the
// initial state) it stores eta_c(k) = rho_c(k, t=0)/eps for the six charges
// on rank 0 (device memory; GPU build only) and the norms kick_N; every
// measurement then fills kick_X and, with kick_twist, kick_XT0, kick_XT and
// kick_Z. The twist of a field u for charge c is the rate of change of rho_c
// in the ideal step at H = 0 with phi replaced by u:
//   axial l:  u_0 lap u_l - u_l lap u_0,
//   vector s: u_s1 lap u_s2 - u_s2 lap u_s1  (s1 = s+1, s2 = s+2 mod 3),
// so that d rho/dt (ideal, H = 0) = f^2 T[n]. u = n (bare) or n flowed to
// u(k) = exp(-l2 khat^2 / 2) n(k). Binned like the field spectra; each entry
// is sum over the shell of weight * Re[f(k) eta_c(k)*] / N^6 (no division by
// the mode count). The kick works on full volumes on rank 0 (gather backend).

#include "Observable.h"

#include <vector>

#ifdef SFGPU_CUFFT
#include <cufft.h>
#endif

class ChargeKick : public Observable {
public:
  // eps: the charge_amplitude of the kick
  explicit ChargeKick(double eps) : eps_(eps) {}
  ~ChargeKick() override { freeChargeKick(); }

  std::string name() const override { return "ChargeKick"; }
  void setup(MeasureContext &ctx, Output &out) override;
  void measure(MeasureContext &ctx, Vec field) override;
  void write(Output &out, const std::string &prefix) override;

  double kick_eps = 0.;
  std::vector<double> kick_N;   // 2 x nb: sum |eta|^2, axial and vector
  std::vector<double> kick_X;   // 4 x nb: rho_A.eta_A, rho_V.eta_V,
                                //         rho_A.eta_V, rho_V.eta_A
  std::vector<double> kick_XT0; // 2 x nb: T_A[n].eta_A, T_V[n].eta_V
  std::vector<double> kick_XT;  // (2 Nflow) x nb: the same for each flowed u
  std::vector<double> kick_Z;   // Nflow: <u.u> of the flowed unit field

private:
  void setupChargeKick(Vec *solution, double eps);
  void measure_charge_kick(Vec *solution);
  void kickGatherComponent(Vec *solution, PetscInt c, double *dst);
  void freeChargeKick();

  double eps_;
  bool started_ = false;
  ModelA *model = nullptr;
  PetscInt N = 0;
  const FieldBins *fb = nullptr;
  Transform3D *xf = nullptr;

  // Buffers on rank 0 (device): eta (6 spectra), the unit field or its
  // flowed version (4 real fields), their spectra (4) and one real work
  // field; the work spectrum is the one of Transform3D
#ifdef SFGPU_CUFFT
  cufftDoubleComplex *d_kick_eta = nullptr;
  cufftDoubleComplex *d_kick_nk = nullptr;
  double *d_kick_u = nullptr;
  double *d_kick_T = nullptr;
#endif

  // Datasets (rank 0); eps, bins, norms and flow lengths written once
  std::unique_ptr<ntuple<1>> time_ds, kbins_ds, nshell_ds, l2_ds, eps_ds, Z_ds;
  std::unique_ptr<ntuple<2>> N_ds, X_ds, XT0_ds, XT_ds;
  bool static_written = false;
};

// Remove from the six charges of solution every Fourier mode with
// |k| >= kmax (|k| = 2 pi |n| / L; the k = 0 mode is kept). Linear, so +eps
// and -eps stay exact negatives. A change of the initial state, not a
// measurement. Collective; GPU build only.
void band_limit_charges(MeasureContext &ctx, Vec *solution, double kmax);

#endif
