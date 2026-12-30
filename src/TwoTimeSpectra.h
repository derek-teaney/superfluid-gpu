#ifndef TWOTIMESPECTRA_H
#define TWOTIMESPECTRA_H

// TwoTimeSpectra (two_time_every > 0): binned correlations of the same modes
// at two times, t_ref and t_now = t_ref + lag, for the phase analysis of
// docs/spectra_analysis.tex (vevwander), Eq. (FGK). Every two_time_every
// steps the solution is copied (one Vec, distributed like the solution);
// at each lag of two_time_lags after it one row is written.
//
// For a pair of fields X_c, Y_c, per bin, mean per mode and per component c:
//   F  = Re[X(t_now) X(t_ref)*]     G  = Re[Y(t_now) Y(t_ref)*]
//   K1 = Re[Y(t_now) X(t_ref)*]     K2 = Re[X(t_now) Y(t_ref)*]
// and the four equal-time powers |X|^2, |Y|^2 at t_ref and at t_now.
//
//   local pair (twotime_*):       X = phi_a, Y = A_a = contract_rho(n, rho)[a],
//                                 n = phi/|phi| of the same time, a = 0..3
//   fixed pair (twotime_fixed_*): X = phi_i, Y = stored axial charge i,
//                                 i = 1..3 (H is along phi_0)
//
// Same bins and convention as the field spectra. twotime_time holds
// (t_ref, t_now) of each row. The measurement reads the fields only.

#include "Observable.h"

#include <functional>
#include <vector>

class TwoTimeSpectra : public Observable {
public:
  TwoTimeSpectra(int every, std::vector<int> lags);
  ~TwoTimeSpectra() override;

  std::string name() const override { return "TwoTimeSpectra"; }
  void setup(MeasureContext &ctx, Output &out) override;
  void measure(MeasureContext &ctx, Vec field) override;
  void write(Output &out, const std::string &prefix) override;

  // The eight accumulators of one pair
  struct Set {
    std::vector<double> F, G, K1, K2, PXref, PXnow, PYref, PYnow;
    std::vector<double> *all[8] = {&F,     &G,     &K1,    &K2,
                                   &PXref, &PXnow, &PYref, &PYnow};
  };
  Set local, fixed;

private:
  // Fills this rank's block with one component of a solution-like vector
  using Fill = std::function<void(Vec, const Transform3D::Block &)>;

  // Adds |first(u1)|^2, |second(u2)|^2 and Re[first(u1) second(u2)*] per bin
  // to P1, P2 and Re (each may be nullptr)
  void correlate(const Fill &first, Vec u1, const Fill &second, Vec u2,
                 double *P1, double *P2, double *Re);
  void computeTwoTime(Vec now);

  int every_;
  std::vector<int> lags_;

  // Steps seen so far (the observable is called at every step), the step
  // and the time of the reference
  int step_ = 0;
  int ref_step_ = -1;
  double ref_time_ = 0.0;
  double now_time_ = 0.0;
  bool have_row_ = false;

  ModelA *model = nullptr;
  PetscInt N = 0;
  const FieldBins *fb = nullptr;
  Transform3D *xf = nullptr;

  // The solution at the reference time
  Vec ref_ = nullptr;

  // The first spectrum of a correlation, kept while the second is computed
  Transform3D::Buffer field_keep;

  // Datasets (rank 0), in the order of Set::all
  std::unique_ptr<ntuple<1>> local_ds[8], fixed_ds[8], time_ds;
};

#endif
