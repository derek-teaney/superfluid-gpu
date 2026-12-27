#ifndef TOPCHARGE_H
#define TOPCHARGE_H

// TopCharge: the spherically averaged power spectrum of the topological
// charge density q(x) of the O(4) field and its zero mode, at
// saveFrequencyTopcharge. Its own radial shells: modes with |k| = m dk
// (rounded, dk = 2 pi/L) share shell m, the last shell collects the corners;
// each half-spectrum mode is counted once.

#include "Observable.h"

#include <complex>
#include <vector>

class TopCharge : public Observable {
public:
  std::string name() const override { return "TopCharge"; }
  void setup(MeasureContext &ctx, Output &out) override;
  void measure(MeasureContext &ctx, Vec field) override;
  void write(Output &out, const std::string &prefix) override;

  int NtopchargeBins = 0;
  double topcharge_dk = 0.;             // radial bin width = 2*pi/L
  std::vector<double> topcharge_Sk;     // S(k) = <|qtilde|^2> per radial shell
  std::vector<double> topcharge_kbins;  // |k| bin centers, = m*dk
  std::vector<double> topcharge_Nshell; // number of modes per shell
  std::complex<double> topcharge_zero{0., 0.}; // qtilde(k=0), DC component

private:
  void computeTopChargeFourier(Vec *solution);
  PetscErrorCode radialSpectrum(double *Sk, double *Nshell,
                                std::complex<double> *zero);

  ModelA *model = nullptr;
  PetscInt N = 0;
  Transform3D *xf = nullptr;

  // Datasets (rank 0); the bin centres and mode counts are written once
  std::unique_ptr<ntuple<1>> sk_ds, zero_ds, kbins_ds, nshell_ds;
  bool static_written = false;
};

#endif
