#ifndef FIXEDFRAMESPECTRA_H
#define FIXEDFRAMESPECTRA_H

// FixedFrameSpectra (fixed_frame_spectra): 3D spectra of the stored
// components, no rotation, at the cadence of the field spectra and after
// them (its rows share fields_time). Same bins and convention as the field
// spectra, mean per mode and per component: phi_0 (along H); the
// transverse phi_1..3; the stored axial charges rho_0i (A_i, i = 1..3) and
// vector charges (V_i); Re[A_i(k) V_i(k)*] summed over like index.

#include "Observable.h"

#include <vector>

class FixedFrameSpectra : public Observable {
public:
  std::string name() const override { return "FixedFrameSpectra"; }
  void setup(MeasureContext &ctx, Output &out) override;
  void measure(MeasureContext &ctx, Vec field) override;
  void write(Output &out, const std::string &prefix) override;

  std::vector<double> fixed_Pphi0;
  std::vector<double> fixed_PphiT;
  std::vector<double> fixed_PA;
  std::vector<double> fixed_PV;
  std::vector<double> fixed_ReAV;

private:
  void computeFixedFrameSpectra(Vec *solution);

  ModelA *model = nullptr;
  PetscInt N = 0;
  const FieldBins *fb = nullptr;
  Transform3D *xf = nullptr;

  // A_i(k) kept while V_i(k) is computed: the work spectrum of Transform3D
  Transform3D::Buffer field_keep;

  // Datasets (rank 0)
  std::unique_ptr<ntuple<1>> Pphi0_ds, PphiT_ds, PA_ds, PV_ds, ReAV_ds;
};

#endif
