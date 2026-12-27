#ifndef FIELDSPECTRA_H
#define FIELDSPECTRA_H

// FieldSpectra: radially binned 3D power spectra of phi_a(x) and of the
// locally rotated charges A_a(x) = contract_rho(n(x), rho(x))[a] with
// n(x) = phi(x)/|phi(x)| (and V_a(x) with vector_spectra), at
// saveFrequencyFields. All quantities are traces over the internal index a,
// mean per mode; bins are the field bins of the context (hybrid exact/log).
// Convention: f(k) = (1/N^3) sum_x e^{-ikx} f(x), matching wallX_k.
//
// The datasets carry a prefix: "fields_" for the observable of the event
// loop, "coarsen_" for the instance a coarsening owns (Coarsening.h), which
// writes its own time datasets instead of fields_time.

#include "Observable.h"

#include <string>
#include <vector>

class FieldSpectra : public Observable {
public:
  explicit FieldSpectra(std::string prefix = "fields_",
                        bool write_time = true)
      : prefix_(std::move(prefix)), write_time_(write_time) {}

  std::string name() const override { return "FieldSpectra"; }
  void setup(MeasureContext &ctx, Output &out) override;
  void measure(MeasureContext &ctx, Vec field) override;
  void write(Output &out, const std::string &prefix) override;

  std::vector<double> field_Pphi;     // mean |phi(k)|^2 per bin, summed over a
  std::vector<double> field_PAA;      // mean |A(k)|^2 per bin, summed over a
  std::vector<double> field_ReC;      // mean Re[phi_a(k) A_a(k)*] per bin
  std::vector<double> field_PVV;      // mean |V_a(k)|^2 per bin (only with
                                      // vector_spectra)

private:
  void computeFieldSpectra(Vec *solution);

  std::string prefix_;
  bool write_time_;
  ModelA *model = nullptr;
  PetscInt N = 0;
  const FieldBins *fb = nullptr;
  Transform3D *xf = nullptr;

  // phi_a(k) kept while A_a(k) is computed: the work spectrum of Transform3D
  Transform3D::Buffer field_keep;

  // Datasets (rank 0); bin edges, mean |k| and mode counts written once
  std::unique_ptr<ntuple<1>> Pphi_ds, PAA_ds, ReC_ds, PVV_ds, time_ds,
      kbins_ds, nshell_ds, edges_ds;
  bool static_written = false;
};

#endif
