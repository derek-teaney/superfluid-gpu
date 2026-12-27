#ifndef COARSENING_H
#define COARSENING_H

// Coarsening: a procedure, not an observable. For each entry t_s of
// time_start_coarsening: copy the solution, diffuse the copy (pure
// diffusion, in substeps or exactly in Fourier space with
// analytical_coarsening), and at log-spaced diffusion times
// (ModelAData::coarsening_times) measure the field spectra of the copy with
// an instance of FieldSpectra of its own, written as coarsen_* together with
// the diffusion time. The solution itself is not changed.
//
// Exact coarsening for simple dissipation (preserve_norm = false): the
// coarsening diffusion is linear, every Fourier mode of a field component
// decays as exp(-c lambda(k) tau), with the lattice Laplacian
// lambda(k) = sum_d (2 - 2 cos k_d)/h_d^2 of the diffusion stencil and
// c = Gamma for phi, D for the charges; the source Gamma H sigma/f moves the
// zero mode of phi_0 linearly in tau.

#include "FieldSpectra.h"
#include "Observable.h"

class Coarsening {
public:
  Coarsening() : spectra_("coarsen_", false) {}
  ~Coarsening() { finalizeAnalyticalCoarsening(); }

  // Create the coarsen_* datasets (out is inactive off rank 0)
  void setup(MeasureContext &ctx, Output &out);

  // One coarsening from the current solution, for the entry t_s (collective)
  void run(double t_s, MeasureContext &ctx, Output &out);

private:
  // The spectra of all Ndof components of U at tau = 0 (this rank's box, in
  // the memory of the transforms), and the field diffused exactly to tau
  void setupAnalyticalCoarsening(Vec *U);
  void analyticalCoarsenedField(double tau, Vec *out);
  void finalizeAnalyticalCoarsening();

  FieldSpectra spectra_;
  ModelA *model = nullptr;
  PetscInt N = 0;
  Transform3D *xf = nullptr;
  Transform3D::Buffer coarse_ft;

  // Diffusion time tau, tau/dt and the start time of each spectrum (rank 0)
  std::unique_ptr<ntuple<1>> step_ds, time_ds, tstart_ds;
};

#endif
