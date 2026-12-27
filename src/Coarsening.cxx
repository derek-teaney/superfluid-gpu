// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "Coarsening.h"
#include "MeasureKernels.h"
#include "Stepper.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

void Coarsening::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;

  // The spectra (coarsen_Pphi, ...) and the times of each spectrum
  spectra_.setup(ctx, out);
  std::array<size_t, 1> NN1{1};
  step_ds = out.dataset<1>(NN1, "coarsen_step");
  time_ds = out.dataset<1>(NN1, "coarsen_time");
  tstart_ds = out.dataset<1>(NN1, "coarsen_tstart");
}

// One coarsening, started from the current solution at the entry t_s of
// time_start_coarsening: duplicate the solution, apply pure diffusion to the
// copy, and measure field spectra at log-spaced diffusion times
// (ModelAData::coarsening_times). The solution itself is not changed.
void Coarsening::run(double t_s, MeasureContext &ctx, Output &out) {
  xf = &ctx.fft();
  const auto &ahandler = model->data.ahandler;
  const auto &atime = model->data.atime;

  // Largest diffusion substep: max(Gamma, D) * hmax = 1/24. Each lattice
  // mode is multiplied by 1 - Gamma h khat^2 with khat^2 <= 12, so
  // Gamma h < 1/12 keeps every mode from changing sign; this is half
  // of that bound.
  const auto &coeff = model->data.acoefficients;
  const double hmax = 1. / (24. * std::max(coeff.Gamma(), coeff.D()));
  double kGamma = 0.;
  const std::vector<double> tau_meas =
      model->data.coarsening_times(t_s, &kGamma);
  PetscPrintf(PETSC_COMM_WORLD,
              "Coarsening: t_start = %g, starting at t = %g, k_Gamma = %g, "
              "%zu spectra at diffusion times %g ... %g, %s, %s\n",
              t_s, (double)atime.t(), kGamma, tau_meas.size(),
              tau_meas.front(), tau_meas.back(),
              ahandler.preserve_norm_coarsening
                  ? "on the sphere (|phi| = f)"
                  : "simple dissipation (|phi| free)",
              ahandler.analytical_coarsening
                  ? "exact in Fourier space"
                  : ("substeps <= " + std::to_string(hmax)).c_str());

  Vec sol_coarse;
  VecDuplicate(model->solution, &sol_coarse);
  VecCopy(model->solution, sol_coarse);
  ModelGExplicitDiffusionStep diffuser(*model);
  if (ahandler.analytical_coarsening) {
    setupAnalyticalCoarsening(&model->solution);
  }

  // Diffuse from one readout time to the next in equal substeps of at most
  // hmax, so every spectrum is taken exactly at its tau. Or, with
  // analytical_coarsening, diffuse exactly from tau = 0 to each tau.
  double tau = 0.;
  for (const double tau_next : tau_meas) {
    const double span = tau_next - tau;
    if (ahandler.analytical_coarsening) {
      analyticalCoarsenedField(tau_next, &sol_coarse);
    } else if (span > 0.) {
      const int nstep =
          std::max(1, static_cast<int>(std::ceil(span / hmax - 1e-9)));
      for (int istep = 0; istep < nstep; istep++) {
        diffuser.step_on(span / nstep, sol_coarse,
                         ahandler.preserve_norm_coarsening);
      }
    }
    tau = tau_next;
    spectra_.measure(ctx, sol_coarse);
    if (out.active()) {
      spectra_.write(out, "coarsen_");
      step_ds->row[0] = tau / atime.dt();
      step_ds->fill();
      time_ds->row[0] = tau;
      time_ds->fill();
      tstart_ds->row[0] = t_s;
      tstart_ds->fill();
    }
  }
  finalizeAnalyticalCoarsening();
  VecDestroy(&sol_coarse);
  PetscPrintf(PETSC_COMM_WORLD, "Coarsening: t_start = %g done\n", t_s);
}

void Coarsening::setupAnalyticalCoarsening(Vec *U) {
  finalizeAnalyticalCoarsening();
  DM &da = model->domain;
  const size_t nmodes = xf->nmodes();
  constexpr PetscInt Ndof = ModelAData::Ndof;

  for (PetscInt c = 0; c < Ndof; c++) {
    // Component c transformed, this rank's box kept (spectrum c of coarse_ft)
    get_field_component(da, *U, c, xf->block());
    xf->forward();
    if (nmodes > 0) {
      if (!coarse_ft.host && !coarse_ft.on_device()) {
        coarse_ft = xf->alloc(Ndof);
      }
      Transform3D::Buffer dst = coarse_ft;
      if (dst.host) dst.host += c * nmodes;
#ifdef SFGPU_CUFFT
      if (dst.dev) dst.dev += c * nmodes;
#endif
      xf->keep(dst);
    }
  }
}

void Coarsening::analyticalCoarsenedField(double tau, Vec *out) {
  DM &da = model->domain;
  const auto &data = model->data;
  const auto &coeff = data.acoefficients;
  const size_t nmodes = xf->nmodes();
  constexpr PetscInt Ndof = ModelAData::Ndof;
  const double ntot = static_cast<double>(N) * N * N;
  const std::vector<double> lx = laplacian_1d(N, data.hX());
  const std::vector<double> ly = laplacian_1d(N, data.hY());
  const std::vector<double> lz = laplacian_1d(N, data.hZ());

  for (PetscInt c = 0; c < Ndof; c++) {
    // phi diffuses with Gamma and is driven by Gamma H sigma/f (phi_0 only),
    // the charges diffuse with D, as in ModelGExplicitDiffusionStep::step_on
    const bool is_phi = c < ModelAData::Nphi;
    const double coef_tau = (is_phi ? coeff.Gamma() : coeff.D()) * tau;
    const double zero_shift =
        (c == 0) ? ntot * coeff.Gamma() * coeff.H *
                       coeff.sigmabyf(data.atime.t()) * tau
                 : 0.;

    // Decayed spectrum into the work buffer (this rank's box)
    Transform3D::Buffer w;
    if (nmodes > 0) {
      w = xf->work();
#ifdef SFGPU_CUFFT
      if (coarse_ft.on_device()) {
        if (!w.on_device()) {
          throw std::runtime_error("analytical coarsening: spectra on the "
                                   "device but the work buffer on the host");
        }
        decay_spectrum_kokkos(coarse_ft.dev + c * nmodes, w.dev, xf->box(), lx,
                              ly, lz, coef_tau, zero_shift, 1. / ntot);
      } else
#endif
      {
        decay_spectrum_host(coarse_ft.host + c * nmodes, w.host, xf->box(), lx,
                            ly, lz, coef_tau, zero_shift, 1. / ntot);
      }
    }

    // Back to real space, distributed, into component c of out
    xf->inverse_to_scratch(w);
    set_field_component(da, *out, c, xf->block());
  }
}

void Coarsening::finalizeAnalyticalCoarsening() {
  Transform3D::free_buffer(coarse_ft);
}

