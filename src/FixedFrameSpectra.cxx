// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "FixedFrameSpectra.h"
#include "MeasureKernels.h"

#include <algorithm>
#include <utility>

// -----------------------------------------------------------------------
// Observable interface
// -----------------------------------------------------------------------

void FixedFrameSpectra::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;
  fb = &ctx.bins;

  // One row per spectrum of the field-spectra cadence
  std::array<size_t, 1> NN1{static_cast<size_t>(fb->nbins)};
  Pphi0_ds = out.dataset<1>(NN1, "fixed_Pphi0");
  PphiT_ds = out.dataset<1>(NN1, "fixed_PphiT");
  PA_ds = out.dataset<1>(NN1, "fixed_PA");
  PV_ds = out.dataset<1>(NN1, "fixed_PV");
  ReAV_ds = out.dataset<1>(NN1, "fixed_ReAV");
}

void FixedFrameSpectra::measure(MeasureContext &ctx, Vec field) {
  xf = &ctx.fft();
  computeFixedFrameSpectra(&field);
}

void FixedFrameSpectra::write(Output &out, const std::string &prefix) {
  (void)out;
  (void)prefix;
  const std::pair<ntuple<1> *, std::vector<double> *> rows[] = {
      {Pphi0_ds.get(), &fixed_Pphi0}, {PphiT_ds.get(), &fixed_PphiT},
      {PA_ds.get(), &fixed_PA},       {PV_ds.get(), &fixed_PV},
      {ReAV_ds.get(), &fixed_ReAV}};
  for (const auto &[ds, v] : rows) {
    ds->row = *v;
    ds->fill();
  }
}

// -----------------------------------------------------------------------
// The measurement (moved from Measurer)
// -----------------------------------------------------------------------

// computeFixedFrameSpectra: 3D spectra of the stored components, no rotation.
// H is along phi_0 (Stepper: H[4] = {H sigma/f, 0, 0, 0}). The six stored
// charges are rho = (A_1, A_2, A_3, V_1, V_2, V_3) at OffsetA..OffsetA+5:
// contract_rho with n = e_0 gives A = (0, rho_0, rho_1, rho_2) and
// V = (0, rho_3, rho_4, rho_5). Same bins and convention as the field
// spectra; each dataset is the mean per mode and per component.
void FixedFrameSpectra::computeFixedFrameSpectra(Vec *solution) {
  DM &da = model->domain;
  const int nb = fb->nbins;
  const double ntot = static_cast<double>(N) * N * N;
  const double scale = 1.0 / (ntot * ntot);
  const SpecBox box = xf->box();

  // Host accumulators (sized on first use)
  for (auto *v : {&fixed_Pphi0, &fixed_PphiT, &fixed_PA, &fixed_PV,
                  &fixed_ReAV}) {
    v->resize(nb);
  }
  for (auto *v : {&fixed_Pphi0, &fixed_PphiT, &fixed_PA, &fixed_PV,
                  &fixed_ReAV}) {
    std::fill(v->begin(), v->end(), 0.0);
  }

#ifdef SFGPU_CUFFT
  // Device accumulators, used if the spectra are there
  const bool on_device = xf->device();
  Kokkos::View<double *> P0_d("P0", nb), PT_d("PT", nb), PA_d("PA", nb),
      PV_d("PV", nb), ReAV_d("ReAV", nb);
#endif

  // phi_0, then phi_1..3: |phi_a(k)|^2 into P0 or PT
  for (int a = 0; a < ModelAData::Nphi; a++) {
    get_field_component(da, *solution, a, xf->block());
    const Transform3D::Spectrum ft = xf->forward();
#ifdef SFGPU_CUFFT
    if (on_device) {
      field_binning_single_kokkos(ft.dev, box, scale, fb->table.device(),
                                  a == 0 ? P0_d : PT_d);
      continue;
    }
#endif
    field_binning_single_host(ft.host, box, scale, fb->table.host(),
                              a == 0 ? fixed_Pphi0.data()
                                     : fixed_PphiT.data());
  }

  // For i = 1..3: A_i(k) kept, then V_i(k); |A_i|^2, |V_i|^2, Re[A_i V_i*]
  for (int i = 0; i < 3; i++) {

    // Stored axial charge i, transformed and kept
    get_field_component(da, *solution, ModelAData::OffsetA + i, xf->block());
    xf->forward();
    if (box.size() > 0) {
      field_keep = xf->work();
      xf->keep(field_keep);
    }

    // Stored vector charge i, binned with the axial one
    get_field_component(da, *solution, ModelAData::OffsetA + 3 + i, xf->block());
    const Transform3D::Spectrum ft = xf->forward();
#ifdef SFGPU_CUFFT
    if (on_device) {
      field_binning_kokkos(field_keep.dev, ft.dev, box, scale,
                           fb->table.device(), PA_d, PV_d, ReAV_d);
      continue;
    }
#endif
    field_binning_host(field_keep.host, ft.host, box, scale,
                       fb->table.host(), fixed_PA.data(), fixed_PV.data(),
                       fixed_ReAV.data());
  }

#ifdef SFGPU_CUFFT
  // Device accumulators back to the host (every rank's partial sums)
  if (on_device) {
    const std::pair<Kokkos::View<double *>, std::vector<double> *> acc[] = {
        {P0_d, &fixed_Pphi0}, {PT_d, &fixed_PphiT}, {PA_d, &fixed_PA},
        {PV_d, &fixed_PV},    {ReAV_d, &fixed_ReAV}};
    for (const auto &[d, h] : acc) {
      auto m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
      for (int b = 0; b < nb; b++) (*h)[b] = m(b);
    }
  }
#endif

  // Partial sums of all ranks on rank 0
  reduce_to_root({fixed_Pphi0.data(), fixed_PphiT.data(), fixed_PA.data(),
                  fixed_PV.data(), fixed_ReAV.data()},
                 nb);

  // Mean per mode and per component: phi_0 is one component, the others three
  if (xf->root()) {
    for (int b = 0; b < nb; b++) {
      const double Nb = fb->Nshell[b];
      if (Nb <= 0.0) continue;
      fixed_Pphi0[b] /= Nb;
      fixed_PphiT[b] /= 3 * Nb;
      fixed_PA[b] /= 3 * Nb;
      fixed_PV[b] /= 3 * Nb;
      fixed_ReAV[b] /= 3 * Nb;
    }
  }
}

