// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "FieldSpectra.h"
#include "MeasureKernels.h"

#include <algorithm>
#include <stdexcept>

// -----------------------------------------------------------------------
// Observable interface
// -----------------------------------------------------------------------

void FieldSpectra::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;
  fb = &ctx.bins;

  // Result arrays
  const size_t nb = static_cast<size_t>(fb->nbins);
  for (auto *v : {&field_Pphi, &field_PAA, &field_ReC, &field_PVV}) {
    v->assign(nb, 0.0);
  }

  // Spectra per row (PVV only with vector_spectra), bins once
  std::array<size_t, 1> NN1{nb};
  Pphi_ds = out.dataset<1>(NN1, prefix_ + "Pphi");
  PAA_ds = out.dataset<1>(NN1, prefix_ + "PAA");
  ReC_ds = out.dataset<1>(NN1, prefix_ + "ReC");
  if (model->data.ahandler.vector_spectra) {
    PVV_ds = out.dataset<1>(NN1, prefix_ + "PVV");
  }
  kbins_ds = out.dataset<1>(NN1, prefix_ + "kbins");
  nshell_ds = out.dataset<1>(NN1, prefix_ + "Nshell");
  NN1 = {nb + 1};
  edges_ds = out.dataset<1>(NN1, prefix_ + "bin_edges");
  if (write_time_) {
    NN1 = {1};
    time_ds = out.dataset<1>(NN1, prefix_ + "time");
  }
}

void FieldSpectra::measure(MeasureContext &ctx, Vec field) {
  xf = &ctx.fft();
  computeFieldSpectra(&field);
}

void FieldSpectra::write(Output &out, const std::string &prefix) {
  (void)out;
  if (!prefix.empty() && prefix != prefix_) {
    throw std::runtime_error("FieldSpectra: datasets " + prefix_ +
                             "* asked to write as " + prefix);
  }

  // The bin edges and static info are time independent: write them once
  if (!static_written) {
    edges_ds->row = fb->edges;
    edges_ds->fill();
    kbins_ds->row = fb->kbins;
    kbins_ds->fill();
    nshell_ds->row = fb->Nshell;
    nshell_ds->fill();
    static_written = true;
  }

  // Time of the spectra (not for a coarsening, which writes its own)
  if (time_ds) {
    time_ds->row[0] = model->data.atime.t();
    time_ds->fill();
  }

  // The spectra
  Pphi_ds->row = field_Pphi;
  Pphi_ds->fill();
  PAA_ds->row = field_PAA;
  PAA_ds->fill();
  ReC_ds->row = field_ReC;
  ReC_ds->fill();
  if (PVV_ds) {
    PVV_ds->row = field_PVV;
    PVV_ds->fill();
  }
}

// -----------------------------------------------------------------------
// The measurement (moved from Measurer)
// -----------------------------------------------------------------------

void FieldSpectra::computeFieldSpectra(Vec *solution) {

  DM &da = model->domain;
  const Transform3D::Block &qb = xf->block();

  // 1. Zero accumulators (kbins and Nshell are time-independent, set in ctor)
  const int nb = fb->nbins;
  std::fill(field_Pphi.begin(), field_Pphi.end(), 0.0);
  std::fill(field_PAA.begin(), field_PAA.end(), 0.0);
  std::fill(field_ReC.begin(), field_ReC.end(), 0.0);
  std::fill(field_PVV.begin(), field_PVV.end(), 0.0);

  // This rank's box of every spectrum (the whole half spectrum on rank 0
  // and empty elsewhere with the gather backend)
  const double ntot = static_cast<double>(N) * N * N;
  const double scale = 1.0 / (ntot * ntot);
  const SpecBox box = xf->box();
  const bool vector = model->data.ahandler.vector_spectra;

#ifdef SFGPU_CUFFT
  // Accumulators on the device, used if the spectra are there
  const bool on_device = xf->device();
  Kokkos::View<double *> Ppipi_d("Ppipi", nb), PAA_d("PAA", nb),
      ReC_d("ReC", nb), PVV_d("PVV", nb);
#endif

  // 2. Loop over components a = 0..Nphi-1
  for (int a = 0; a < ModelAData::Nphi; a++) {

    // --- phi_a(k): transform and keep this rank's box ---
    get_field_component(da, *solution, a, qb);
    Transform3D::Spectrum ft = xf->forward();
    if (box.size() > 0) {
      field_keep = xf->work();
      xf->keep(field_keep);
    }

    // --- A_a(k) with the local n(x), binned with phi_a(k) ---
    rotated_charge_component(da, *solution, a, false, qb);
    ft = xf->forward();
#ifdef SFGPU_CUFFT
    if (on_device) {
      field_binning_kokkos(field_keep.dev, ft.dev, box, scale,
                           fb->table.device(), Ppipi_d, PAA_d, ReC_d);
    } else
#endif
    {
      field_binning_host(field_keep.host, ft.host, box, scale,
                         fb->table.host(), field_Pphi.data(),
                         field_PAA.data(), field_ReC.data());
    }

    // --- With vector_spectra: V_a(x) with the same local n(x), |V_a(k)|^2 ---
    if (vector) {
      rotated_charge_component(da, *solution, a, true, qb);
      ft = xf->forward();
#ifdef SFGPU_CUFFT
      if (on_device) {
        field_binning_single_kokkos(ft.dev, box, scale, fb->table.device(),
                                    PVV_d);
      } else
#endif
      {
        field_binning_single_host(ft.host, box, scale, fb->table.host(),
                                  field_PVV.data());
      }
    }
  } // end loop over a

#ifdef SFGPU_CUFFT
  // 3. Device accumulators back to the host (every rank's partial sums)
  if (on_device) {
    auto P = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Ppipi_d);
    auto A = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), PAA_d);
    auto C = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ReC_d);
    auto V = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), PVV_d);
    for (int b = 0; b < nb; b++) {
      field_Pphi[b] = P(b);
      field_PAA[b] = A(b);
      field_ReC[b] = C(b);
      field_PVV[b] = V(b);
    }
  }
#endif

  // 4. Partial sums of all ranks on rank 0
  reduce_to_root({field_Pphi.data(), field_PAA.data(), field_ReC.data(),
                  field_PVV.data()},
                 nb);

  // 5. Normalize: divide by the (time-independent) full k-space mode count
  //    per bin, summed over Nphi components.  Nshell was precomputed in the
  //    constructor per component; multiply by Nphi for the trace.
  if (xf->root()) {
    for (int b = 0; b < nb; b++) {
      const double Nb = fb->Nshell[b] * ModelAData::Nphi;
      if (Nb > 0.0) {
        field_Pphi[b] /= Nb;
        field_PAA[b] /= Nb;
        field_ReC[b] /= Nb;
        field_PVV[b] /= Nb;
      }
    }
  }
}

