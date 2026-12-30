// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "TwoTimeSpectra.h"
#include "MeasureKernels.h"

#include <algorithm>
#include <stdexcept>

// -----------------------------------------------------------------------
// Observable interface
// -----------------------------------------------------------------------

TwoTimeSpectra::TwoTimeSpectra(int every, std::vector<int> lags)
    : every_(every), lags_(std::move(lags)) {

  // Every lag must fall before the next reference replaces this one
  for (int lag : lags_) {
    if (lag <= 0 || lag >= every_) {
      throw std::runtime_error(
          "TwoTimeSpectra: each of two_time_lags must be > 0 and < "
          "two_time_every");
    }
  }
}

TwoTimeSpectra::~TwoTimeSpectra() {
  if (ref_) VecDestroy(&ref_);
}

void TwoTimeSpectra::setup(MeasureContext &ctx, Output &out) {
  model = ctx.model;
  N = ctx.N;
  fb = &ctx.bins;

  // Result arrays
  const size_t nb = static_cast<size_t>(fb->nbins);
  for (Set *s : {&local, &fixed}) {
    for (auto *v : s->all) v->assign(nb, 0.0);
  }

  // One row per reference and lag
  const char *names[8] = {"F",      "G",      "K1",     "K2",
                          "PX_ref", "PX_now", "PY_ref", "PY_now"};
  std::array<size_t, 1> NN1{nb};
  for (int i = 0; i < 8; i++) {
    local_ds[i] = out.dataset<1>(NN1, std::string("twotime_") + names[i]);
    fixed_ds[i] =
        out.dataset<1>(NN1, std::string("twotime_fixed_") + names[i]);
  }
  time_ds = out.dataset<1>(std::array<size_t, 1>{2}, "twotime_time");
}

void TwoTimeSpectra::measure(MeasureContext &ctx, Vec field) {
  have_row_ = false;
  const int step = step_++;

  // A row is due if this step is one of the lags after the reference
  const bool due = ref_step_ >= 0 &&
                   std::find(lags_.begin(), lags_.end(), step - ref_step_) !=
                       lags_.end();
  if (due) {
    xf = &ctx.fft();
    now_time_ = model->data.atime.t();
    computeTwoTime(field);
    have_row_ = true;
  }

  // A new reference: copy the solution
  if (step % every_ == 0) {
    if (!ref_) VecDuplicate(field, &ref_);
    VecCopy(field, ref_);
    ref_step_ = step;
    ref_time_ = model->data.atime.t();
  }
}

void TwoTimeSpectra::write(Output &out, const std::string &prefix) {
  (void)out;
  (void)prefix;
  if (!have_row_) return;

  // The two times of the row
  time_ds->row[0] = ref_time_;
  time_ds->row[1] = now_time_;
  time_ds->fill();

  // The accumulators of the two pairs
  for (int i = 0; i < 8; i++) {
    local_ds[i]->row = *local.all[i];
    local_ds[i]->fill();
    fixed_ds[i]->row = *fixed.all[i];
    fixed_ds[i]->fill();
  }
}

// -----------------------------------------------------------------------
// The measurement
// -----------------------------------------------------------------------

// One correlation: transform first(u1) and keep it, transform second(u2),
// bin the two together. The partial sums of this rank are added to P1, P2, Re.
void TwoTimeSpectra::correlate(const Fill &first, Vec u1, const Fill &second,
                               Vec u2, double *P1, double *P2, double *Re) {
  const int nb = fb->nbins;
  const double ntot = static_cast<double>(N) * N * N;
  const double scale = 1.0 / (ntot * ntot);
  const SpecBox box = xf->box();

  // First field, transformed and kept
  first(u1, xf->block());
  xf->forward();
  if (box.size() > 0) {
    field_keep = xf->work();
    xf->keep(field_keep);
  }

  // Second field, binned with the first
  second(u2, xf->block());
  const Transform3D::Spectrum ft = xf->forward();
  std::vector<double> a(nb, 0.0), b(nb, 0.0), c(nb, 0.0);
#ifdef SFGPU_CUFFT
  if (xf->device()) {
    Kokkos::View<double *> a_d("a", nb), b_d("b", nb), c_d("c", nb);
    field_binning_kokkos(field_keep.dev, ft.dev, box, scale,
                         fb->table.device(), a_d, b_d, c_d);
    auto am = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a_d);
    auto bm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b_d);
    auto cm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c_d);
    for (int i = 0; i < nb; i++) {
      a[i] = am(i);
      b[i] = bm(i);
      c[i] = cm(i);
    }
  } else
#endif
  {
    field_binning_host(field_keep.host, ft.host, box, scale, fb->table.host(),
                       a.data(), b.data(), c.data());
  }

  // Add to the accumulators asked for
  for (int i = 0; i < nb; i++) {
    if (P1) P1[i] += a[i];
    if (P2) P2[i] += b[i];
    if (Re) Re[i] += c[i];
  }
}

void TwoTimeSpectra::computeTwoTime(Vec now) {
  DM &da = model->domain;
  const int nb = fb->nbins;

  // Zero the accumulators
  for (Set *s : {&local, &fixed}) {
    for (auto *v : s->all) std::fill(v->begin(), v->end(), 0.0);
  }

  // Local pair: phi_a and the charge rotated with the local n, a = 0..3
  for (int a = 0; a < ModelAData::Nphi; a++) {
    const Fill X = [&](Vec u, const Transform3D::Block &q) {
      get_field_component(da, u, a, q);
    };
    const Fill Y = [&](Vec u, const Transform3D::Block &q) {
      rotated_charge_component(da, u, a, false, q);
    };

    // (ref, now) of X and of Y, then the two mixed correlations
    correlate(X, ref_, X, now, local.PXref.data(), local.PXnow.data(),
              local.F.data());
    correlate(Y, ref_, Y, now, local.PYref.data(), local.PYnow.data(),
              local.G.data());
    correlate(X, ref_, Y, now, nullptr, nullptr, local.K1.data());
    correlate(Y, ref_, X, now, nullptr, nullptr, local.K2.data());
  }

  // Fixed pair: the transverse phi_i and the stored axial charge i, i = 1..3
  for (int i = 1; i < ModelAData::Nphi; i++) {
    const Fill X = [&](Vec u, const Transform3D::Block &q) {
      get_field_component(da, u, i, q);
    };
    const Fill Y = [&](Vec u, const Transform3D::Block &q) {
      get_field_component(da, u, ModelAData::OffsetA + i - 1, q);
    };
    correlate(X, ref_, X, now, fixed.PXref.data(), fixed.PXnow.data(),
              fixed.F.data());
    correlate(Y, ref_, Y, now, fixed.PYref.data(), fixed.PYnow.data(),
              fixed.G.data());
    correlate(X, ref_, Y, now, nullptr, nullptr, fixed.K1.data());
    correlate(Y, ref_, X, now, nullptr, nullptr, fixed.K2.data());
  }

  // Partial sums of all ranks on rank 0
  for (Set *s : {&local, &fixed}) {
    reduce_to_root({s->F.data(), s->G.data(), s->K1.data(), s->K2.data(),
                    s->PXref.data(), s->PXnow.data(), s->PYref.data(),
                    s->PYnow.data()},
                   nb);
  }

  // Mean per mode and per component: four for the local pair, three fixed
  if (xf->root()) {
    for (int b = 0; b < nb; b++) {
      const double Nb = fb->Nshell[b];
      if (Nb <= 0.0) continue;
      for (auto *v : local.all) (*v)[b] /= ModelAData::Nphi * Nb;
      for (auto *v : fixed.all) (*v)[b] /= 3 * Nb;
    }
  }
}
