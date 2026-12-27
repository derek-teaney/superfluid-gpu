// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "measurer.h"

void Measurer::add(std::unique_ptr<Observable> obs, int every) {
  // Datasets exist from the start, even for a cadence of 0
  obs->setup(ctx_, out_);
  if (every > 0) list_.emplace_back(std::move(obs), every);
}

void Measurer::run(int step, Vec solution) {
  for (auto &[obs, every] : list_) {
    if (step % every != 0) continue;

    // Measure on all ranks, write where the file is open
    obs->measure(ctx_, solution);
    if (out_.active()) obs->write(out_, "");
  }
}
