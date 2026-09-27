#ifndef RANDOMSPINS_H
#define RANDOMSPINS_H

// Random initial conditions drawn on the device (GPU build only). This header
// has no Kokkos includes, so ModelA.h can include it after the PETSc headers;
// the Kokkos code is in RandomSpins.cxx.
#ifdef SFGPU_KOKKOS
#include <cstdint>
#include <memory>
#include <petscdmda.h>

// A Kokkos XorShift64 pool: one generator state per GPU thread, seeded once
// from a per-rank seed. The states advance with every use, so successive
// events get new random numbers without reseeding. Which state a site draws
// from depends on thread scheduling, so the fields are reproducible only
// statistically, not bit-for-bit, and they depend on the decomposition.
class KokkosRandomSpins;

// Makes the pool. Kokkos must be initialized (a Kokkos vector exists), and
// the pool must be destroyed before PetscFinalize() finalizes Kokkos.
std::shared_ptr<KokkosRandomSpins> make_kokkos_random_spins(uint64_t seed);

// Sets the owned sites of solution to spins uniform on the sphere phi^2 = R^2
// and zero charges, on the device. Same distribution as
// ModelA::initialize_random_spins(), different random numbers.
PetscErrorCode kokkos_random_spins(KokkosRandomSpins &rs, DM da, Vec solution,
                                   PetscReal R);
#endif

#endif
