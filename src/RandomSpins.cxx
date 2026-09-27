// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "ModelA.h"
#include "RandomSpins.h"

#ifdef SFGPU_KOKKOS
#include <Kokkos_Random.hpp>

using RandomPool = Kokkos::Random_XorShift64_Pool<>;

class KokkosRandomSpins {
public:
  explicit KokkosRandomSpins(uint64_t seed) : pool(seed) {}
  RandomPool pool;
};

std::shared_ptr<KokkosRandomSpins> make_kokkos_random_spins(uint64_t seed) {
  return std::make_shared<KokkosRandomSpins>(seed);
}

// A uniform number in (0, 1], from the top 53 bits of the generator, so that
// log(u) below is finite. (Kokkos's drand() includes 0.)
KOKKOS_INLINE_FUNCTION double uniform_open0(RandomPool::generator_type &g) {
  return ((g.urand64() >> 11) + 1) * 0x1.0p-53;
}

// Two independent standard normals by Box-Muller. (Kokkos's normal() keeps
// only the cosine and calls log(drand()).)
KOKKOS_INLINE_FUNCTION void normal_pair(RandomPool::generator_type &g,
                                        double &n0, double &n1) {
  constexpr double two_pi = 2 * Kokkos::numbers::pi_v<double>;
  const double r = Kokkos::sqrt(-2.0 * Kokkos::log(uniform_open0(g)));
  const double theta = two_pi * uniform_open0(g);
  n0 = r * Kokkos::cos(theta);
  n1 = r * Kokkos::sin(theta);
}

PetscErrorCode kokkos_random_spins(KokkosRandomSpins &rs, DM da, Vec solution,
                                   PetscReal R) {
  PetscFunctionBeginUser;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));

  // Write-only: every owned value is set below, so PETSc need not first
  // bring the current values to the device
  NodeView u;
  PetscCall(DMDAVecGetKokkosOffsetViewDOFWrite(da, solution, &u));

  const RandomPool pool = rs.pool;
  constexpr PetscInt Nphi = ModelAData::Nphi, Ndof = ModelAData::Ndof,
                     OffsetA = ModelAData::OffsetA;
  const double tiny = std::numeric_limits<double>::min();

  Kokkos::parallel_for(
      "RandomSpins", SitePolicy({zs, ys, xs}, {zs + zm, ys + ym, xs + xm}),
      KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
        auto g = pool.get_state();
        // Four standard normals, normalized, are uniform on the sphere
        double n[Nphi];
        double norm2 = 0.;
        do {
          normal_pair(g, n[0], n[1]);
          normal_pair(g, n[2], n[3]);
          norm2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3];
        } while (norm2 < tiny);
        pool.free_state(g);

        const double scale = R / Kokkos::sqrt(norm2);
        for (PetscInt l = 0; l < Nphi; l++) {
          u(k, j, i, l) = scale * n[l];
        }
        // zero charges
        for (PetscInt c = OffsetA; c < Ndof; c++) {
          u(k, j, i, c) = 0.;
        }
      });
  Kokkos::fence();

  PetscCall(DMDAVecRestoreKokkosOffsetViewDOFWrite(da, solution, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif
