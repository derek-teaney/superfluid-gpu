// Statistical check of the random-spin initial conditions (GPU build). Builds
// a ModelA on Kokkos vectors and draws the "default" initial condition twice
// on the device (initialize_random_spins_kokkos) and twice on the host
// (initialize_random_spins). For each draw it checks, against the exact
// moments of spins uniform on the sphere phi^2 = R^2 in four dimensions:
//
//   |phi| = R on every site, and the charges are exactly zero
//   <phi_a> = 0,  <phi_a^2> = R^2/4,  <phi_a phi_b> = 0 (a != b)
//   <phi(x) . phi(x + e)> = 0 for the three neighbors e   (streams per site)
//   <phi_1(x) . phi_2(x)> = 0 between the two draws       (pool advances)
//   <phi_r(n) . phi_0(n)> = 0 for local site n on ranks r and 0  (seeds)
//
// Each mean over V sites is compared with its exact standard error and fails
// beyond 5 sigma. It also prints the time of each draw.
//
//   srun -n 1 --gpus-per-task=1 ./random_spins_check.exe -n 64
//   srun -n 4 --gpus-per-task=1 ./random_spins_check.exe -n 128
//
// Prints PASS/FAIL.
#include "KokkosTypes.h"
#include "ModelA.h"
#include <cmath>
#include <vector>

static const double zmax = 5.0;

struct Checker {
  int nfail = 0;

  void exact(const char *what, double value, double tol) {
    const bool ok = value <= tol;
    nfail += !ok;
    PetscPrintf(PETSC_COMM_WORLD, "  %-34s %12.3e  (<= %.1e)  %s\n", what,
                value, tol, ok ? "ok" : "FAIL");
  }

  // mean over n samples, expected value, and the standard deviation of one
  // sample
  void mean(const char *what, double mean, double expected, double sd,
            double n) {
    const double z = (mean - expected) / (sd / std::sqrt(n));
    const bool ok = std::fabs(z) < zmax;
    nfail += !ok;
    PetscPrintf(PETSC_COMM_WORLD,
                "  %-34s %12.5e  expected %12.5e  z = %6.2f  %s\n", what, mean,
                expected, z, ok ? "ok" : "FAIL");
  }
};

// The owned phi of rank-local site n, in (k, j, i) order, as a flat array
static std::vector<double> local_phi(DM da, Vec u) {
  PetscInt xs, ys, zs, xm, ym, zm;
  DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm);
  const PetscScalar ****a;
  DMDAVecGetArrayDOFRead(da, u, &a);
  std::vector<double> phi;
  phi.reserve(4 * xm * ym * zm);
  for (PetscInt k = zs; k < zs + zm; k++)
    for (PetscInt j = ys; j < ys + ym; j++)
      for (PetscInt i = xs; i < xs + xm; i++)
        for (PetscInt l = 0; l < ModelAData::Nphi; l++)
          phi.push_back(a[k][j][i][l]);
  DMDAVecRestoreArrayDOFRead(da, u, &a);
  return phi;
}

// All the checks on the field u; previous is an earlier draw or NULL
static PetscErrorCode check_field(ModelA &model, Vec u, Vec previous,
                                  double R, Checker &c) {
  PetscFunctionBeginUser;
  DM da = model.domain;
  const int Nphi = ModelAData::Nphi;
  PetscInt xs, ys, zs, xm, ym, zm;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));
  const double V = double(model.data.NX) * model.data.NY * model.data.NZ;

  // Ghosted copy for the neighbors
  Vec ul;
  PetscCall(DMGetLocalVector(da, &ul));
  PetscCall(DMGlobalToLocalBegin(da, u, INSERT_VALUES, ul));
  PetscCall(DMGlobalToLocalEnd(da, u, INSERT_VALUES, ul));
  const PetscScalar ****a, ****p = NULL;
  PetscCall(DMDAVecGetArrayDOFRead(da, ul, &a));
  if (previous) {
    PetscCall(DMDAVecGetArrayDOFRead(da, previous, &p));
  }

  // Sums: [0,4) phi_a, [4,8) phi_a^2, [8,14) phi_a phi_b, [14,17) neighbors,
  // [17] phi . previous
  double sum[18] = {0.};
  // Maxima: [0] ||phi| - R|, [1] |charge|
  double mx[2] = {0., 0.};
  for (PetscInt k = zs; k < zs + zm; k++) {
    for (PetscInt j = ys; j < ys + ym; j++) {
      for (PetscInt i = xs; i < xs + xm; i++) {
        const PetscScalar *f = a[k][j][i];
        double norm2 = 0.;
        int ab = 8;
        for (int l = 0; l < Nphi; l++) {
          sum[l] += f[l];
          sum[4 + l] += f[l] * f[l];
          norm2 += f[l] * f[l];
          for (int m = l + 1; m < Nphi; m++) {
            sum[ab++] += f[l] * f[m];
          }
        }
        mx[0] = std::max(mx[0], std::fabs(std::sqrt(norm2) - R));
        for (int L = ModelAData::OffsetA; L < ModelAData::Ndof; L++) {
          mx[1] = std::max(mx[1], std::fabs(f[L]));
        }
        const PetscScalar *nb[3] = {a[k][j][i + 1], a[k][j + 1][i],
                                    a[k + 1][j][i]};
        for (int d = 0; d < 3; d++) {
          for (int l = 0; l < Nphi; l++) {
            sum[14 + d] += f[l] * nb[d][l];
          }
        }
        if (p) {
          for (int l = 0; l < Nphi; l++) {
            sum[17] += f[l] * p[k][j][i][l];
          }
        }
      }
    }
  }
  PetscCall(DMDAVecRestoreArrayDOFRead(da, ul, &a));
  if (previous) {
    PetscCall(DMDAVecRestoreArrayDOFRead(da, previous, &p));
  }
  PetscCall(DMRestoreLocalVector(da, &ul));

  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, sum, 18, MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, mx, 2, MPI_DOUBLE, MPI_MAX,
                             PETSC_COMM_WORLD));

  // Exact moments for x uniform on the unit sphere in 4d: <x_a^2> = 1/4,
  // <x_a^4> = 1/8, <x_a^2 x_b^2> = 1/24, and <(x.y)^2> = 1/4 for independent
  // x, y. So sd(phi_a) = R/2, sd(phi_a^2) = R^2/4, sd(phi_a phi_b) =
  // R^2/sqrt(24), sd(phi.phi') = R^2/2.
  const double R2 = R * R;
  c.exact("max ||phi| - R| / R", mx[0] / R, 1e-12);
  c.exact("max |charge|", mx[1], 0.);
  char what[64];
  for (int l = 0; l < Nphi; l++) {
    snprintf(what, sizeof(what), "<phi_%d>", l);
    c.mean(what, sum[l] / V, 0., R / 2, V);
  }
  for (int l = 0; l < Nphi; l++) {
    snprintf(what, sizeof(what), "<phi_%d^2>", l);
    c.mean(what, sum[4 + l] / V, R2 / 4, R2 / 4, V);
  }
  int ab = 8;
  for (int l = 0; l < Nphi; l++) {
    for (int m = l + 1; m < Nphi; m++) {
      snprintf(what, sizeof(what), "<phi_%d phi_%d>", l, m);
      c.mean(what, sum[ab++] / V, 0., R2 / std::sqrt(24.), V);
    }
  }
  const char *dirs = "xyz";
  for (int d = 0; d < 3; d++) {
    snprintf(what, sizeof(what), "<phi(x) . phi(x + %c)>", dirs[d]);
    c.mean(what, sum[14 + d] / V, 0., R2 / 2, V);
  }
  if (previous) {
    c.mean("<phi . phi(previous draw)>", sum[17] / V, 0., R2 / 2, V);
  }

  // Same local site on rank r and rank 0, over the first M local sites
  PetscMPIInt rank, size;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  if (size > 1) {
    std::vector<double> phi = local_phi(da, u);
    long long M = phi.size() / Nphi;
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &M, 1, MPI_LONG_LONG, MPI_MIN,
                               PETSC_COMM_WORLD));
    std::vector<double> phi0(phi.begin(), phi.begin() + Nphi * M);
    PetscCallMPI(
        MPI_Bcast(phi0.data(), Nphi * M, MPI_DOUBLE, 0, PETSC_COMM_WORLD));
    double s = 0.;
    if (rank != 0) {
      for (long long n = 0; n < Nphi * M; n++) {
        s += phi[n] * phi0[n];
      }
    }
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM,
                               PETSC_COMM_WORLD));
    const double npairs = double(M) * (size - 1);
    c.mean("<phi_r(n) . phi_0(n)> (ranks)", s / npairs, 0., R2 / 2, npairs);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscBool has_type = PETSC_FALSE;
  PetscCall(PetscOptionsHasName(NULL, NULL, "-dm_vec_type", &has_type));
  if (!has_type) {
    PetscCall(PetscOptionsSetValue(NULL, "-dm_vec_type", "kokkos"));
  }
  int nfail = 0;
  {
    PetscInt N = 64, seed = 12345;
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &N, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-seed", &seed, NULL));

    nlohmann::json inputs = {{"NX", N},
                             {"seed", seed},
                             {"f2_constant", 5.0},
                             {"superfluidmode", true},
                             {"eventmode", true}, // finalize() writes nothing
                             {"initialization", "default"}};
    ModelAData data(inputs);
    ModelA model(data);
    PetscCheck(is_kokkos_vec(model.solution), PETSC_COMM_WORLD,
               PETSC_ERR_ARG_WRONGSTATE,
               "random_spins_check needs Kokkos vectors (-dm_vec_type kokkos)");
    const double R = std::sqrt(model.data.acoefficients.f2(model.data.atime.t()));
    PetscMPIInt size;
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                          "random_spins_check: N=%" PetscInt_FMT
                          " ranks=%d R=%g exec=%s\n",
                          N, size, R, Kokkos::DefaultExecutionSpace::name()));

    Vec first;
    PetscCall(VecDuplicate(model.solution, &first));
    Checker c;
    for (int host = 0; host < 2; host++) {
      for (int draw = 0; draw < 2; draw++) {
        PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));
        double t0 = MPI_Wtime();
        if (host) {
          PetscCall(model.initialize_random_spins());
        } else {
          PetscCall(model.initialize_random_spins_kokkos());
        }
        PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));
        double t1 = MPI_Wtime();
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s draw %d: %.3f s\n",
                              host ? "host" : "device", draw + 1, t1 - t0));
        PetscCall(check_field(model, model.solution, draw ? first : NULL, R, c));
        PetscCall(VecCopy(model.solution, first));
      }
    }
    PetscCall(VecDestroy(&first));
    nfail = c.nfail;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "random_spins_check: %s (%d failed)\n",
                          nfail ? "FAIL" : "PASS", nfail));
    model.finalize();
  }
  PetscCall(PetscFinalize());
  Kokkos::finalize();
  return nfail ? 1 : 0;
}
