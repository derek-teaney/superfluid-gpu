// Check of Transform3D, SpecBox, ShellBins and the binning kernels against
// known answers, for any backend, rank count and DMDA layout:
//
//   1. Plane waves cos(2 pi q.x / N): the binned power sum_k |f(k)|^2 / N^6
//      is 1/2 in the bin of |q|^2 and zero in every other bin. Tests the
//      gather (or the distributed transform), the half-spectrum weights, the
//      folding of the wave numbers and the per-rank sums with one reduce.
//   2. Round trip: forward, times 1/N^3 through keep() and work(),
//      inverse_to_scratch() returns the field.
//
//   srun -n 4 ./transform3d_check.exe -n 64 -dm_vec_type kokkos
//   srun -n 4 ./transform3d_check.exe -n 64 -dm_vec_type kokkos -backend cufftmp
//   srun -n 8 ./transform3d_check.exe -n 32            (CPU build, x split)
//   srun -n 6 ./transform3d_check.exe -n 48 -da_processors_x 3 -da_processors_y 2 -da_processors_z 1
//
// Prints PASS/FAIL per check and exits with the number of failures.

// First: PETSc requires its Kokkos headers before any other PETSc header
#include "KokkosTypes.h"
#include "MeasureKernels.h"
#include "ShellBins.h"
#include "Transform3D.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using SiteFunction = std::function<double(PetscInt, PetscInt, PetscInt)>;

// f(i, j, k) over this rank's box into the block of xf
static void fill_block(Transform3D &xf, const SiteFunction &f) {
  const Transform3D::Block &q = xf.block();

  // On the host, x fastest
  std::vector<double> h(q.size());
  size_t n = 0;
  for (PetscInt k = q.zs; k < q.zs + q.zm; k++)
    for (PetscInt j = q.ys; j < q.ys + q.ym; j++)
      for (PetscInt i = q.xs; i < q.xs + q.xm; i++) h[n++] = f(i, j, k);

  // Into the block, wherever it lives
#ifdef SFGPU_CUFFT
  if (q.kokkos) {
    cudaMemcpy(q.data, h.data(), h.size() * sizeof(double),
               cudaMemcpyHostToDevice);
    return;
  }
#endif
  std::memcpy(q.data, h.data(), h.size() * sizeof(double));
}

// Largest |block - f| over this rank's box
static double block_error(Transform3D &xf, const SiteFunction &f) {
  const Transform3D::Block &q = xf.block();

  // The block on the host
  std::vector<double> h(q.size());
#ifdef SFGPU_CUFFT
  if (q.kokkos) {
    cudaMemcpy(h.data(), q.data, h.size() * sizeof(double),
               cudaMemcpyDeviceToHost);
  } else
#endif
  {
    std::memcpy(h.data(), q.data, h.size() * sizeof(double));
  }

  // Compare
  double err = 0.;
  size_t n = 0;
  for (PetscInt k = q.zs; k < q.zs + q.zm; k++)
    for (PetscInt j = q.ys; j < q.ys + q.ym; j++)
      for (PetscInt i = q.xs; i < q.xs + q.xm; i++)
        err = std::max(err, std::abs(h[n++] - f(i, j, k)));
  return err;
}

// work = spectrum * factor over this rank's box (on the host: a test)
static void scaled_into_work(Transform3D &xf, const Transform3D::Spectrum &ft,
                             double factor) {
  const size_t n = ft.box.size();
  if (n == 0) return;
  Transform3D::Buffer w = xf.work();

  // Keep the spectrum in the work buffer, then scale it there
  xf.keep(w);
  std::vector<std::complex<double>> h(n);
#ifdef SFGPU_CUFFT
  if (w.on_device()) {
    cudaMemcpy(h.data(), w.dev, n * sizeof(cufftDoubleComplex),
               cudaMemcpyDeviceToHost);
    for (auto &z : h) z *= factor;
    cudaMemcpy(w.dev, h.data(), n * sizeof(cufftDoubleComplex),
               cudaMemcpyHostToDevice);
    return;
  }
#endif
  for (size_t i = 0; i < n; i++) w.host[i] *= factor;
}

// Binned power of the block's field: sum over all of k-space of
// |f(k)|^2 / N^6 per bin, on rank 0
static std::vector<double> binned_power(Transform3D &xf,
                                        const ShellBinTable &table) {
  const int nb = table.nbins();
  const double ntot = static_cast<double>(xf.nsites());
  const double scale = 1. / (ntot * ntot);
  std::vector<double> P(nb, 0.);

  // Transform (collective), then bin this rank's box
  const Transform3D::Spectrum ft = xf.forward();
#ifdef SFGPU_CUFFT
  if (xf.device()) {
    Kokkos::View<double *> P_d("P", nb);
    field_binning_single_kokkos(ft.dev, ft.box, scale, table.device(), P_d);
    auto P_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), P_d);
    for (int b = 0; b < nb; b++) P[b] = P_h(b);
  } else
#endif
  {
    field_binning_single_host(ft.host, ft.box, scale, table.host(), P.data());
  }

  // Partial sums of all ranks
  reduce_to_root({P.data()}, nb);
  return P;
}

static int run(int argc, char **argv) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  (void)argc;
  (void)argv;

  // Options: lattice size and backend
  PetscInt N = 32;
  char bname[64] = "gather";
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &N, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-backend", bname, sizeof(bname),
                                  NULL));
  const auto backend = std::string(bname) == "cufftmp"
                           ? Transform3D::Backend::CufftMp
                           : Transform3D::Backend::Gather;

  // A periodic one-component DMDA; the layout and the vector type come from
  // the options (-da_processors_x, -dm_vec_type kokkos)
  DM da;
  PetscCall(DMDACreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_PERIODIC,
                         DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC,
                         DMDA_STENCIL_STAR, N, N, N, PETSC_DECIDE, PETSC_DECIDE,
                         PETSC_DECIDE, 1, 1, NULL, NULL, NULL, &da));
  PetscCall(DMSetFromOptions(da));
  PetscCall(DMSetUp(da));
  PetscInt px, py, pz;
  PetscCall(DMDAGetInfo(da, NULL, NULL, NULL, NULL, &px, &py, &pz, NULL, NULL,
                        NULL, NULL, NULL, NULL));

  // A vector of the DMDA first: with -dm_vec_type kokkos this is what makes
  // PETSc start Kokkos, as in the engine
  Vec v;
  PetscCall(DMCreateGlobalVector(da, &v));

  int fails = 0;
  {
    Transform3D xf(da, N, backend);
    const ShellBinTable table(static_cast<int>(N));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                          "transform3d_check: N = %d, ranks %d x %d x %d, "
                          "backend %s, spectra on the %s\n",
                          (int)N, (int)px, (int)py, (int)pz, bname,
                          xf.device() ? "device" : "host"));

    // 1. Plane waves: q and the bin of |q|^2 among the exact shells
    //    |n|^2 = 1, 2, 3, 4, 5, 6, 8, 9, 10 (bins 0..8)
    struct Wave {
      int q[3];
      int bin;
    };
    const Wave waves[] = {{{1, 0, 0}, 0},  {{0, 1, 0}, 0},  {{0, 0, 1}, 0},
                          {{1, 1, 0}, 1},  {{1, -1, 0}, 1}, {{-1, 0, 1}, 1},
                          {{1, 1, 1}, 2},  {{1, -1, 1}, 2}, {{0, 2, 0}, 3},
                          {{2, 0, 0}, 3},  {{2, 1, 0}, 4},  {{-1, 2, 1}, 5},
                          {{2, 2, 0}, 6},  {{2, -2, 1}, 7}, {{3, 0, 0}, 7},
                          {{-3, 1, 0}, 8}, {{0, 1, 3}, 8}};
    for (const Wave &w : waves) {
      const double kf = 2. * M_PI / N;
      fill_block(xf, [&](PetscInt i, PetscInt j, PetscInt k) {
        return std::cos(kf * (w.q[0] * i + w.q[1] * j + w.q[2] * k));
      });
      const std::vector<double> P = binned_power(xf, table);
      if (rank != 0) continue;

      // 1/2 in its bin, nothing elsewhere
      double leak = 0.;
      for (int b = 0; b < table.nbins(); b++) {
        if (b != w.bin) leak = std::max(leak, std::abs(P[b]));
      }
      const double err = std::abs(P[w.bin] - 0.5);
      const bool ok = err < 1e-12 && leak < 1e-20;
      if (!ok) fails++;
      printf("  plane wave q = (%2d,%2d,%2d): bin %d, |P - 1/2| = %.1e, "
             "leak = %.1e  %s\n",
             w.q[0], w.q[1], w.q[2], w.bin, err, leak, ok ? "PASS" : "FAIL");
    }

    // 2. Round trip of a field with every mode in it, the Nyquist ones too
    const SiteFunction field = [](PetscInt i, PetscInt j, PetscInt k) {
      const double s = std::sin(12.9898 * i + 78.233 * j + 37.719 * k) * 43758.5453;
      return (s - std::floor(s)) - 0.5 + ((i + j + k) % 2 ? 0.25 : -0.25);
    };
    fill_block(xf, field);
    const Transform3D::Spectrum ft = xf.forward();
    scaled_into_work(xf, ft, 1. / static_cast<double>(xf.nsites()));

    // Wipe the block, so the inverse has to bring the field back
    fill_block(xf, [](PetscInt, PetscInt, PetscInt) { return 0.; });
    Transform3D::Buffer w;
    if (ft.box.size() > 0) w = xf.work();
    xf.inverse_to_scratch(w);
    double err = block_error(xf, field);
    MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
    if (rank == 0) {
      const bool ok = err < 1e-12;
      if (!ok) fails++;
      printf("  round trip: max |f' - f| = %.1e  %s\n", err, ok ? "PASS" : "FAIL");
    }
  }

  // Result on every rank
  MPI_Bcast(&fails, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "transform3d_check: %s (%d failures)\n",
                        fails ? "FAIL" : "PASS", fails));
  PetscCall(VecDestroy(&v));
  PetscCall(DMDestroy(&da));
  return fails;
}

int main(int argc, char **argv) {
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));

  // Everything with Kokkos or cuFFT objects lives inside run()
  const int fails = run(argc, argv);
  PetscCall(PetscFinalize());
  return fails;
}
