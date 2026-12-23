// Throwaway prototype: distributed 3D FFT of one component of a PETSc DMDA
// vector on the GPUs of one node, compared with the present path (gather the
// component to rank 0, single-GPU cuFFT).
//
// The DMDA is set up as in the engine: periodic, dof = 10 (4 phi, 3 A, 3 V),
// VECKOKKOS, PETSC_DECIDE decomposition. One component is filled with a
// deterministic function of the global site, so every decomposition sees the
// same field.
//
//   mode 1 (cuFFTMp): each rank copies its block of the component (strided by
//   dof in the DMDA vector) into an NVSHMEM buffer from cufftXtMalloc, and
//   cuFFTMp transforms the distributed array in place (Z2Z). Input and output
//   boxes are the rank's DMDA box, so k-space is distributed like x-space.
//
//   mode 2 (gather): copy the component into a dof = 1 vector, scatter to rank
//   0 in natural ordering, D2Z on rank 0 (what measurer_fft_3d does now).
//
// Checks: at N <= 128 every k-mode of mode 1 against a full Z2Z on rank 0;
// at every N the shell-binned power of mode 1 (per-rank sums + one reduce)
// against the binned D2Z of mode 2.
//
// Run: srun -n 4 ... ./dfft -N 512 -nrep 10 -dm_vec_type kokkos

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <vector>

#include <Kokkos_Core.hpp>
#include <petscdmda_kokkos.hpp>
#include <petscdmda.h>

#include <cuda_runtime.h>
#include <cufftMp.h>

using MemSpace = Kokkos::DefaultExecutionSpace::memory_space;
using NodeView = Kokkos::Experimental::OffsetView<PetscScalar ****,
                                                  Kokkos::LayoutRight, MemSpace>;
using SitePolicy = Kokkos::MDRangePolicy<
    Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>,
    Kokkos::IndexType<PetscInt>>;

#define CUFFT_CHECK(x)                                                         \
  do {                                                                         \
    cufftResult r_ = (x);                                                      \
    if (r_ != CUFFT_SUCCESS) {                                                 \
      fprintf(stderr, "cufft error %d at %s:%d\n", (int)r_, __FILE__,          \
              __LINE__);                                                       \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)

// Memory in use on this GPU, in GB
static double gpu_used_gb() {
  size_t fr, tot;
  cudaMemGetInfo(&fr, &tot);
  return (tot - fr) / 1e9;
}

// Deterministic test field: a few plane waves plus a hash, by global site
KOKKOS_INLINE_FUNCTION double test_field(PetscInt i, PetscInt j, PetscInt k,
                                         PetscInt N) {
  const double tp = 2 * M_PI / N;
  unsigned long long h = (unsigned long long)(i + N * (j + (long long)N * k));
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  double noise = (double)(h % 1000003ULL) / 1000003.0 - 0.5;
  return std::cos(tp * 3 * i) + 0.5 * std::sin(tp * (i + 2 * j + 5 * k)) +
         0.25 * noise;
}

// Integer shell of a mode: round(|n|) with n the signed wave numbers
KOKKOS_INLINE_FUNCTION int shell(PetscInt a, PetscInt b, PetscInt c,
                                 PetscInt N) {
  const PetscInt na = a <= N / 2 ? a : a - N, nb = b <= N / 2 ? b : b - N,
                 nc = c <= N / 2 ? c : c - N;
  return (int)std::lround(std::sqrt((double)(na * na + nb * nb + nc * nc)));
}

static int run();

int main(int argc, char **argv) {

  // Select this rank's GPU before MPI starts, so Cray MPICH's GPU layer (and
  // its CUDA context) sits on the same device as Kokkos. Without it every rank
  // first opens a context on GPU 0 ("not using the same device it did during
  // gtl_init", IPC disabled). DFFT_PRESET_DEVICE=0 turns this off.
  const char *pre = getenv("DFFT_PRESET_DEVICE");
  const char *lid = getenv("SLURM_LOCALID");
  if (lid && !(pre && atoi(pre) == 0)) cudaSetDevice(atoi(lid));

  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));

  // Everything holding Kokkos objects lives inside run(), so it is destroyed
  // before PetscFinalize finalizes Kokkos
  PetscCall(run());
  PetscCall(PetscFinalize());
  return 0;
}

static int run() {
  PetscMPIInt rank, size;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  MPI_Comm_size(PETSC_COMM_WORLD, &size);

  // Options
  PetscInt N = 64, nrep = 5, comp = 0;
  PetscBool skip_gather = PETSC_FALSE;
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-N", &N, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-nrep", &nrep, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-skip_gather", &skip_gather, NULL));
  const PetscInt Ndof = 10;
  const int nsh = (int)std::ceil(std::sqrt(3.0) * N / 2) + 2;

  // DMDA as in the engine
  DM da;
  PetscCall(DMDACreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_PERIODIC,
                         DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC,
                         DMDA_STENCIL_STAR, N, N, N, PETSC_DECIDE, PETSC_DECIDE,
                         PETSC_DECIDE, Ndof, 1, NULL, NULL, NULL, &da));
  PetscCall(DMSetFromOptions(da));
  PetscCall(DMSetUp(da));
  Vec sol;
  PetscCall(DMCreateGlobalVector(da, &sol));
  PetscInt xs, ys, zs, xm, ym, zm, px, py, pz;
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));
  PetscCall(DMDAGetInfo(da, NULL, NULL, NULL, NULL, &px, &py, &pz, NULL, NULL,
                        NULL, NULL, NULL, NULL));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "N = %d, ranks %d x %d x %d\n", (int)N,
                        (int)px, (int)py, (int)pz));
  PetscCall(PetscSynchronizedPrintf(
      PETSC_COMM_WORLD, "  rank %d box x %d+%d y %d+%d z %d+%d\n", rank,
      (int)xs, (int)xm, (int)ys, (int)ym, (int)zs, (int)zm));
  PetscCall(PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT));
  double mem0 = gpu_used_gb();

  // Fill component comp of the solution with the test field
  SitePolicy owned({zs, ys, xs}, {zs + zm, ys + ym, xs + xm});
  {
    NodeView u;
    PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, sol, &u));
    Kokkos::parallel_for(
        "fill", owned, KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
          for (int c = 0; c < Ndof; c++) u(k, j, i, c) = 0;
          u(k, j, i, comp) = test_field(i, j, k, N);
        });
    Kokkos::fence();
    PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, sol, &u));
  }

  // ---------------- mode 1: cuFFTMp on the DMDA boxes ----------------
  // cuFFT dims are C order (slowest first): {z, y, x}, the DMDA's own order
  long long lo[3] = {zs, ys, xs}, hi[3] = {zs + zm, ys + ym, xs + xm};
  long long st[3] = {(long long)ym * xm, (long long)xm, 1};
  MPI_Comm comm = PETSC_COMM_WORLD;

  // Plan: Z2Z with the rank's box as both input and output distribution
  cufftHandle plan;
  size_t work = 0;
  CUFFT_CHECK(cufftCreate(&plan));
  CUFFT_CHECK(cufftMpAttachComm(plan, CUFFT_COMM_MPI, &comm));
  CUFFT_CHECK(cufftXtSetDistribution(plan, 3, lo, hi, lo, hi, st, st));
  double tp0 = MPI_Wtime();
  CUFFT_CHECK(cufftMakePlan3d(plan, N, N, N, CUFFT_Z2Z, &work));
  double tplan = MPI_Wtime() - tp0;

  // NVSHMEM buffer for this rank's box (cuFFTMp needs symmetric memory)
  cudaLibXtDesc *desc;
  CUFFT_CHECK(cufftXtMalloc(plan, &desc, CUFFT_XT_FORMAT_DISTRIBUTED_INPUT));
  cufftDoubleComplex *buf = (cufftDoubleComplex *)desc->descriptor->data[0];
  double mem1 = gpu_used_gb();

  // Copy: strided component of the DMDA vector -> complex box buffer
  auto copy_in = [&]() -> PetscErrorCode {
    NodeView u;
    PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, sol, &u));
    const PetscInt X = xs, Y = ys, Z = zs, XM = xm, YM = ym;
    Kokkos::parallel_for(
        "copy_in", owned, KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
          size_t n = ((size_t)(k - Z) * YM + (j - Y)) * XM + (i - X);
          buf[n].x = u(k, j, i, comp);
          buf[n].y = 0;
        });
    Kokkos::fence();
    PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, sol, &u));
    return PETSC_SUCCESS;
  };

  // Warm up, then time copy and transform separately
  PetscCall(copy_in());
  CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
  cudaDeviceSynchronize();
  double tcopy = 0, tfft = 0;
  for (int r = 0; r < nrep; r++) {
    MPI_Barrier(comm);
    double t0 = MPI_Wtime();
    PetscCall(copy_in());
    MPI_Barrier(comm);
    double t1 = MPI_Wtime();
    CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
    cudaDeviceSynchronize();
    MPI_Barrier(comm);
    double t2 = MPI_Wtime();
    tcopy += t1 - t0;
    tfft += t2 - t1;
  }
  double mem_mp = gpu_used_gb();

  // Inverse transform: forward then inverse must return N^3 times the field
  PetscCall(copy_in());
  MPI_Barrier(comm);
  double ti0 = MPI_Wtime();
  CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
  CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_INVERSE));
  cudaDeviceSynchronize();
  MPI_Barrier(comm);
  double tround = MPI_Wtime() - ti0;
  double rt_err = 0;
  {
    const double inv = 1.0 / ((double)N * N * N);
    const PetscInt X = xs, Y = ys, Z = zs, XM = xm, YM = ym, NN = N;
    Kokkos::parallel_reduce(
        "roundtrip", owned,
        KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i, double &m) {
          size_t n = ((size_t)(k - Z) * YM + (j - Y)) * XM + (i - X);
          double d = Kokkos::fabs(buf[n].x * inv - test_field(i, j, k, NN)) +
                     Kokkos::fabs(buf[n].y * inv);
          m = d > m ? d : m;
        },
        Kokkos::Max<double>(rt_err));
    double g;
    MPI_Reduce(&rt_err, &g, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    rt_err = g;
  }
  PetscCall(copy_in());
  CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
  cudaDeviceSynchronize();

  // Ghost exchange of the whole dof = 10 solution, as in every engine step
  double tghost = 0;
  {
    Vec loc;
    PetscCall(DMGetLocalVector(da, &loc));
    PetscCall(DMGlobalToLocalBegin(da, sol, INSERT_VALUES, loc));
    PetscCall(DMGlobalToLocalEnd(da, sol, INSERT_VALUES, loc));
    MPI_Barrier(comm);
    double t0 = MPI_Wtime();
    for (int r = 0; r < nrep; r++) {
      PetscCall(DMGlobalToLocalBegin(da, sol, INSERT_VALUES, loc));
      PetscCall(DMGlobalToLocalEnd(da, sol, INSERT_VALUES, loc));
    }
    Kokkos::fence();
    MPI_Barrier(comm);
    tghost = (MPI_Wtime() - t0) / nrep;
    PetscCall(DMRestoreLocalVector(da, &loc));
  }

  // Binned power from the distributed output: per-rank sums + one reduce
  const size_t nloc = (size_t)xm * ym * zm;
  std::vector<cufftDoubleComplex> h_mp(nloc);
  cudaMemcpy(h_mp.data(), buf, nloc * sizeof(cufftDoubleComplex),
             cudaMemcpyDeviceToHost);
  std::vector<double> P_loc(nsh, 0.0), P_mp(nsh, 0.0);
  for (PetscInt k = 0; k < zm; k++)
    for (PetscInt j = 0; j < ym; j++)
      for (PetscInt i = 0; i < xm; i++) {
        const cufftDoubleComplex v = h_mp[((size_t)k * ym + j) * xm + i];
        P_loc[shell(i + xs, j + ys, k + zs, N)] += v.x * v.x + v.y * v.y;
      }
  MPI_Reduce(P_loc.data(), P_mp.data(), nsh, MPI_DOUBLE, MPI_SUM, 0, comm);

  // ---------------- mode 2: gather to rank 0, D2Z there ----------------
  double tg_copy = 0, tg_scatter = 0, tg_fft = 0, mem_g = 0;
  std::vector<double> P_g(nsh, 0.0);
  if (!skip_gather) {
    DM da1;
    PetscCall(DMDACreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_PERIODIC,
                           DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC,
                           DMDA_STENCIL_STAR, N, N, N, px, py, pz, 1, 1, NULL,
                           NULL, NULL, &da1));
    PetscCall(DMSetFromOptions(da1));
    PetscCall(DMSetUp(da1));
    Vec c1, nat, all;
    VecScatter sc;
    PetscCall(DMCreateGlobalVector(da1, &c1));
    PetscCall(DMDACreateNaturalVector(da1, &nat));
    PetscCall(VecScatterCreateToZero(nat, &sc, &all));

    // Rank 0: real input and half spectrum on the GPU
    double *d_in = nullptr;
    cufftDoubleComplex *d_out = nullptr;
    cufftHandle p0;
    const size_t nhalf = (size_t)N * N * (N / 2 + 1);
    if (rank == 0) {
      cudaMalloc(&d_in, sizeof(double) * (size_t)N * N * N);
      cudaMalloc(&d_out, sizeof(cufftDoubleComplex) * nhalf);
      CUFFT_CHECK(cufftPlan3d(&p0, N, N, N, CUFFT_D2Z));
    }
    for (int r = 0; r <= nrep; r++) {
      MPI_Barrier(comm);
      double t0 = MPI_Wtime();

      // Component -> dof = 1 vector (the engine's get_field_component)
      {
        NodeView u;
        PetscScalar ***c;
        PetscCall(DMDAVecGetKokkosOffsetViewDOF(da, sol, &u));
        Kokkos::Experimental::OffsetView<PetscScalar ***, Kokkos::LayoutRight,
                                         MemSpace>
            v;
        PetscCall(DMDAVecGetKokkosOffsetView(da1, c1, &v));
        Kokkos::parallel_for(
            "get_comp", owned, KOKKOS_LAMBDA(PetscInt k, PetscInt j, PetscInt i) {
              v(k, j, i) = u(k, j, i, comp);
            });
        Kokkos::fence();
        PetscCall(DMDAVecRestoreKokkosOffsetView(da1, c1, &v));
        PetscCall(DMDAVecRestoreKokkosOffsetViewDOF(da, sol, &u));
        (void)c;
      }
      MPI_Barrier(comm);
      double t1 = MPI_Wtime();

      // Natural ordering, scatter to rank 0
      PetscCall(DMDAGlobalToNaturalBegin(da1, c1, INSERT_VALUES, nat));
      PetscCall(DMDAGlobalToNaturalEnd(da1, c1, INSERT_VALUES, nat));
      PetscCall(VecScatterBegin(sc, nat, all, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(sc, nat, all, INSERT_VALUES, SCATTER_FORWARD));
      MPI_Barrier(comm);
      double t2 = MPI_Wtime();

      // D2Z on rank 0 (the input may come back on host or device)
      if (rank == 0) {
        const PetscScalar *a;
        PetscMemType mt;
        PetscCall(VecGetArrayReadAndMemType(all, &a, &mt));
        cudaMemcpy(d_in, a, sizeof(double) * (size_t)N * N * N,
                   PetscMemTypeDevice(mt) ? cudaMemcpyDeviceToDevice
                                          : cudaMemcpyHostToDevice);
        PetscCall(VecRestoreArrayReadAndMemType(all, &a));
        CUFFT_CHECK(cufftExecD2Z(p0, d_in, d_out));
        cudaDeviceSynchronize();
      }
      MPI_Barrier(comm);
      double t3 = MPI_Wtime();
      if (r > 0) {
        tg_copy += t1 - t0;
        tg_scatter += t2 - t1;
        tg_fft += t3 - t2;
      }
    }
    mem_g = gpu_used_gb();

    // Binned power of the half spectrum (kx = 1 .. N/2-1 counted twice)
    if (rank == 0) {
      std::vector<cufftDoubleComplex> h(nhalf);
      cudaMemcpy(h.data(), d_out, sizeof(cufftDoubleComplex) * nhalf,
                 cudaMemcpyDeviceToHost);
      for (PetscInt k = 0; k < N; k++)
        for (PetscInt j = 0; j < N; j++)
          for (PetscInt i = 0; i <= N / 2; i++) {
            const cufftDoubleComplex v = h[((size_t)k * N + j) * (N / 2 + 1) + i];
            const double w = (i == 0 || i == N / 2) ? 1.0 : 2.0;
            P_g[shell(i, j, k, N)] += w * (v.x * v.x + v.y * v.y);
          }
      cudaFree(d_in);
      cudaFree(d_out);
      cufftDestroy(p0);
    }
    PetscCall(VecScatterDestroy(&sc));
    PetscCall(VecDestroy(&all));
    PetscCall(VecDestroy(&nat));
    PetscCall(VecDestroy(&c1));
    PetscCall(DMDestroy(&da1));
  }

  // ---------------- checks ----------------
  // (a) binned power, mode 1 against mode 2
  if (rank == 0 && !skip_gather) {
    double maxrel = 0;
    for (int s = 0; s < nsh; s++)
      if (P_g[s] > 0)
        maxrel = std::fmax(maxrel, std::fabs(P_mp[s] / P_g[s] - 1));
    printf("check binned power: max |P_mp/P_gather - 1| = %.3e\n", maxrel);
  }

  // (b) every mode at small N: full Z2Z on rank 0, broadcast, compare boxes
  if (N <= 128) {
    const size_t ntot = (size_t)N * N * N;
    std::vector<cufftDoubleComplex> ref(ntot);
    if (rank == 0) {
      std::vector<cufftDoubleComplex> in(ntot);
      for (PetscInt k = 0; k < N; k++)
        for (PetscInt j = 0; j < N; j++)
          for (PetscInt i = 0; i < N; i++)
            in[((size_t)k * N + j) * N + i] = {test_field(i, j, k, N), 0.0};
      cufftDoubleComplex *d;
      cufftHandle p;
      cudaMalloc(&d, sizeof(cufftDoubleComplex) * ntot);
      cudaMemcpy(d, in.data(), sizeof(cufftDoubleComplex) * ntot,
                 cudaMemcpyHostToDevice);
      CUFFT_CHECK(cufftPlan3d(&p, N, N, N, CUFFT_Z2Z));
      CUFFT_CHECK(cufftExecZ2Z(p, d, d, CUFFT_FORWARD));
      cudaMemcpy(ref.data(), d, sizeof(cufftDoubleComplex) * ntot,
                 cudaMemcpyDeviceToHost);
      cufftDestroy(p);
      cudaFree(d);
    }
    MPI_Bcast(ref.data(), 2 * ntot, MPI_DOUBLE, 0, comm);
    double md = 0, mx = 0;
    for (PetscInt k = 0; k < zm; k++)
      for (PetscInt j = 0; j < ym; j++)
        for (PetscInt i = 0; i < xm; i++) {
          const cufftDoubleComplex a = h_mp[((size_t)k * ym + j) * xm + i];
          const cufftDoubleComplex b =
              ref[((size_t)(k + zs) * N + (j + ys)) * N + (i + xs)];
          md = std::fmax(md, std::hypot(a.x - b.x, a.y - b.y));
          mx = std::fmax(mx, std::hypot(b.x, b.y));
        }
    double gmd, gmx;
    MPI_Reduce(&md, &gmd, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank == 0)
      printf("check every mode: max |F_mp - F_ref| / max |F_ref| = %.3e\n",
             gmd / gmx);
  }

  // ---------------- report ----------------
  double m[5] = {mem0, mem1, mem_mp, mem_g, (double)work / 1e9}, mall[5 * 64];
  MPI_Gather(m, 5, MPI_DOUBLE, mall, 5, MPI_DOUBLE, 0, comm);
  if (rank == 0) {
    printf("cuFFTMp Z2Z: plan %.2f s; per transform: copy-in %.4f s, fft %.4f s\n",
           tplan, tcopy / nrep, tfft / nrep);
    printf("cuFFTMp forward+inverse %.4f s; round trip max error %.3e\n", tround,
           rt_err);
    printf("ghost exchange of the dof = 10 solution: %.4f s\n", tghost);
    if (!skip_gather)
      printf("gather path: per transform: component %.4f s, natural+scatter "
             "%.4f s, D2Z on rank 0 %.4f s, total %.4f s\n",
             tg_copy / nrep, tg_scatter / nrep, tg_fft / nrep,
             (tg_copy + tg_scatter + tg_fft) / nrep);
    printf("GPU memory in use (GB) [start, +cuFFTMp buffer, after cuFFTMp, "
           "after gather path, cuFFTMp workspace]:\n");
    for (int r = 0; r < size; r++)
      printf("  rank %d: %.2f %.2f %.2f %.2f %.2f\n", r, mall[5 * r],
             mall[5 * r + 1], mall[5 * r + 2], mall[5 * r + 3], mall[5 * r + 4]);
  }

  CUFFT_CHECK(cufftXtFree(desc));
  CUFFT_CHECK(cufftDestroy(plan));
  PetscCall(VecDestroy(&sol));
  PetscCall(DMDestroy(&da));
  return 0;
}
