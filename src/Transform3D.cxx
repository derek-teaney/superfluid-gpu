#include "Transform3D.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

#ifdef SFGPU_KOKKOS
#include <Kokkos_Core.hpp>
#endif

#ifdef SFGPU_CUFFT
// PETSc's -use_gpu_aware_mpi setting (declared in a private PETSc header)
PETSC_EXTERN PetscBool use_gpu_aware_mpi;
#endif

// -----------------------------------------------------------------------
// Pack and unpack between a block (x fastest over its box) and the natural
// order of the full volume. Free functions: nvcc does not allow lambdas in
// private member functions.
// -----------------------------------------------------------------------

#ifdef SFGPU_KOKKOS
static void unpack_kokkos(const double *blk, const PetscInt *box, PetscInt N,
                          double *vol) {
  const size_t xs = box[0], ys = box[1], zs = box[2];
  const size_t xm = box[3], ym = box[4], zm = box[5];
  const size_t nN = N;
  Kokkos::parallel_for(
      "T3DUnpack", Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0, xm * ym * zm),
      KOKKOS_LAMBDA(size_t n) {
        const size_t i = n % xm, j = (n / xm) % ym, k = n / (xm * ym);
        vol[((zs + k) * nN + ys + j) * nN + xs + i] = blk[n];
      });
  Kokkos::fence();
}

static void pack_kokkos(const double *vol, const PetscInt *box, PetscInt N,
                        double *blk) {
  const size_t xs = box[0], ys = box[1], zs = box[2];
  const size_t xm = box[3], ym = box[4], zm = box[5];
  const size_t nN = N;
  Kokkos::parallel_for(
      "T3DPack", Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0, xm * ym * zm),
      KOKKOS_LAMBDA(size_t n) {
        const size_t i = n % xm, j = (n / xm) % ym, k = n / (xm * ym);
        blk[n] = vol[((zs + k) * nN + ys + j) * nN + xs + i];
      });
  Kokkos::fence();
}
#endif

static void unpack_host(const double *blk, const PetscInt *box, PetscInt N,
                        double *vol) {
  const size_t xs = box[0], ys = box[1], zs = box[2];
  const size_t xm = box[3], ym = box[4], zm = box[5];
  size_t n = 0;
  for (size_t k = 0; k < zm; k++)
    for (size_t j = 0; j < ym; j++)
      for (size_t i = 0; i < xm; i++)
        vol[((zs + k) * N + ys + j) * N + xs + i] = blk[n++];
}

static void pack_host(const double *vol, const PetscInt *box, PetscInt N,
                      double *blk) {
  const size_t xs = box[0], ys = box[1], zs = box[2];
  const size_t xm = box[3], ym = box[4], zm = box[5];
  size_t n = 0;
  for (size_t k = 0; k < zm; k++)
    for (size_t j = 0; j < ym; j++)
      for (size_t i = 0; i < xm; i++)
        blk[n++] = vol[((zs + k) * N + ys + j) * N + xs + i];
}

static size_t box_size(const PetscInt *box) {
  return static_cast<size_t>(box[3]) * box[4] * box[5];
}

// -----------------------------------------------------------------------

Transform3D::Transform3D(DM da, PetscInt N) : N_(N) {
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank_);
  MPI_Comm_size(PETSC_COMM_WORLD, &size_);

  // Kokkos memory if the domain has Kokkos vectors; on the GPU with cuFFT
  VecType vtype;
  DMGetVecType(da, &vtype);
  PetscBool kok = PETSC_FALSE;
  PetscStrbeginswith(vtype, VECKOKKOS, &kok);
  block_.kokkos = kok;
#ifdef SFGPU_CUFFT
  device_ = kok;
#endif

  // This rank's owned box and its array
  DMDAGetCorners(da, &block_.xs, &block_.ys, &block_.zs, &block_.xm,
                 &block_.ym, &block_.zm);
  if (block_.size() > static_cast<size_t>(INT_MAX)) {
    throw std::runtime_error("Transform3D: block too large for one MPI message");
  }
  block_.data = alloc_doubles(block_.size());

  // Every rank's box on rank 0
  const PetscInt mine[6] = {block_.xs, block_.ys, block_.zs,
                            block_.xm, block_.ym, block_.zm};
  if (rank_ == 0) boxes_.resize(6 * size_);
  MPI_Gather(mine, 6, MPIU_INT, rank_ == 0 ? boxes_.data() : nullptr, 6,
             MPIU_INT, 0, PETSC_COMM_WORLD);

  // Rank 0: the full volume (the block itself with one rank), one staging
  // block for the others, and the plans (made on first use)
  if (rank_ == 0) {
    size_t most = 0;
    for (int r = 1; r < size_; r++) most = std::max(most, box_size(&boxes_[6 * r]));
    natural_ = (size_ == 1) ? block_.data : alloc_doubles(nsites());
    if (most > 0) staging_ = alloc_doubles(most);
    fft_ = std::make_unique<measurer_fft_3d>(N, N, N);
  }

  // The modes each rank holds: the whole half spectrum on rank 0
  box_ = (rank_ == 0) ? SpecBox::whole_half(static_cast<int>(N))
                      : SpecBox::empty(static_cast<int>(N));
}

Transform3D::~Transform3D() {
  free_buffer(work_);

  // Arrays (natural_ is the block with one rank)
  if (natural_ != block_.data) free_doubles(natural_);
  free_doubles(staging_);
  free_doubles(block_.data);
}

double *Transform3D::alloc_doubles(size_t n) const {
#ifdef SFGPU_KOKKOS
  if (block_.kokkos) {
    auto *p = static_cast<double *>(
        Kokkos::kokkos_malloc<Kokkos::DefaultExecutionSpace::memory_space>(
            "Transform3D", n * sizeof(double)));
    return p;
  }
#endif
  return new double[n]();
}

void Transform3D::free_doubles(double *&p) const {
  if (!p) return;
#ifdef SFGPU_KOKKOS
  if (block_.kokkos) {
    Kokkos::kokkos_free<Kokkos::DefaultExecutionSpace::memory_space>(p);
    p = nullptr;
    return;
  }
#endif
  delete[] p;
  p = nullptr;
}

void Transform3D::send(const double *p, size_t n, int to) {
  const int tag = 7301;

  // Device pointer without GPU-aware MPI: through a host copy
#ifdef SFGPU_CUFFT
  if (device_ && !use_gpu_aware_mpi) {
    bounce_.resize(n);
    cudaMemcpy(bounce_.data(), p, n * sizeof(double), cudaMemcpyDeviceToHost);
    MPI_Send(bounce_.data(), static_cast<int>(n), MPI_DOUBLE, to, tag,
             PETSC_COMM_WORLD);
    return;
  }
#endif
  MPI_Send(p, static_cast<int>(n), MPI_DOUBLE, to, tag, PETSC_COMM_WORLD);
}

void Transform3D::recv(double *p, size_t n, int from) {
  const int tag = 7301;

  // Device pointer without GPU-aware MPI: through a host copy
#ifdef SFGPU_CUFFT
  if (device_ && !use_gpu_aware_mpi) {
    bounce_.resize(n);
    MPI_Recv(bounce_.data(), static_cast<int>(n), MPI_DOUBLE, from, tag,
             PETSC_COMM_WORLD, MPI_STATUS_IGNORE);
    cudaMemcpy(p, bounce_.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    return;
  }
#endif
  MPI_Recv(p, static_cast<int>(n), MPI_DOUBLE, from, tag, PETSC_COMM_WORLD,
           MPI_STATUS_IGNORE);
}

// The blocks to dst on rank 0 in natural order. With one rank the block is
// already the natural volume.
void Transform3D::gather_into(double *dst) {
#ifdef SFGPU_KOKKOS
  if (block_.kokkos) Kokkos::fence();
#endif

  // Other ranks: send the block
  if (rank_ != 0) {
    send(block_.data, block_.size(), 0);
    return;
  }

  // Rank 0: own block, then each other rank's through the staging block
  for (int r = 0; r < size_; r++) {
    const PetscInt *box = &boxes_[6 * r];
    const double *src = block_.data;
    if (r > 0) {
      recv(staging_, box_size(box), r);
      src = staging_;
    }
    if (size_ == 1 && dst == block_.data) break;
#ifdef SFGPU_KOKKOS
    if (block_.kokkos) {
      unpack_kokkos(src, box, N_, dst);
      continue;
    }
#endif
    unpack_host(src, box, N_, dst);
  }
}

// natural_ on rank 0 back into the blocks
void Transform3D::scatter_back() {
  if (size_ == 1) return;
#ifdef SFGPU_KOKKOS
  if (block_.kokkos) Kokkos::fence();
#endif

  // Other ranks: receive the block
  if (rank_ != 0) {
    recv(block_.data, block_.size(), 0);
    return;
  }

  // Rank 0: each other rank's box through the staging block, then its own
  for (int r = size_ - 1; r >= 0; r--) {
    const PetscInt *box = &boxes_[6 * r];
    double *dst = (r > 0) ? staging_ : block_.data;
#ifdef SFGPU_KOKKOS
    if (block_.kokkos) {
      pack_kokkos(natural_, box, N_, dst);
    } else
#endif
    {
      pack_host(natural_, box, N_, dst);
    }
    if (r > 0) send(staging_, box_size(box), r);
  }
}

Transform3D::Spectrum Transform3D::forward() {

  // Gather (collective); only rank 0 transforms
  gather_into(natural_);
  last_ = Spectrum();
  last_.box = box_;
  if (rank_ != 0) return last_;

  // Transform where the volume lives
#ifdef SFGPU_CUFFT
  if (device_) {
    last_.dev = fft_->execute_device(natural_);
    last_dev_ = true;
    return last_;
  }
#endif
  last_.host = fft_->execute_host(natural_);
  last_dev_ = false;
  return last_;
}

#ifdef SFGPU_CUFFT
Transform3D::Spectrum Transform3D::forward(const double *d_volume) {

  // The volume is already on rank 0's GPU: transform only
  last_ = Spectrum();
  last_.box = SpecBox::whole_half(static_cast<int>(N_));
  last_.dev = fft_->execute_device(d_volume);
  last_dev_ = true;
  return last_;
}
#endif

void Transform3D::keep(Buffer dst) const {
  const size_t n = nmodes();
  if (n == 0) return;

  // Device to device, or host to host
#ifdef SFGPU_CUFFT
  if (last_.on_device()) {
    cudaMemcpy(dst.dev, last_.dev, n * sizeof(cufftDoubleComplex),
               cudaMemcpyDeviceToDevice);
    return;
  }
#endif
  std::copy(last_.host, last_.host + n, dst.host);
}

Transform3D::Buffer Transform3D::alloc(size_t nspectra) const {
  Buffer b;
  const size_t n = nspectra * nmodes();
  if (n == 0) return b;

  // Where the spectra live
#ifdef SFGPU_CUFFT
  if (device_) {
    if (cudaMalloc(&b.dev, n * sizeof(cufftDoubleComplex)) != cudaSuccess) {
      throw std::runtime_error("Transform3D: cudaMalloc failed (memory)");
    }
    return b;
  }
#endif
  b.host = new std::complex<double>[n]();
  return b;
}

void Transform3D::free_buffer(Buffer &b) {
#ifdef SFGPU_CUFFT
  if (b.dev) cudaFree(b.dev);
  b.dev = nullptr;
#endif
  delete[] b.host;
  b.host = nullptr;
}

Transform3D::Buffer Transform3D::work() {
  // Allocated once in the memory of the spectra (nothing for an empty box)
  const bool have = work_.host != nullptr || work_.on_device();
  if (!have) work_ = alloc(1);
  return work_;
}

void Transform3D::inverse_to_scratch(Buffer src) {

  // Inverse transform into the full volume on rank 0
  if (rank_ == 0) {
#ifdef SFGPU_CUFFT
    if (src.on_device()) {
      if (!device_) {
        throw std::runtime_error("Transform3D: spectrum on the device but the "
                                 "blocks on the host");
      }
      fft_->execute_inverse_device(src.dev, natural_);
    } else
#endif
    {
      fft_->execute_inverse_host(src.host, natural_);
    }
  }

  // Back to the blocks
  scatter_back();
}

#ifdef SFGPU_CUFFT
void Transform3D::inverse(cufftDoubleComplex *src, double *d_volume) {
  fft_->execute_inverse_device(src, d_volume);
}

void Transform3D::gather_to(double *d_dst) {
  if (!device_) {
    throw std::runtime_error("Transform3D::gather_to: the field is not on the "
                             "device");
  }

  // Gather straight into dst; with one rank copy the block
  if (size_ == 1) {
    Kokkos::fence();
    cudaMemcpy(d_dst, block_.data, nsites() * sizeof(double),
               cudaMemcpyDeviceToDevice);
    return;
  }
  gather_into(d_dst);
}
#endif
