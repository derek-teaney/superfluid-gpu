#include "Transform3D.h"

#include <algorithm>
#include <stdexcept>

#ifdef SFGPU_KOKKOS
#include <Kokkos_Core.hpp>
#endif

Transform3D::Transform3D(DM da, PetscInt N) : N_(N) {
  // A 1-dof DMDA with the same layout as the domain, and the same vector
  // type (Kokkos vectors stay on the device)
  VecType vtype;
  DMDACreateCompatibleDMDA(da, 1, &da1_);
  DMGetVecType(da, &vtype);
  DMSetVecType(da1_, vtype);
  DMCreateGlobalVector(da1_, &qglob_);

  // With more than one rank: natural ordering and the scatter to rank 0
  PetscMPIInt size;
  MPI_Comm_size(PETSC_COMM_WORLD, &size);
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank_);
  if (size > 1) {
    DMDACreateNaturalVector(da1_, &qnat_);
    VecScatterCreateToZero(qnat_, &toZero_, &qseq_);
  }

  // The plans live on rank 0 and are made on first use
  if (rank_ == 0) {
    fft_ = std::make_unique<measurer_fft_3d>(N, N, N);
  }
}

Transform3D::~Transform3D() {
  free_buffer(work_);

  // PETSc objects
  VecScatterDestroy(&toZero_);
  VecDestroy(&qseq_);
  VecDestroy(&qnat_);
  VecDestroy(&qglob_);
  DMDestroy(&da1_);
}

// Scratch to rank 0 in natural ordering, idx = i + N j + N^2 k. With one rank
// the global ordering of the DMDA already is the natural one.
Vec Transform3D::gather() {
  if (!toZero_) return qglob_;

  // Natural ordering, then everything to rank 0
  DMDAGlobalToNaturalBegin(da1_, qglob_, INSERT_VALUES, qnat_);
  DMDAGlobalToNaturalEnd(da1_, qglob_, INSERT_VALUES, qnat_);
  VecScatterBegin(toZero_, qnat_, qseq_, INSERT_VALUES, SCATTER_FORWARD);
  VecScatterEnd(toZero_, qnat_, qseq_, INSERT_VALUES, SCATTER_FORWARD);
  return qseq_;
}

// The full volume on rank 0 back into the distributed scratch vector
void Transform3D::scatter_back() {
  if (!toZero_) return;

  // Rank 0 to natural ordering, then to the global ordering
  VecScatterBegin(toZero_, qseq_, qnat_, INSERT_VALUES, SCATTER_REVERSE);
  VecScatterEnd(toZero_, qseq_, qnat_, INSERT_VALUES, SCATTER_REVERSE);
  DMDANaturalToGlobalBegin(da1_, qnat_, INSERT_VALUES, qglob_);
  DMDANaturalToGlobalEnd(da1_, qnat_, INSERT_VALUES, qglob_);
}

Transform3D::Spectrum Transform3D::forward() {

  // Gather (collective); only rank 0 transforms
  Vec qfull = gather();
  last_ = Spectrum();
  if (rank_ != 0) return last_;

  // Transform where the volume lives
  const PetscScalar *q;
  PetscMemType mtype;
  VecGetArrayReadAndMemType(qfull, &q, &mtype);
#ifdef SFGPU_CUFFT
  if (PetscMemTypeDevice(mtype)) {
    Kokkos::fence();
    last_.dev = fft_->execute_device(q);
    last_dev_ = true;
  } else
#endif
  {
    (void)mtype;
    last_.host = fft_->execute_host(q);
    last_dev_ = false;
  }
  VecRestoreArrayReadAndMemType(qfull, &q);
  return last_;
}

#ifdef SFGPU_CUFFT
Transform3D::Spectrum Transform3D::forward(const double *d_volume) {

  // The volume is already on rank 0's GPU: transform only
  last_ = Spectrum();
  last_.dev = fft_->execute_device(d_volume);
  last_dev_ = true;
  return last_;
}
#endif

void Transform3D::keep(Buffer dst) const {
  const size_t n = nmodes();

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

  // Where the last forward transform ran
#ifdef SFGPU_CUFFT
  if (last_dev_) {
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
  // Allocated in the memory of the last forward transform; reallocated if
  // that changes
  const bool have = work_.host != nullptr || work_.on_device();
  if (!have || work_.on_device() != last_dev_) {
    free_buffer(work_);
    work_ = alloc(1);
  }
  return work_;
}

void Transform3D::inverse_to_scratch(Buffer src) {
  // Inverse transform into the full volume on rank 0
  if (rank_ == 0) {
    Vec qfull = toZero_ ? qseq_ : qglob_;
    PetscScalar *q;
    PetscMemType mtype;
    VecGetArrayWriteAndMemType(qfull, &q, &mtype);
#ifdef SFGPU_CUFFT
    if (src.on_device()) {
      if (!PetscMemTypeDevice(mtype)) {
        throw std::runtime_error("Transform3D: spectrum on the device but the "
                                 "scratch vector on the host");
      }
      fft_->execute_inverse_device(src.dev, q);
    } else
#endif
    {
      (void)mtype;
      fft_->execute_inverse_host(src.host, q);
    }
    VecRestoreArrayWriteAndMemType(qfull, &q);
  }

  // Back to the distributed scratch vector
  scatter_back();
}

#ifdef SFGPU_CUFFT
void Transform3D::inverse(cufftDoubleComplex *src, double *d_volume) {
  fft_->execute_inverse_device(src, d_volume);
}

void Transform3D::gather_to(double *d_dst) {

  // Gather (collective); only rank 0 copies
  Vec qfull = gather();
  if (rank_ != 0) return;

  // Copy the full volume into the device buffer
  const PetscScalar *q;
  PetscMemType mtype;
  VecGetArrayReadAndMemType(qfull, &q, &mtype);
  if (!PetscMemTypeDevice(mtype)) {
    throw std::runtime_error("Transform3D::gather_to: the field is not on the "
                             "device");
  }
  Kokkos::fence();
  cudaMemcpy(d_dst, q, nsites() * sizeof(double), cudaMemcpyDeviceToDevice);
  VecRestoreArrayReadAndMemType(qfull, &q);
}
#endif
