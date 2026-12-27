#ifndef MEASURER_FFT_3D_H
#define MEASURER_FFT_3D_H

// Moved unchanged from measurer.h (measurer refactor, stage 2); used by
// Transform3D.

#include <algorithm>
#include <complex>
#include <fftw3.h>
#include <stdexcept>
#include <vector>
#ifdef SFGPU_CUFFT
#include <cuda_runtime.h>
#include <cufft.h>
#endif

////////////////////////////////////////////////////////////////////////
// Class to compute a real-to-complex 3D fourier transform of a scalar field
// on a periodic box.  The transform is unnormalized,
//
//   W(k) = \sum_x e^{-i k.x} W(x),
//
// and callers divide by n0*n1*n2 (see Measurer::radialSpectrum).  The
// dimensions are (n0, n1, n2) in row-major (C) order, so that the last index
// n2 is contiguous in memory.  The real input has size n0*n1*n2 and the
// complex output (r2c half spectrum) has size n0*n1*(n2/2+1).
//
// execute_host transforms host memory with FFTW. With SFGPU_CUFFT,
// execute_device transforms device memory with cuFFT and leaves the result on
// the device. The plans and buffers are made on first use, so a GPU run never
// allocates the FFTW arrays and vice versa.
class measurer_fft_3d {

private:
  size_t n0, n1, n2;
  size_t out_size;
  // FFTW (host)
  std::vector<double> in_ptr;
  std::vector<std::complex<double>> out_ptr;
  fftw_plan fftw_plan_handle = nullptr;
  fftw_plan fftw_inverse_plan = nullptr; // c2r on the same buffers
#ifdef SFGPU_CUFFT
  // cuFFT (device)
  cufftHandle cufft_plan;
  bool have_cufft = false;
  cufftDoubleComplex *d_out = nullptr;
  cufftHandle cufft_inverse_plan;
  bool have_cufft_inverse = false;
#endif

public:
  measurer_fft_3d(const size_t N0, const size_t N1, const size_t N2)
      : n0(N0), n1(N1), n2(N2), out_size(N0 * N1 * (N2 / 2 + 1)) {}

  ~measurer_fft_3d() {
    if (fftw_plan_handle) {
      fftw_destroy_plan(fftw_plan_handle);
    }
    if (fftw_inverse_plan) {
      fftw_destroy_plan(fftw_inverse_plan);
    }
#ifdef SFGPU_CUFFT
    if (have_cufft) {
      cufftDestroy(cufft_plan);
      cudaFree(d_out);
    }
    if (have_cufft_inverse) {
      cufftDestroy(cufft_inverse_plan);
    }
#endif
  }

  size_t size_in() const { return n0 * n1 * n2; }
  size_t size_out() const { return out_size; }

  // Transform the real volume `in` (host memory, size n0*n1*n2). Returns the
  // half spectrum in host memory, valid until the next call.
  const std::complex<double> *execute_host(const double *in) {
    if (!fftw_plan_handle) {
      in_ptr.assign(size_in(), 0.);
      out_ptr.assign(out_size, 0.);
      fftw_plan_handle = fftw_plan_dft_r2c_3d(
          static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2),
          in_ptr.data(), reinterpret_cast<fftw_complex *>(out_ptr.data()),
          FFTW_MEASURE);
    }
    std::copy(in, in + size_in(), in_ptr.begin());
    fftw_execute(fftw_plan_handle);
    return out_ptr.data();
  }

  // Inverse (c2r, unnormalized) of execute_host: the half spectrum `in`
  // (host memory, size size_out()) to the real volume `out` (host memory,
  // size size_in()). `in` is not modified.
  void execute_inverse_host(const std::complex<double> *in, double *out) {
    if (!fftw_inverse_plan) {
      in_ptr.resize(size_in());
      out_ptr.resize(out_size);
      fftw_inverse_plan = fftw_plan_dft_c2r_3d(
          static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2),
          reinterpret_cast<fftw_complex *>(out_ptr.data()), in_ptr.data(),
          FFTW_MEASURE);
    }
    // c2r overwrites its input, so transform a copy
    std::copy(in, in + out_size, out_ptr.begin());
    fftw_execute(fftw_inverse_plan);
    std::copy(in_ptr.begin(), in_ptr.end(), out);
  }

#ifdef SFGPU_CUFFT
  // Transform the real volume `d_in` (device memory, size n0*n1*n2; not
  // modified). Returns the half spectrum in device memory, valid until the
  // next call.
  const cufftDoubleComplex *execute_device(const double *d_in) {
    if (!have_cufft) {
      if (cufftPlan3d(&cufft_plan, static_cast<int>(n0), static_cast<int>(n1),
                      static_cast<int>(n2), CUFFT_D2Z) != CUFFT_SUCCESS) {
        throw std::runtime_error("measurer_fft_3d: cufftPlan3d failed");
      }
      if (cudaMalloc(&d_out, out_size * sizeof(cufftDoubleComplex)) !=
          cudaSuccess) {
        cufftDestroy(cufft_plan);
        throw std::runtime_error("measurer_fft_3d: cudaMalloc failed");
      }
      have_cufft = true;
    }
    // An out-of-place D2Z transform leaves its input unchanged
    cufftExecD2Z(cufft_plan, const_cast<double *>(d_in), d_out);
    cudaDeviceSynchronize();
    return d_out;
  }

  // Inverse (Z2D, unnormalized) of execute_device: the half spectrum d_in
  // (device memory, size size_out(); overwritten, as cuFFT may do for C2R)
  // to the real volume d_real (device memory, size size_in()).
  void execute_inverse_device(cufftDoubleComplex *d_in, double *d_real) {
    if (!have_cufft_inverse) {
      if (cufftPlan3d(&cufft_inverse_plan, static_cast<int>(n0),
                      static_cast<int>(n1), static_cast<int>(n2),
                      CUFFT_Z2D) != CUFFT_SUCCESS) {
        throw std::runtime_error("measurer_fft_3d: cufftPlan3d (Z2D) failed");
      }
      have_cufft_inverse = true;
    }
    cufftExecZ2D(cufft_inverse_plan, d_in, d_real);
    cudaDeviceSynchronize();
  }
#endif
};

#endif
