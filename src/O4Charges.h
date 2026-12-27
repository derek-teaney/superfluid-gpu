#ifndef O4CHARGES_H
#define O4CHARGES_H

// Contraction of the six stored charges with a unit vector n, callable from
// host loops and Kokkos kernels (measurer refactor, stage 2).
//
// The charges are stored as rho = (A_1, A_2, A_3, V_1, V_2, V_3) at
// ModelAData::OffsetA .. OffsetA + 5. For n = e_0:
//   contract_rho(n, rho)              = (0, rho_0, rho_1, rho_2)   axial
//   contract_rho(n, dualize_rho(rho)) = (0, rho_3, rho_4, rho_5)   vector
// Same formulas, in the same order, as the templates contract_rho and
// dualize_rho of measurer.cxx (slice averages).

#ifdef SFGPU_KOKKOS
#include <Kokkos_Core.hpp>
#define O4CHARGES_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#define O4CHARGES_FUNCTION inline
#endif

namespace O4Charges {

// Component a of contract_rho(n, rho)
O4CHARGES_FUNCTION double contract_rho(const double n[4], const double r[6],
                                       int a) {
  switch (a) {
  case 0: return -(n[1] * r[0]) - n[2] * r[1] - n[3] * r[2];
  case 1: return n[0] * r[0] + n[3] * r[4] - n[2] * r[5];
  case 2: return n[0] * r[1] - n[3] * r[3] + n[1] * r[5];
  default: return n[0] * r[2] + n[2] * r[3] - n[1] * r[4];
  }
}

// dualize_rho: the axial and vector halves swapped
O4CHARGES_FUNCTION void dualize_rho(const double r[6], double out[6]) {
  out[0] = r[3]; out[1] = r[4]; out[2] = r[5];
  out[3] = r[0]; out[4] = r[1]; out[5] = r[2];
}

} // namespace O4Charges

#endif
