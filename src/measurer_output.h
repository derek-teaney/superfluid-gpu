#ifndef MEASURER_OUTPUT
#define MEASURER_OUTPUT

#include "measurer.h"
#include <array>
#include <complex>
#include <vector>

#ifndef MODELA_NO_HDF5
#include "ntuple.h"
#else
#define MODELA_TXTOUTPUT
#endif

// Interface for output of measurements
class measurer_output {
public:
  virtual ~measurer_output() { ; }
  virtual void save(const std::string &what) = 0;
  // Optional secondary outputs on their own save cadence. Backends that do not
  // implement them (e.g. the text backend) fall back to these no-op defaults.
  virtual void save_topcharge(const std::string &what) {}
  virtual void save_field_spectra(const std::string &what) {}
  virtual void save_coarsening(const std::string &what) {}
};

////////////////////////////////////////////////////////////////////////

// Minimal output of scalar array to a text file
class measurer_output_txt : public measurer_output {
public:
  measurer_output_txt(Measurer *in, const std::string &filename);
  ~measurer_output_txt();
  virtual void save(const std::string &what);

private:
  Measurer *measure;
  PetscViewer averages_asciiviewer;
};

////////////////////////////////////////////////////////////////////////
#ifndef MODELA_NO_HDF5
// The purpose of this class is to output the data from the measurer to a hdf5
// file. The intended usage is to call the measurement function of the measurer,
// which loads the data into the measurer class. This class writes the data to a
// file. The data is output in a format that is easy to read and analyze.
class measurer_output_fasthdf5 : public measurer_output {
public:
  // Opens the hdf5 file for writing in the given mode
  measurer_output_fasthdf5(Measurer *in, const std::string filename,
                           const PetscFileMode &mode);
  // Closes the hdf5 file
  ~measurer_output_fasthdf5();
  //  Computes the contents of the data from measurer to the output file
  virtual void save(const std::string &what = "") override;
  virtual void save_topcharge(const std::string &what = "") override;
  virtual void save_field_spectra(const std::string &what = "") override;
  virtual void save_coarsening(const std::string &what = "") override;
  // Diffusion time tau of the last coarsening spectrum (and tau/dt), and
  // the start time t_start of its coarsening
  void save_coarsening_time(double tau, double step, double t_start);
  // Charge-kick diagnostics (Measurer::measure_charge_kick)
  void save_charge_kick();
  // A string attribute on the root group of the file (e.g. code_commit)
  void write_attribute(const std::string &name, const std::string &value);

private:
  Measurer *measure;
  hid_t file_id;

  // One dimensional quantities
  std::unique_ptr<ntuple<1>> scalars;
  // Time of the measurement is also recorded.
  std::unique_ptr<ntuple<1>> timeout;
  // Total energy (see Measurer::energy)
  std::unique_ptr<ntuple<1>> energy;
  // n_0 moments and site histogram (see Measurer::computeN0Stats)
  std::unique_ptr<ntuple<1>> n0moments;
  std::unique_ptr<ntuple<1>> n0hist;
  std::unique_ptr<ntuple<1>> n0relation;

  // Output
  std::unique_ptr<ntuple<2>> wallx;
  std::unique_ptr<ntuple<2>> wally;
  std::unique_ptr<ntuple<2>> wallz;

  // Output of fourier info
  std::unique_ptr<ntuple<3>> wallx_k;
  std::unique_ptr<ntuple<3>> wally_k;
  std::unique_ptr<ntuple<3>> wallz_k;

  // Output of fourier info rotated
  std::unique_ptr<ntuple<3>> wallx_k_rotated;
  std::unique_ptr<ntuple<3>> wally_k_rotated;
  std::unique_ptr<ntuple<3>> wallz_k_rotated;

  // Output of phase info
  std::unique_ptr<ntuple<2>> wallx_phase;
  std::unique_ptr<ntuple<2>> wally_phase;
  std::unique_ptr<ntuple<2>> wallz_phase;

  // Output of fourier phase info
  std::unique_ptr<ntuple<3>> wallx_phase_k;
  std::unique_ptr<ntuple<3>> wally_phase_k;
  std::unique_ptr<ntuple<3>> wallz_phase_k;
  
  // Spherically-averaged Fourier readout of the topological charge density.
  // topcharge_Sk is a time series (one row per save).  The zero mode is stored
  // as [real, imag].  The (time independent) |k| bin centers and per-shell mode
  // counts are written once.  The FFT normalization and radial binning are
  // recorded as string attributes on the file (see the constructor).
  std::unique_ptr<ntuple<1>> topcharge_sk;
  std::unique_ptr<ntuple<1>> topcharge_zero;
  std::unique_ptr<ntuple<1>> topcharge_kbins;
  std::unique_ptr<ntuple<1>> topcharge_nshell;
  bool topcharge_static_written = false;

  // Radially binned 3D spectra of the transverse fields pi_a and A_a.
  // Per-bin power spectra and cross-spectrum, written each save.
  // Bin edges, mean |k| and mode counts written once.
  std::unique_ptr<ntuple<1>> fields_Pphi;
  std::unique_ptr<ntuple<1>> fields_PAA;
  std::unique_ptr<ntuple<1>> fields_ReC;
  std::unique_ptr<ntuple<1>> fields_PVV; // only with vector_spectra
  // Fixed-frame spectra, only with fixed_frame_spectra (rows = fields_time)
  std::unique_ptr<ntuple<1>> fixed_Pphi0;
  std::unique_ptr<ntuple<1>> fixed_PphiT;
  std::unique_ptr<ntuple<1>> fixed_PA;
  std::unique_ptr<ntuple<1>> fixed_PV;
  std::unique_ptr<ntuple<1>> fixed_ReAV;
  std::unique_ptr<ntuple<1>> fields_time;
  std::unique_ptr<ntuple<1>> fields_kbins;
  std::unique_ptr<ntuple<1>> fields_nshell;
  std::unique_ptr<ntuple<1>> fields_bin_edges;
  bool fields_static_written = false;

  // Coarsening: same format as field spectra, separate datasets.
  // Also records the diffusion time of each spectrum.
  std::unique_ptr<ntuple<1>> coarsen_Pphi;
  std::unique_ptr<ntuple<1>> coarsen_PAA;
  std::unique_ptr<ntuple<1>> coarsen_ReC;
  std::unique_ptr<ntuple<1>> coarsen_PVV; // only with vector_spectra
  std::unique_ptr<ntuple<1>> coarsen_step; // tau / dt (not an integer)
  std::unique_ptr<ntuple<1>> kick_time, kick_kbins, kick_nshell, kick_l2,
      kick_eps, kick_Z;
  std::unique_ptr<ntuple<2>> kick_N, kick_X, kick_XT0, kick_XT;
  bool kick_static_written = false;
  std::unique_ptr<ntuple<1>> coarsen_time; // diffusion time tau
  std::unique_ptr<ntuple<1>> coarsen_tstart; // start of its coarsening
  std::unique_ptr<ntuple<1>> coarsen_kbins;
  std::unique_ptr<ntuple<1>> coarsen_nshell;
  std::unique_ptr<ntuple<1>> coarsen_bin_edges;
  bool coarsen_static_written = false;
};
#endif
#endif
