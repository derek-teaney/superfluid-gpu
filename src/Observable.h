#ifndef OBSERVABLE_H
#define OBSERVABLE_H

// The pieces every measurement shares, and the interface of a measurement.
//
// Measurer (measurer.h) owns one MeasureContext and a list of observables,
// each with its cadence. An observable owns its result arrays, its
// long-lived buffers and its datasets: setup() allocates and creates the
// datasets, measure() fills its arrays (collective), write() appends one row
// to each of its datasets (rank 0, where the file is open).

#include "ModelA.h"
#include "ShellBins.h"
#include "Transform3D.h"
#include "ntuple.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

// The HDF5 file of one event, open on rank 0 only
class Output {
public:
  Output() = default;
  Output(const std::string &filename, bool open_here);
  ~Output();
  Output(const Output &) = delete;
  Output &operator=(const Output &) = delete;

  // Whether the file is open on this rank (rank 0)
  bool active() const { return file_ >= 0; }

  // A dataset of rows of shape dims (nullptr where the file is not open)
  template <std::size_t R>
  std::unique_ptr<ntuple<R>> dataset(const std::array<size_t, R> &dims,
                                     const std::string &name) const {
    if (!active()) return nullptr;
    return std::make_unique<ntuple<R>>(dims, name, file_);
  }

  // A string attribute on the root group (e.g. code_commit)
  void write_attribute(const std::string &name, const std::string &value);

private:
  hid_t file_ = -1;
};

// The radial bins of the field spectra and the kick correlations (hybrid
// exact/log, see ShellBins.h): the edges in |k|, the mode count and mean |k|
// per bin, and the one-byte table that bins a mode on the fly
struct FieldBins {
  int nbins = 0;
  std::vector<double> edges;   // nbins + 1 edges in |k|
  std::vector<double> kbins;   // mean |k| per bin
  std::vector<double> Nshell;  // mode count per bin (full k-space weight)
  ShellBinTable table;

  explicit FieldBins(const ModelA &model);
};

// Shared services, owned once by Measurer and handed to every observable
struct MeasureContext {
  ModelA *model;
  PetscInt N;
  FieldBins bins;

  explicit MeasureContext(ModelA *m);

  // The 3D transforms, made on first use (they allocate a block per rank and
  // the full volume on rank 0)
  Transform3D &fft();

private:
  std::unique_ptr<Transform3D> fft_;
};

class Observable {
public:
  virtual std::string name() const = 0;

  // Allocate and create the datasets (out is inactive off rank 0)
  virtual void setup(MeasureContext &ctx, Output &out) = 0;

  // Fill this observable's arrays from field (collective)
  virtual void measure(MeasureContext &ctx, Vec field) = 0;

  // Append one row to each dataset (rank 0). prefix selects a second set of
  // datasets where an observable has one (the field spectra of a coarsening
  // write "coarsen_"); "" means the observable's own names.
  virtual void write(Output &out, const std::string &prefix) = 0;

  virtual ~Observable() = default;
};

#endif
