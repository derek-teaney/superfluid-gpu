#ifndef MEASURER
#define MEASURER

// Measurer: the organiser of the measurements. It owns the shared services
// (MeasureContext: the model, the field bins, the 3D transforms) and a list
// of observables, each with its cadence in steps. The driver adds the
// observables it wants, then calls run() once per step:
//
//   measurer.add(std::make_unique<SitePass>(), ah.saveFrequency);
//   measurer.add(std::make_unique<FieldSpectra>(), ah.saveFrequencyFields);
//   ...
//
// add() calls the observable's setup(), which creates its datasets, and
// keeps it in the list if its cadence is > 0. run() measures (collective)
// and writes (rank 0) every observable whose cadence divides the step, in
// the order they were added.

#include "Observable.h"

#include <memory>
#include <utility>
#include <vector>

class Measurer {
public:
  Measurer(ModelA *model, Output &out) : ctx_(model), out_(out) {}

  // Set up obs (datasets) and measure it every `every` steps (never if 0)
  void add(std::unique_ptr<Observable> obs, int every);

  // Measure and write the observables due at this step
  void run(int step, Vec solution);

  MeasureContext &context() { return ctx_; }

private:
  MeasureContext ctx_;
  Output &out_;
  std::vector<std::pair<std::unique_ptr<Observable>, int>> list_;
};

#endif
