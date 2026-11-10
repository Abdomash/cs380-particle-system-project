// Canonical result format. One run = one directory:
//
//   results/<YYYYmmdd-HHMMSS>_<gpu>/
//     meta.json            hardware, toolchain, git commit, command line, settings
//     <experiment>.csv     one row per measured repetition (tidy / long format)
//     images/              screenshots from the "visual" experiment
//
// Every CSV has the same columns:
//
//   experiment,variant,n,distribution,param,param_value,metric,rep,value
//
//   variant       implementation step (e.g. radix_block_warp)
//   n             problem size (elements or particles)
//   distribution  input data (uniform, scene, ...) or scene name; "-" if none
//   param         name of the swept parameter other than n, or "-"
//   param_value   its value, or "-"
//   metric        what value measures (time_ms, sim_ms, mean_abs_diff, ...)
//   rep           repetition index after warmup
//   value         the measurement
//
// Raw repetitions (not means) are stored so the analysis can choose medians,
// percentiles or confidence intervals later.
#pragma once
#include <cstdio>
#include <map>
#include <string>

class ResultWriter {
public:
    explicit ResultWriter(std::string dir);
    ~ResultWriter();
    const std::string& dir() const { return dir_; }

    void add(const std::string& experiment, const std::string& variant, long long n, const std::string& distribution,
             const std::string& param, const std::string& paramValue, const std::string& metric, int rep,
             double value);
    void writeMeta(const std::string& json);
    void flush();

private:
    std::string dir_;
    std::map<std::string, FILE*> files_;
};

bool makeDirs(const std::string& path);
std::string timestampForPath();
std::string timestampIso();
