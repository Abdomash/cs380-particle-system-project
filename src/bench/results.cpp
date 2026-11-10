#include "bench/results.h"

#include <chrono>
#include <ctime>
#include <filesystem>

ResultWriter::ResultWriter(std::string dir) : dir_(std::move(dir)) { makeDirs(dir_); }

ResultWriter::~ResultWriter() {
    for (auto& kv : files_) std::fclose(kv.second);
}

void ResultWriter::add(const std::string& experiment, const std::string& variant, long long n,
                       const std::string& distribution, const std::string& param, const std::string& paramValue,
                       const std::string& metric, int rep, double value) {
    FILE*& f = files_[experiment];
    if (!f) {
        f = std::fopen((dir_ + "/" + experiment + ".csv").c_str(), "w");
        if (!f) {
            std::perror(("cannot open " + experiment + ".csv").c_str());
            std::exit(1);
        }
        std::fprintf(f, "experiment,variant,n,distribution,param,param_value,metric,rep,value\n");
    }
    std::fprintf(f, "%s,%s,%lld,%s,%s,%s,%s,%d,%.6g\n", experiment.c_str(), variant.c_str(), n, distribution.c_str(),
                 param.c_str(), paramValue.c_str(), metric.c_str(), rep, value);
}

void ResultWriter::writeMeta(const std::string& json) {
    FILE* f = std::fopen((dir_ + "/meta.json").c_str(), "w");
    if (!f) return;
    std::fputs(json.c_str(), f);
    std::fputc('\n', f);
    std::fclose(f);
}

void ResultWriter::flush() {
    for (auto& kv : files_) std::fflush(kv.second);
}

bool makeDirs(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    return !ec;
}

static std::tm localNow() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    return tm;
}

std::string timestampForPath() {
    std::tm tm = localNow();
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y%m%d-%H%M%S", &tm);
    return buf;
}

std::string timestampIso() {
    std::tm tm = localNow();
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", &tm);
    return buf;
}
