<img src="assets/icon.svg" width="64" height="64" alt="">

# CS380 particle system: CUDA depth sorting

A real-time particle system for the CS380 GPGPU course. CUDA simulates millions of particles, sorts them back to front by depth every frame, and OpenGL draws them with alpha blending.

The project compares implementations. Each component is built as a sequence of steps, from a simple baseline to an optimized kernel, and every step is benchmarked against the one before it.

![Sorted vs unsorted rendering](results/20261110-154959_nvidia-geforce-rtx-5080/figures/visual_comparison.png)

## Contents

- [Why sort particles?](#why-sort-particles)
- [Quick start](#quick-start)
- [The optimization steps](#the-optimization-steps)
- [Testing](#testing)
- [Benchmarking](#benchmarking)
- [Plotting results](#plotting-results)
- [Source layout](#source-layout)

## Why sort particles?

Transparent particles are drawn with "over" blending: each new particle is painted on top of what is already there. If a far particle is drawn after a near one, it wrongly appears in front. Drawing back to front fixes that, so the particles must be sorted by distance from the camera, every frame, as the particles and the camera move.

In the image above, the unsorted fountain shows its inner jet through the outer spray. Across the four scenes, sorting changes 4–16% of the pixels.

## Quick start

### Requirements

- Windows 10 or 11 with an NVIDIA GPU
- CUDA Toolkit 12.8 or newer (tested with 13.3; RTX 50-series GPUs need 12.8+)
- Visual Studio 2022 or 2026 with the C++ workload and the CUDA Visual Studio integration
- CMake 3.24 or newer
- Internet access on the first configure, to download GLFW, GLM and Dear ImGui (glad is included in `third_party/`)
- For plots only: [uv](https://docs.astral.sh/uv/), on any OS, no GPU needed

### Build, test, run

From PowerShell in the repository root:

```powershell
.\scripts\build.ps1     # configure and build Release into build\
.\scripts\test.ps1      # unit tests + end-to-end test
.\scripts\run.ps1       # interactive viewer
```

The build targets the GPU in your machine. To build for a different GPU, add `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (for example `89`) when configuring.

### The viewer

```powershell
.\scripts\run.ps1 --scene smoke --n 2000000
.\scripts\run.ps1 --scene fountain --sort none                # show the blending artifacts
.\scripts\run.ps1 --scene galaxy --frames 300 --screenshot galaxy.png
```

There are four scenes: `fountain`, `galaxy`, `smoke` and `swarm`. The side panel switches the scene, particle count, pipeline mode, sort algorithm and key width while the viewer runs, and shows how long each stage of the frame takes.

| Input | Action |
|---|---|
| Left-drag | orbit the camera |
| Scroll | zoom |
| Space | pause |
| R | restart the scene |
| H | hide the panel |

Every command-line option is listed at the top of [src/app/main.cpp](src/app/main.cpp).

## The optimization steps

Each frame runs four stages: **simulate → compute depth keys → sort → draw**. The tables show the steps for each stage in the order they were built. Every step stays in the code, so any two can be compared directly.

Times are medians of 20 runs on an RTX 5080 (CUDA 13.3). "×" is the speedup over the previous row.

### Scan (prefix sum)

A radix sort needs a prefix sum to turn digit counts into output positions, so the scan is built first. Code: [src/scan/](src/scan).

| Step | What changes | 16M values |
|---|---|---:|
| Hillis–Steele | one kernel launch per doubling offset, all in global memory | 4.51 ms |
| Blelloch | work-efficient tree on 1024-value tiles in shared memory | 0.386 ms (11.7×) |
| + padding | removes shared-memory bank conflicts | 0.354 ms (1.09×) |
| Warp shuffle | `__shfl_up_sync` instead of shared-memory trees | 0.347 ms (1.02×) |
| + thread coarsening | 8 values per thread, coalesced loads through shared memory | 0.342 ms (1.01×) |
| CUB (reference) | NVIDIA's library scan, one pass over memory | 0.177 ms |

At large sizes all tiled scans hit the same memory limit, because they read and write the data twice. CUB does it in one pass, hence its 2× lead.

### Sort

Sorting (depth key, particle index) pairs, using real depth keys from the galaxy scene. Code: [src/sort/](src/sort).

| Step | What changes | 4M keys | 16M keys |
|---|---|---:|---:|
| CPU `std::sort` | single-threaded baseline | 239 ms | – |
| Bitonic, global | sorting network, one launch per step | 4.66 ms | 83.8 ms |
| Bitonic, shared memory | small steps run in one launch per 2048-key tile | 2.86 ms (1.6×) | 31.1 ms (2.7×) |
| Radix, 1 bit per pass | flag, scan, scatter, 32 times | 4.50 ms (0.6×) | 31.7 ms (1.0×) |
| Radix, 4 bits per pass | each block sorts its tile in shared memory and writes contiguous runs; 8 passes | 1.86 ms (2.4×) | 8.26 ms (3.8×) |
| + warp-shuffle scans | faster block-level scans inside the local sort | 1.16 ms (1.6×) | 5.84 ms (1.4×) |
| + 4 keys per thread | thread coarsening | 0.82 ms (1.4×) | 5.48 ms (1.1×) |
| + 8 bits per pass | 4 passes instead of 8 | 0.67 ms (1.2×) | 3.17 ms (1.7×) |
| CUB (reference) | NVIDIA's library radix sort | 0.27 ms | 1.50 ms |

The 1-bit radix sort is slower than the shared-memory bitonic sort, despite better complexity, because 32 full passes through memory cost more than the extra comparisons. The radix sorts take the same time on every key distribution tested, and all are stable.

### Simulation

One update step with 16 attractors. Code: [src/sim/sim_kernels.cu](src/sim/sim_kernels.cu).

| Step | What changes | 4M particles |
|---|---|---:|
| CPU | single-threaded baseline | 137 ms |
| GPU, array of structs | one thread per particle; 64-byte structs that also hold render data | 0.674 ms (203×) |
| Struct of arrays | two `float4` arrays holding only what the update reads | 0.335 ms (2.0×) |
| + constant memory | attractors in `__constant__` | 0.335 ms (1.0×) |
| + shared memory | attractors staged per block (alternative to constant memory) | 0.336 ms (1.0×) |
| + fast `rsqrtf` | hardware reciprocal square root | 0.338 ms (1.0×) |

With 16 attractors the kernel is limited by memory bandwidth, so only the data layout matters. With 1024 attractors it becomes limited by arithmetic, and `rsqrtf` halves the time (1.54 → 0.81 ms at 1M particles).

### Full frame

Simulate, sort and draw the galaxy scene. Code: [src/app/pipeline.cu](src/app/pipeline.cu).

| Step | What changes | 1M particles | 4M particles |
|---|---|---:|---:|
| CPU | everything on the host, upload to OpenGL every frame | 69.7 ms | – |
| GPU + host round trip | CUDA does the work, copies the results to the host, OpenGL uploads them again | 8.38 ms (8.3×) | 33.9 ms |
| GPU + CUDA-OpenGL interop | CUDA writes the OpenGL buffers directly | 0.66 ms (12.7×) | 2.30 ms (14.7×) |
| + fused key kernel | the simulation kernel also writes the depth keys | 0.68 ms (1.0×) | 2.25 ms (1.0×) |
| + 16-bit keys | half the radix passes; no visible difference in the image | 0.57 ms (1.2×) | 1.92 ms (1.2×) |

Sorted drawing is also faster than unsorted drawing (0.21 ms vs 0.39 ms at 1M particles), because consecutive points land near each other on screen.

## Testing

```powershell
.\scripts\test.ps1          # both suites
.\scripts\test.ps1 -Unit    # unit tests only
```

**Unit tests** (`particles_tests.exe`, no window) compare every GPU implementation with a CPU reference:

- **Scan**: every variant equals the CPU result, on 22 sizes around tile boundaries from 1 to 3M, and in place.
- **Sort**: every variant on 6 key patterns (uniform, all equal, sorted, reversed, few unique, near the maximum) and 22 sizes. Keys must be sorted, every particle index must appear exactly once, and the radix sorts must match `std::stable_sort` exactly. Partial key widths and every digit width are tested too.
- **Keys**: CPU and GPU depth keys are bit-identical and order particles back to front.
- **Simulation**: every GPU variant matches the CPU after 8 steps, in every scene.

**End-to-end test** (`particles.exe --selftest`) runs the whole pipeline in a hidden OpenGL window:

- For every scene and sort algorithm, after 30 frames with a moving camera, the draw order contains every particle once and goes back to front.
- The image drawn in GPU-sorted order is pixel-identical to the image drawn in CPU-sorted order. The unsorted image differs.
- The CPU, round-trip and interop pipelines all produce sorted output, and round trip and interop draw identical images.

Both suites are also registered with CTest: `ctest --test-dir build -C Release`.

## Benchmarking

```powershell
.\scripts\bench.ps1                                # all experiments, about 5 minutes
.\scripts\bench.ps1 -Quick                         # fewer sizes and runs, about 30 seconds
.\scripts\bench.ps1 -Experiments sort,radix_bits   # selected experiments
```

| Experiment | What it measures |
|---|---|
| `scan` | every scan variant, 16K to 16M values |
| `sort` | every sort variant on scene depth keys and on random keys, 16K to 16M |
| `sort_dist` | sort variants on 5 key patterns at 4M |
| `radix_bits` | radix sort with 1, 2, 4 and 8 bits per pass |
| `key_bits` | 32-bit vs 16-bit depth keys |
| `sim` | every simulation variant, 16K to 16M particles |
| `sim_attractors` | simulation variants with 0 to 1024 attractors |
| `pipeline` | full frames per pipeline mode, with the time of each stage |
| `visual` | sorted, unsorted and 16-bit screenshots of each scene, with image differences |

How measurements are taken:

- GPU work is timed with CUDA events. Each measurement starts with 250 ms of sustained work so the GPU reaches full clock speed; without it, timings varied by up to 2×.
- The L2 cache (64 MB on an RTX 5080) is flushed before every timed run, so small inputs aren't timed from cache.
- 3 warmup runs, then 20 timed runs (5 for the CPU baselines, which stop at 4M elements).

### Result format

Each benchmark run creates a folder `results/<date>-<time>_<gpu>/` containing:

| File | Contents |
|---|---|
| `meta.json` | GPU, CPU, CUDA and driver versions, compiler, git commit, benchmark settings |
| `<experiment>.csv` | one row per timed run |
| `images/` | screenshots from the `visual` experiment |

Every CSV has the same columns:

```csv
experiment,variant,n,distribution,param,param_value,metric,rep,value
sort,radix_block_warp,4194304,scene,-,-,time_ms,0,1.155
radix_bits,radix_block_coarse,4194304,scene,radix_bits,8,time_ms,3,0.6671
pipeline,gpu_interop,1048576,galaxy,-,-,sort_ms,7,0.2190
```

| Column | Meaning |
|---|---|
| `variant` | the implementation step |
| `n` | number of elements or particles |
| `distribution` | input data or scene name |
| `param`, `param_value` | an extra swept parameter (for example `radix_bits`, `8`), or `-` |
| `metric` | what `value` measures, for example `time_ms` or `sort_ms` |
| `rep` | index of the timed run |

Individual runs are stored rather than averages, so the analysis can compute medians, percentiles or confidence intervals afterward. The format is defined in [src/bench/results.h](src/bench/results.h).

A complete run from an RTX 5080 is included in [results/20261110-154959_nvidia-geforce-rtx-5080](results/20261110-154959_nvidia-geforce-rtx-5080).

## Plotting results

Plotting is separate from the C++ code. It runs on any OS and needs no GPU:

```sh
uv run --project analysis analysis/plot.py results/<run>
uv run --project analysis analysis/plot.py results/<run> --format pdf png svg --output report/figures
```

This writes PDF and PNG figures to `results/<run>/figures/` and a table summary to `results/<run>/summary.md`.

| Figure | What it shows |
|---|---|
| `scan_ladder`, `sort_ladder`, `sim_ladder`, `pipeline_ladder` | each step's time at two sizes, labeled with its speedup over the previous step |
| `*_runtime`, `pipeline_frame` | time vs size for every step, with the spread between the 25th and 75th percentile |
| `*_step_speedup` | each step's speedup over the previous step at every size |
| `sort_throughput` | sorted keys per second |
| `sort_distribution`, `radix_bits`, `key_bits`, `sim_attractors` | parameter sweeps |
| `pipeline_breakdown` | where each frame's time goes |
| `visual_comparison` | sorted vs unsorted images |

The order of the steps and the step each one is compared against are defined in [analysis/ladders.py](analysis/ladders.py). The figure style is in [analysis/publication.mplstyle](analysis/publication.mplstyle).

![Sort steps, before and after](results/20261110-154959_nvidia-geforce-rtx-5080/figures/sort_ladder.png)

## Source layout

| Folder | Contents |
|---|---|
| `src/common/` | CUDA helpers, math shared by CPU and GPU, PNG writer, system info |
| `src/scan/` | scan variants and the block-level scans reused by the radix sort |
| `src/sort/` | depth keys, CPU sort, bitonic sorts, radix sorts, CUB wrapper |
| `src/sim/` | particle model, scenes, simulation kernels |
| `src/render/` | OpenGL window, camera, particle renderer |
| `src/app/` | frame pipeline, viewer, end-to-end test |
| `src/bench/` | benchmark runner and result writer |
| `tests/` | unit tests |
| `analysis/` | plotting scripts |
| `scripts/` | PowerShell commands for building, testing, running and benchmarking |
