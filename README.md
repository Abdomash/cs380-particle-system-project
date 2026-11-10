<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="">

# CUDA Particle System with Depth Sorting

**Millions of transparent particles, simulated, sorted and drawn on the GPU every frame.**

A CS380 GPGPU project that builds every component step by step, from a naive baseline to an optimized kernel, and measures each step against the one before it.

![CUDA 12.8+](https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white)
![OpenGL 4.6](https://img.shields.io/badge/OpenGL-4.6-5586A4?logo=opengl&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![Python](https://img.shields.io/badge/plots-Python%20%2B%20uv-3776AB?logo=python&logoColor=white)

[Features](#features) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Testing](#testing) · [Benchmarks](#benchmarks) · [Layout](#project-layout)

</div>

<table>
  <tr>
    <td><img src="results/20261110-154959_nvidia-geforce-rtx-5080/images/fountain_sorted.png" alt="Fountain scene"></td>
    <td><img src="results/20261110-154959_nvidia-geforce-rtx-5080/images/galaxy_sorted.png" alt="Galaxy scene"></td>
  </tr>
  <tr>
    <td align="center"><b>Fountain</b>: gravity, drag, floor bounce</td>
    <td align="center"><b>Galaxy</b>: orbiting disc around moving attractors</td>
  </tr>
  <tr>
    <td><img src="results/20261110-154959_nvidia-geforce-rtx-5080/images/smoke_sorted.png" alt="Smoke scene"></td>
    <td><img src="results/20261110-154959_nvidia-geforce-rtx-5080/images/swarm_sorted.png" alt="Swarm scene"></td>
  </tr>
  <tr>
    <td align="center"><b>Smoke</b>: buoyant plume with turbulence</td>
    <td align="center"><b>Swarm</b>: 16 attracting and repelling points</td>
  </tr>
</table>

## Features

- 🎆 **Real-time viewer.** Four scenes, millions of particles, every setting switchable while it runs.
- ⚡ **Simulation on the GPU.** One CUDA thread per particle, with forces from gravity, drag, turbulence and attractors.
- 🔀 **Depth sort every frame.** A custom GPU radix sort orders particles back to front for correct transparency.
- 🔗 **No CPU round trip.** CUDA writes straight into OpenGL buffers through CUDA-OpenGL interop.
- 🪜 **Optimization ladders.** Scan, sort, simulation and the frame pipeline each come in 5–9 versions you can compare.
- 📊 **Built-in benchmarks.** One command measures every version and saves raw timings in a single CSV format.
- 📈 **Report-ready plots.** A Python script turns any benchmark run into PDF/PNG figures and Markdown tables.
- ✅ **Tested end to end.** 4,357 unit checks against CPU references, plus pixel-exact rendering tests.

## How it works

### The problem: transparency needs order

Particles are drawn as soft, semi-transparent sprites using "over" blending, where each sprite is painted on top of what's already there. If a far particle is drawn after a near one, it wrongly shows in front. The fix is to draw from back to front, so every frame the particles are sorted by their distance from the camera.

<p align="center">
  <img src="results/20261110-154959_nvidia-geforce-rtx-5080/figures/visual_comparison.png" width="85%" alt="Sorted vs unsorted rendering">
  <br><sub>Left: sorted back to front. Right: unsorted, where far particles bleed through. Sorting changes 4–16% of the pixels.</sub>
</p>

### One frame

```mermaid
flowchart LR
    A["Simulate<br/><sub>CUDA: one thread per particle</sub>"] --> B["Depth keys<br/><sub>distance → sortable integer</sub>"]
    B --> C["Radix sort<br/><sub>(key, particle index) pairs</sub>"]
    C --> D["Draw<br/><sub>OpenGL: sorted index buffer</sub>"]
    D -.-> A
```

1. **Simulate.** Each particle moves one time step under gravity, drag, swirl, turbulence and point attractors. Expired particles respawn in place, so the count stays fixed.
2. **Compute depth keys.** Each particle's depth along the camera's view direction becomes an unsigned integer whose order matches back-to-front order. Keys are 32-bit, or 16-bit to halve the sorting work.
3. **Sort.** A GPU radix sort orders (key, particle index) pairs. Only the 4-byte indices move, not the particles.
4. **Draw.** OpenGL uses the sorted indices as its element buffer and draws the particles as point sprites in that order.

All four stages work on the same GPU buffers. CUDA maps the OpenGL buffers, writes to them, and hands them back, so no data crosses to the CPU.

### Built step by step

Each component started as the simplest version that works. Each later step changes one thing, and every step stays in the code so any two can be compared.

| Component | Steps, in order |
|---|---|
| **Scan** (prefix sum, used by the sort) | CPU → Hillis–Steele → Blelloch in shared memory → bank-conflict padding → warp shuffle → thread coarsening · *CUB reference* |
| **Sort** | CPU `std::sort` → bitonic → bitonic in shared memory → 1-bit radix → 4-bit block-local radix → warp-shuffle scans → thread coarsening → 8-bit digits · *CUB reference* |
| **Simulation** | CPU → GPU array of structs → struct of arrays → constant memory / shared memory → fast `rsqrtf` |
| **Frame pipeline** | CPU → GPU with host round trip → CUDA-OpenGL interop → fused key kernel → 16-bit keys |

## Results

Measured on an RTX 5080 with CUDA 13.3. Each time is the median of 20 runs. The full data is in [`results/`](results/20261110-154959_nvidia-geforce-rtx-5080).

| | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| Full frame, 1M particles | 69.7 ms (CPU) | **0.57 ms** | 123× |
| Sort, 4M keys | 239 ms (CPU `std::sort`) | **0.67 ms** | 360× |
| Sort, 16M keys | 83.8 ms (bitonic on the GPU) | **3.17 ms** | 26× |
| Simulation, 4M particles | 0.674 ms (array of structs) | **0.335 ms** | 2.0× |
| Frame transfer, 1M particles | 7.8 ms (host round trip) | **0.07 ms** (interop) | 117× |

<p align="center">
  <img src="results/20261110-154959_nvidia-geforce-rtx-5080/figures/sort_ladder.png" width="90%" alt="Sort optimization steps">
</p>

### What the measurements show

- **Memory traffic decides most results.** The 1-bit radix sort has better complexity than bitonic sort but is slower, because it makes 32 full passes through memory. Going to 4- and then 8-bit digits cuts the passes to 8 and 4.
- **Data layout beats memory tricks.** Switching to a struct of arrays halves simulation time. Constant and shared memory for the attractors change almost nothing, because the cache already serves them.
- **Math only matters when the kernel is compute bound.** `rsqrtf` makes no difference with 16 attractors, but halves the time with 1024.
- **Interop is the biggest single win.** Copying results through the CPU takes 93% of the frame.
- **Sorting nearly pays for itself.** Drawing in sorted order is 1.9× faster than unsorted, because consecutive sprites land near each other on screen.
- **CUB is still 2–2.5× faster** than the best custom sort, thanks to its single-pass design. It is included as a reference.

<details>
<summary><b>Step-by-step numbers for every component</b></summary>

"×" is the speedup over the previous row.

**Scan, 16M values**

| Step | What changes | Time |
|---|---|---:|
| Hillis–Steele | one launch per doubling offset, global memory only | 4.51 ms |
| Blelloch | work-efficient tree on 1024-value tiles in shared memory | 0.386 ms (11.7×) |
| + padding | removes shared-memory bank conflicts | 0.354 ms (1.09×) |
| Warp shuffle | `__shfl_up_sync` instead of shared-memory trees | 0.347 ms (1.02×) |
| + coarsening | 8 values per thread, coalesced loads | 0.342 ms (1.01×) |
| CUB | library reference, one pass over memory | 0.177 ms |

**Sort, scene depth keys**

| Step | What changes | 4M | 16M |
|---|---|---:|---:|
| CPU `std::sort` | single-threaded baseline | 239 ms | – |
| Bitonic | sorting network, one launch per step | 4.66 ms | 83.8 ms |
| + shared memory | small steps in one launch per 2048-key tile | 2.86 ms (1.6×) | 31.1 ms (2.7×) |
| Radix, 1 bit | flag, scan, scatter, 32 passes | 4.50 ms (0.6×) | 31.7 ms (1.0×) |
| Radix, 4 bits, block-local | tiles sorted in shared memory, 8 passes | 1.86 ms (2.4×) | 8.26 ms (3.8×) |
| + warp-shuffle scans | faster scans inside each block | 1.16 ms (1.6×) | 5.84 ms (1.4×) |
| + 4 keys per thread | thread coarsening | 0.82 ms (1.4×) | 5.48 ms (1.1×) |
| + 8-bit digits | 4 passes instead of 8 | 0.67 ms (1.2×) | 3.17 ms (1.7×) |
| CUB | library reference | 0.27 ms | 1.50 ms |

**Simulation, 4M particles, 16 attractors**

| Step | What changes | Time |
|---|---|---:|
| CPU | single-threaded baseline | 137 ms |
| GPU, array of structs | 64-byte structs that also hold render data | 0.674 ms (203×) |
| Struct of arrays | two `float4` arrays with only the fields the update needs | 0.335 ms (2.0×) |
| + constant memory | attractors in `__constant__` | 0.335 ms (1.0×) |
| + shared memory | attractors staged per block | 0.336 ms (1.0×) |
| + fast `rsqrtf` | hardware reciprocal square root | 0.338 ms (1.0×) |

**Full frame, galaxy scene**

| Step | What changes | 1M | 4M |
|---|---|---:|---:|
| CPU | everything on the host | 69.7 ms | – |
| GPU + host round trip | results copied to the CPU and uploaded again | 8.38 ms (8.3×) | 33.9 ms |
| GPU + interop | CUDA writes OpenGL buffers directly | 0.66 ms (12.7×) | 2.30 ms (14.7×) |
| + fused keys | simulation kernel writes the depth keys | 0.68 ms (1.0×) | 2.25 ms (1.0×) |
| + 16-bit keys | half the radix passes, same image | 0.57 ms (1.2×) | 1.92 ms (1.2×) |

</details>

## Quick start

### Requirements

| | |
|---|---|
| OS | Windows 10 or 11 |
| GPU | NVIDIA, with a driver supporting your CUDA version |
| CUDA Toolkit | 12.8 or newer (tested with 13.3; required for RTX 50-series) |
| Compiler | Visual Studio 2022 or 2026, C++ workload + CUDA integration |
| CMake | 3.24 or newer |
| Plotting (optional) | [uv](https://docs.astral.sh/uv/), on any OS, no GPU needed |

GLFW, GLM and Dear ImGui are downloaded on the first configure. The glad OpenGL loader is included.

### Get the code

Clone onto a Windows drive. MSVC and nvcc don't work well from a WSL path (`\\wsl.localhost\...`).

```powershell
git clone git@github.com:Abdomash/cs380-particle-system-project.git
cd cs380-particle-system-project
```

### Build

```powershell
cmake -S . -B build
```

This generates the Visual Studio solution `build\CS380_ParticleSystem.slnx` (Visual Studio 2026). Open it, pick **Release**, and press <kbd>F5</kbd> to run the viewer. For a classic `.sln` for Visual Studio 2022, add `-G "Visual Studio 17 2022"`.

| Solution folder | Projects |
|---|---|
| **Apps** | `particles` (viewer, startup project), `particles_bench`, `particles_tests` |
| **Core** | `particles_core`, with filters `common`, `scan`, `sort`, `sim`, `render`, `app` |
| **UI** | `particles_ui`: the viewer's Dear ImGui panels (`src/ui`) |
| **Third Party** | `glad`, `glfw`, `glm`, `imgui` |

To run the tests or benchmarks, right-click `particles_tests` or `particles_bench` and choose **Set as Startup Project**. Programs start in the repository root. New files in the `src/` folders are picked up automatically on the next build.

Or build and run from the command line:

```powershell
cmake --build build --config Release
ctest --test-dir build -C Release      # unit tests + end-to-end test
.\build\Release\particles.exe          # open the viewer
```

The build targets the GPU in your machine. For another GPU, add `-DCMAKE_CUDA_ARCHITECTURES=<arch>` to the first command.

### Viewer

```powershell
.\build\Release\particles.exe --scene smoke --n 2000000       # 2M particles
.\build\Release\particles.exe --scene fountain --sort none    # see the artifacts without sorting
.\build\Release\particles.exe --scene galaxy --frames 300 --screenshot galaxy.png
```

| Control | Action |
|---|---|
| Left-drag | Orbit the camera |
| Scroll | Zoom |
| <kbd>Space</kbd> | Pause |
| <kbd>R</kbd> | Restart the scene |
| <kbd>H</kbd> | Hide the panels |
| <kbd>Ctrl</kbd> <kbd>+</kbd> / <kbd>-</kbd> | Make the UI larger or smaller (<kbd>Ctrl</kbd> <kbd>0</kbd> resets) |

The left panel changes the scene, particle count, pipeline mode, sort algorithm, digit width and key width. The right panel shows the frame rate and the time spent in each stage. Drag a panel's inner edge to resize it, or click the arrow in its title to collapse it. The UI scales with the monitor's DPI and resolution. All command-line options are listed at the top of [`src/app/main.cpp`](src/app/main.cpp).

## Testing

| Suite | Command | What it checks |
|---|---|---|
| Unit | `particles_tests.exe` | Every GPU version against a CPU reference. No window needed. |
| End to end | `particles.exe --selftest` | The full pipeline in a hidden OpenGL window. |

`ctest --test-dir build -C Release` runs both.

<details>
<summary><b>What the tests cover</b></summary>

**Unit tests**

- **Scan**: every version matches the CPU result on 22 sizes around block boundaries (1 to 3M), including in-place use.
- **Sort**: every version on 6 key patterns and 22 sizes. Keys must end up sorted, each particle index must appear exactly once, and radix sorts must match `std::stable_sort` exactly. Partial key widths and every digit width are covered.
- **Depth keys**: CPU and GPU keys are bit-identical and order particles back to front.
- **Simulation**: every GPU version matches the CPU after 8 steps, in every scene.

**End-to-end test**

- For every scene and sort algorithm, after 30 frames with a moving camera, the draw order contains each particle once and runs back to front.
- The image drawn in GPU-sorted order is pixel-identical to one drawn in CPU-sorted order, and the unsorted image differs.
- The CPU, round-trip and interop pipelines all sort correctly, and round trip and interop draw identical images.

</details>

## Benchmarks

```powershell
.\build\Release\particles_bench.exe                              # everything (~5 min)
.\build\Release\particles_bench.exe --quick                      # fewer sizes and runs (~30 s)
.\build\Release\particles_bench.exe --experiments sort,radix_bits # selected experiments
```

| Experiment | Measures |
|---|---|
| `scan` | every scan version, 16K–16M values |
| `sort` | every sort version on scene depth keys and random keys, 16K–16M |
| `sort_dist` | sorts on 5 key patterns (random, scene, nearly sorted, few unique, all equal) |
| `radix_bits` | radix sort with 1, 2, 4 and 8 bits per pass |
| `key_bits` | 32-bit vs 16-bit depth keys |
| `sim` | every simulation version, 16K–16M particles |
| `sim_attractors` | simulation with 0 to 1024 attractors |
| `pipeline` | full frames per pipeline mode, time per stage |
| `visual` | sorted, unsorted and 16-bit screenshots with image differences |

**How timing works.** GPU work is timed with CUDA events. Before measuring, the GPU runs 250 ms of steady work to reach full clock speed. The L2 cache is flushed before every run so small inputs aren't measured from cache. Each measurement is 3 warmup runs plus 20 timed runs; CPU baselines get 5 runs and stop at 4M elements.

<details>
<summary><b>Result format</b></summary>

Each run creates `results/<date>-<time>_<gpu>/`:

| File | Contents |
|---|---|
| `meta.json` | GPU, CPU, CUDA and driver versions, compiler, git commit, settings |
| `<experiment>.csv` | one row per timed run |
| `images/` | screenshots from the `visual` experiment |

All CSVs share the same columns:

```csv
experiment,variant,n,distribution,param,param_value,metric,rep,value
sort,radix_block_warp,4194304,scene,-,-,time_ms,0,1.155
radix_bits,radix_block_coarse,4194304,scene,radix_bits,8,time_ms,3,0.6671
pipeline,gpu_interop,1048576,galaxy,-,-,sort_ms,7,0.2190
```

| Column | Meaning |
|---|---|
| `variant` | implementation step |
| `n` | number of elements or particles |
| `distribution` | input data or scene |
| `param`, `param_value` | extra swept parameter, or `-` |
| `metric` | what `value` measures (`time_ms`, `sort_ms`, …) |
| `rep` | index of the timed run |

Each timed run is stored individually, so medians, percentiles or confidence intervals can be computed later. The format is defined in [`src/bench/results.h`](src/bench/results.h).

</details>

### Plots

```sh
uv run --project analysis analysis/plot.py results/<run>
uv run --project analysis analysis/plot.py results/<run> --format pdf png svg --output report/figures
```

This writes 18 PDF/PNG figures to `results/<run>/figures/` and a Markdown table summary to `results/<run>/summary.md`. The script runs on any OS and needs no GPU.

| Figure | Shows |
|---|---|
| `*_ladder` | each step's time at two sizes, with its speedup over the previous step |
| `*_runtime`, `pipeline_frame` | time vs size for every step, with spread |
| `*_step_speedup` | where each optimization helps, across sizes |
| `sort_throughput` | keys sorted per second |
| `sort_distribution`, `radix_bits`, `key_bits`, `sim_attractors` | parameter sweeps |
| `pipeline_breakdown` | where each frame's time goes |
| `visual_comparison` | sorted vs unsorted renders |

Step order and comparisons are defined in [`analysis/ladders.py`](analysis/ladders.py), and figure styling in [`analysis/publication.mplstyle`](analysis/publication.mplstyle).

## Project layout

```text
src/
├── common/   CUDA helpers, CPU/GPU shared math, PNG writer, system info
├── scan/     prefix-sum versions + block scans reused by the sort
├── sort/     depth keys, bitonic and radix sorts, CUB wrapper
├── sim/      particle model, scenes, simulation kernels
├── render/   OpenGL window, camera, particle renderer
├── app/      frame pipeline, viewer, end-to-end test
└── bench/    benchmark runner and result writer
tests/        unit tests
third_party/  glad OpenGL loader
analysis/     plotting and summary scripts (Python, uv)
results/      benchmark runs (CSV, figures, screenshots)
```
