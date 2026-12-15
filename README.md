<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="">

# CUDA Particle System with Depth Sorting

**Millions of transparent particles, simulated, sorted and drawn on the GPU every frame.**

A CS380 GPGPU project that builds every component step by step, from a naive baseline to an optimized kernel, and measures each step against the one before it.

[![Release](https://img.shields.io/badge/release-v1.0.1-2a78d6)](https://github.com/Abdomash/cs380-particle-system-project/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-1baf7a)](LICENSE)
![CUDA 12.8+](https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white)
![OpenGL 4.6](https://img.shields.io/badge/OpenGL-4.6-5586A4?logo=opengl&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)

[Download](#download) · [Features](#features) · [How it works](#how-it-works) · [Results](#results) · [OIT](#order-independent-transparency) · [Build](#build-from-source) · [Benchmarks](#benchmarks)

<img src="assets/demo.webp" width="800" alt="One million particles in the galaxy scene, sorted back to front at about 1000 fps">

</div>

<table>
  <tr>
    <td><img src="results/20261214-195605_nvidia-geforce-rtx-5080/images/fountain_sorted.png" alt="Fountain scene"></td>
    <td><img src="results/20261214-195605_nvidia-geforce-rtx-5080/images/galaxy_sorted.png" alt="Galaxy scene"></td>
  </tr>
  <tr>
    <td align="center"><b>Fountain</b>: gravity, drag, floor bounce</td>
    <td align="center"><b>Galaxy</b>: orbiting disc around moving attractors</td>
  </tr>
  <tr>
    <td><img src="results/20261214-195605_nvidia-geforce-rtx-5080/images/smoke_sorted.png" alt="Smoke scene"></td>
    <td><img src="results/20261214-195605_nvidia-geforce-rtx-5080/images/swarm_sorted.png" alt="Swarm scene"></td>
  </tr>
  <tr>
    <td align="center"><b>Smoke</b>: buoyant plume with turbulence</td>
    <td align="center"><b>Swarm</b>: 16 attracting and repelling points</td>
  </tr>
</table>

## Download

Download [`particles.exe`](https://github.com/Abdomash/cs380-particle-system-project/releases/latest/download/particles.exe) and double-click it. The [latest release](https://github.com/Abdomash/cs380-particle-system-project/releases/latest) also has the benchmarks (`particles_bench.exe`) and the unit tests (`particles_tests.exe`). Each program is a single file.

You need Windows 10 or 11, an NVIDIA GeForce RTX 20 series GPU or newer, and an NVIDIA driver from version 580 on. Nothing else needs to be installed.

The program is not code-signed, so Windows SmartScreen may warn the first time. Click **More info**, then **Run anyway**.

On a laptop with two GPUs, the program asks Windows for the NVIDIA one. If OpenGL still runs on the integrated GPU, CUDA cannot share buffers with it, so the viewer says so and copies each frame through the CPU. It looks the same but runs slower. To fix it, choose the NVIDIA GPU for `particles.exe` in the NVIDIA Control Panel (Manage 3D settings → Program Settings).

## Features

- 🎆 **Real-time viewer.** Four scenes, up to 16M particles, every setting switchable while it runs.
- ⚡ **Simulation on the GPU.** One CUDA thread per particle, with forces from gravity, drag, turbulence and attractors.
- 🔀 **Depth sort every frame.** A custom GPU radix sort orders particles back to front for correct transparency.
- 🫧 **Order-independent transparency.** Weighted blended OIT as an alternative that skips the sort, measured against it.
- 🔗 **No CPU round trip.** CUDA writes straight into OpenGL buffers through CUDA-OpenGL interop.
- 🪜 **Optimization ladders.** Scan, sort, simulation and the frame pipeline each come in 5–9 versions you can compare.
- 📊 **Built-in benchmarks.** One command measures every version and saves raw timings in a single CSV format.
- 📈 **Report-ready plots.** A Python script turns any benchmark run into PDF/PNG figures and Markdown tables.
- ✅ **Tested end to end.** 4,357 unit checks against CPU references, plus rendering tests for sort order and OIT.

## How it works

### The problem: transparency needs order

Particles are drawn as soft, semi-transparent sprites using "over" blending, where each sprite is painted on top of what's already there. If a far particle is drawn after a near one, it wrongly shows in front. The fix is to draw from back to front, so every frame the particles are sorted by their distance from the camera.

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/visual_comparison.png" width="95%" alt="Sorted, unsorted and OIT rendering">
  <br><sub>Sorted back to front, unsorted, and order-independent transparency. Without sorting, far particles bleed through and 3–12% of the pixels change visibly.</sub>
</p>

### One frame

```mermaid
flowchart LR
    A["Simulate<br/><sub>CUDA: one thread per particle</sub>"] --> B["Depth keys<br/><sub>distance → sortable integer</sub>"]
    B --> C["Radix sort<br/><sub>(key, particle index) pairs</sub>"]
    C --> D["Draw<br/><sub>OpenGL: sorted index buffer</sub>"]
    D -.-> A
```

1. **Simulate.** Each particle moves one time step under gravity, drag, swirl, turbulence and point attractors. Expired particles respawn in place, so the count stays fixed. The viewer steps the simulation at most 60 times per second, so it plays in real time from 60 fps up.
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

Measured on an RTX 5080 with CUDA 13.3. Each time is the median of 20 runs. The full data and every figure are in [`results/`](results/20261214-195605_nvidia-geforce-rtx-5080).

| | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| Full frame, 1M particles | 68.4 ms (CPU) | **0.55 ms** | 125× |
| Sort, 4M keys | 224 ms (CPU `std::sort`) | **0.66 ms** | 338× |
| Sort, 16M keys | 82.3 ms (bitonic on the GPU) | **3.10 ms** | 27× |
| Simulation, 4M particles | 0.678 ms (array of structs) | **0.337 ms** | 2.0× |
| Frame transfer, 1M particles | 7.50 ms (host round trip) | **0.03 ms** (interop) | ~230× |

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/sort_ladder.png" width="90%" alt="Sort optimization steps">
</p>

### What the measurements show

- **Memory traffic decides most results.** The 1-bit radix sort has better complexity than bitonic sort but is no faster, because it makes 32 full passes through memory. Going to 4- and then 8-bit digits cuts the passes to 8 and 4.
- **Data layout beats memory tricks.** Switching to a struct of arrays halves simulation time. Constant and shared memory for the attractors change almost nothing, because the cache already serves them.
- **Math only matters when the kernel is compute bound.** `rsqrtf` makes no difference with 16 attractors, but halves the time with 1024.
- **Interop is the biggest single win.** Copying results through the CPU takes 91% of the round-trip frame.
- **Sorted drawing is faster in the galaxy scene.** Sorted sprites land near each other on screen, so the draw is 1.5× faster at 1M and 1.2× faster at 4M. In the fill-bound smoke scene at 4M the unsorted draw is 6% faster.
- **CUB is still 2.2–2.6× faster** than the best custom sort, thanks to its single-pass design. It is included as a reference.

<details>
<summary><b>Step-by-step numbers for every component</b></summary>

"×" is the speedup over the previous row.

**Scan, 16M values**

| Step | What changes | Time |
|---|---|---:|
| Hillis–Steele | one launch per doubling offset, global memory only | 4.40 ms |
| Blelloch | work-efficient tree on 1024-value tiles in shared memory | 0.381 ms (11.6×) |
| + padding | removes shared-memory bank conflicts | 0.345 ms (1.10×) |
| Warp shuffle | `__shfl_up_sync` instead of shared-memory trees | 0.338 ms (1.02×) |
| + coarsening | 8 values per thread, coalesced loads | 0.336 ms (1.01×) |
| CUB | library reference, one pass over memory | 0.171 ms |

**Sort, scene depth keys**

| Step | What changes | 4M | 16M |
|---|---|---:|---:|
| CPU `std::sort` | single-threaded baseline | 224 ms | – |
| Bitonic | sorting network, one launch per step | 4.29 ms | 82.3 ms |
| + shared memory | small steps in one launch per 2048-key tile | 3.08 ms (1.4×) | 31.0 ms (2.7×) |
| Radix, 1 bit | flag, scan, scatter, 32 passes | 4.22 ms (0.7×) | 31.2 ms (1.0×) |
| Radix, 4 bits, block-local | tiles sorted in shared memory, 8 passes | 1.85 ms (2.3×) | 8.22 ms (3.8×) |
| + warp-shuffle scans | faster scans inside each block | 1.16 ms (1.6×) | 5.79 ms (1.4×) |
| + 4 keys per thread | thread coarsening | 0.74 ms (1.6×) | 5.39 ms (1.1×) |
| + 8-bit digits | 4 passes instead of 8 | 0.66 ms (1.1×) | 3.10 ms (1.7×) |
| CUB | library reference | 0.26 ms | 1.44 ms |

**Simulation, 4M particles, 16 attractors**

| Step | What changes | Time |
|---|---|---:|
| CPU | single-threaded baseline | 137 ms |
| GPU, array of structs | 64-byte structs that also hold render data | 0.678 ms (202×) |
| Struct of arrays | two `float4` arrays with only the fields the update needs | 0.337 ms (2.0×) |
| + constant memory | attractors in `__constant__` | 0.336 ms (1.0×) |
| + shared memory | attractors staged per block | 0.336 ms (1.0×) |
| + fast `rsqrtf` | hardware reciprocal square root | 0.336 ms (1.0×) |

**Full frame, galaxy scene**

| Step | What changes | 1M | 4M |
|---|---|---:|---:|
| CPU | everything on the host | 68.4 ms | – |
| GPU + host round trip | results copied to the CPU and uploaded again | 8.22 ms (8.3×) | 33.0 ms |
| GPU + interop | CUDA writes OpenGL buffers directly | 0.65 ms (12.6×) | 2.21 ms (14.9×) |
| + fused keys | simulation kernel writes the depth keys | 0.65 ms (1.0×) | 2.15 ms (1.0×) |
| + 16-bit keys | half the radix passes, same image | 0.55 ms (1.2×) | 1.84 ms (1.2×) |

</details>

## Order-independent transparency

Order-independent transparency (OIT) tries to get the sorted look without sorting. We implemented weighted blended OIT (McGuire and Bavoil, 2013). Each sprite adds its weighted colour to one render target and multiplies its transparency into another, and a full-screen pass combines the two. The weight favours sprites near the camera, which stands in for the missing order. The sum is the same in any draw order, and the end-to-end test checks that reversed and shuffled orders give the same image.

**Verdict: sorting wins in this project.** OIT costs about the same as the custom sort in the sparse galaxy scene, is 1.6–1.8× slower in the dense smoke scene, and gets only 8–33% closer to the sorted image than not sorting at all.

| Scene, 4M particles | Sorted (custom) | Sorted (CUB) | Unsorted | OIT |
|---|---:|---:|---:|---:|
| Galaxy frame | 1.84 ms | 1.65 ms | 1.67 ms | 1.78 ms |
| Smoke frame | 3.82 ms | 3.62 ms | 3.27 ms | 6.95 ms |

| Error vs the sorted image (/255) | Fountain | Galaxy | Smoke | Swarm |
|---|---:|---:|---:|---:|
| Unsorted | 0.79 | 1.15 | 0.44 | 2.03 |
| OIT | 0.64 | 0.90 | 0.40 | 1.36 |
| Sorted, 16-bit keys | 0.002 | 0.003 | 0.001 | 0.001 |

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/oit_quality.png" width="90%" alt="OIT image error and weight sweep">
</p>

- **OIT pays per pixel, sorting pays per particle.** OIT draws into two 16-bit float targets and adds a full-screen pass. That is cheap when sprites are small and sparse, and expensive when large smoke sprites cover the screen many times over.
- **Higher precision does not help.** 32-bit float targets give the same image as 16-bit ones and make the smoke frame 4.3× slower.
- **A steeper weight helps a little.** Raising the near-to-far weight ratio from 1 to 1000 lowers the error steadily, from 1.73 to 1.21 in the swarm scene, but never reaches the sorted image.

Press <kbd>S</kbd> in the viewer to switch between sorted, unsorted and OIT, and compare them yourself.

## Using the viewer

| Control | Action |
|---|---|
| Left-drag / right-drag | Orbit / pan the camera |
| Scroll | Zoom |
| <kbd>1</kbd>–<kbd>4</kbd> | Fountain, galaxy, smoke, swarm |
| <kbd>S</kbd> | Blending: sorted, unsorted, OIT |
| <kbd>Space</kbd> | Pause (the sort still follows the camera) |
| <kbd>R</kbd> / <kbd>C</kbd> | Restart the scene / reset the camera |
| <kbd>H</kbd> | Hide the panels |
| <kbd>F11</kbd> / <kbd>F12</kbd> | Fullscreen / save a screenshot to `screenshots/` |
| <kbd>Ctrl</kbd> <kbd>+</kbd> / <kbd>-</kbd> / <kbd>0</kbd> | Larger, smaller or default UI size |
| <kbd>F1</kbd> | Show all shortcuts |

The left panel changes the scene, particle count, blending and pipeline mode. Its **Advanced** section holds the sort algorithm, digit width, key width and OIT settings. The right panel shows the frame rate and the time spent in each stage. The UI scales with the monitor's DPI.

The viewer also runs from a terminal. All options are listed at the top of [`src/app/main.cpp`](src/app/main.cpp).

```powershell
.\bin\Release\particles.exe --scene smoke --n 2000000       # 2M particles
.\bin\Release\particles.exe --scene fountain --sort none    # see the artifacts without sorting
.\bin\Release\particles.exe --scene galaxy --oit            # order-independent transparency
.\bin\Release\particles.exe --scene galaxy --frames 300 --screenshot galaxy.png
```

## Build from source

| | |
|---|---|
| OS | Windows 10 or 11 (from PowerShell, or from WSL through `cmake.exe`) |
| GPU | NVIDIA, compute capability 7.5 or newer (RTX 20 series on) |
| CUDA Toolkit | 12.8 or newer (tested with 13.3, required for RTX 50 series) |
| Compiler | Visual Studio 2022 or 2026, C++ workload + CUDA integration |
| CMake | 3.24 or newer |
| Plotting (optional) | [uv](https://docs.astral.sh/uv/), on any OS, no GPU needed |

GLFW, GLM and Dear ImGui are downloaded on the first configure. The glad OpenGL loader is included. Every program is built into `bin\Release\`, with the C++ runtime linked in.

### From Windows

```powershell
git clone https://github.com/Abdomash/cs380-particle-system-project.git
cd cs380-particle-system-project
cmake --preset windows
cmake --build --preset windows
.\bin\Release\particles.exe
```

Or open `build\CS380_ParticleSystem.slnx` (Visual Studio 2026) after the first command, pick **Release** and press <kbd>F5</kbd>. For Visual Studio 2022, add `-G "Visual Studio 17 2022"` to the first command.

### From WSL

The source can stay in WSL. The `wsl` preset puts the build directory on the Windows drive (`%LOCALAPPDATA%\cs380-particles\build`), because Visual Studio's CUDA rules fail on `\\wsl.localhost` paths. The programs still land in `bin/Release/` in the repository.

```sh
cmake.exe --preset wsl
cmake.exe --build --preset wsl
./bin/Release/particles.exe
```

Starting the program from Windows Explorer on a `\\wsl.localhost` path shows an "Open File – Security Warning", because Explorer treats WSL as a network location. Running it from the WSL shell does not.

### Release build

```powershell
cmake --preset release            # from WSL: cmake.exe --preset release-wsl
cmake --build --preset release    # from WSL: cmake.exe --build --preset release-wsl
```

The release preset compiles for every GPU generation the toolkit supports, and leaves out kernel line info. The three programs in `bin\Release\` are the files attached to each release.

## Testing

| Suite | Command | What it checks |
|---|---|---|
| Unit | `particles_tests.exe` | Every GPU version against a CPU reference. No window needed. |
| End to end | `particles.exe --selftest` | The full pipeline in a hidden OpenGL window. |

`ctest --test-dir build -C Release` runs both after the `windows` preset. From WSL, run `./bin/Release/particles_tests.exe` and `./bin/Release/particles.exe --selftest` directly.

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
- A single OIT sprite matches normal blending, and OIT images stay the same when the draw order is reversed or shuffled.

</details>

## Benchmarks

```powershell
.\bin\Release\particles_bench.exe                               # everything (~5 min)
.\bin\Release\particles_bench.exe --quick                       # fewer sizes and runs (~30 s)
.\bin\Release\particles_bench.exe --experiments sort,radix_bits # selected experiments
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
| `pipeline` | full frames per pipeline mode and blending, galaxy and smoke scenes, time per stage |
| `visual` | sorted, unsorted, 16-bit and OIT screenshots with image differences, plus an OIT weight sweep |

**How timing works.** GPU work is timed with CUDA events. Before measuring, the GPU runs 250 ms of steady work to reach full clock speed. The L2 cache is flushed before every run so small inputs aren't measured from cache. Kernel measurements are 3 warmup runs plus 20 timed runs. Pipeline measurements are 10 warmup frames plus 20 timed frames. CPU baselines get 5 runs and stop at 4M elements (1M for the CPU pipeline).

<details>
<summary><b>Result format</b></summary>

Each run creates `results/<date>-<time>_<gpu>/` in the current directory, or in `CS380-Particles` in the user folder if the current directory is read-only:

| File | Contents |
|---|---|
| `meta.json` | GPU, CPU, CUDA and driver versions, compiler, git commit (if git is on the PATH), settings |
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

This writes 20 PDF/PNG figures to `results/<run>/figures/` and a Markdown table summary to `results/<run>/summary.md`. The script runs on any OS and needs no GPU.

| Figure | Shows |
|---|---|
| `*_ladder` | each step's time at two sizes, with its speedup over the previous step |
| `*_runtime`, `pipeline_frame` | time vs size for every step, with spread |
| `*_step_speedup` | where each optimization helps, across sizes |
| `sort_throughput` | keys sorted per second |
| `sort_distribution`, `radix_bits`, `key_bits`, `sim_attractors` | parameter sweeps |
| `pipeline_breakdown` | where each frame's time goes |
| `oit_cost`, `oit_quality` | OIT frame time vs sorting, and its image error and weight sweep |
| `visual_comparison` | sorted, unsorted and OIT renders |

Step order and comparisons are defined in [`analysis/ladders.py`](analysis/ladders.py), and figure styling in [`analysis/publication.mplstyle`](analysis/publication.mplstyle).

## Project layout

```text
src/
├── common/   CUDA helpers, CPU/GPU shared math, PNG writer, GPU selection, system info
├── scan/     prefix-sum versions + block scans reused by the sort
├── sort/     depth keys, bitonic and radix sorts, CUB wrapper
├── sim/      particle model, scenes, simulation kernels
├── render/   OpenGL window, camera, particle renderer and OIT
├── app/      frame pipeline, viewer, end-to-end test
├── ui/       Dear ImGui panels, theme and widgets
└── bench/    benchmark runner and result writer
tests/        unit tests
third_party/  glad OpenGL loader
analysis/     plotting and summary scripts (Python, uv)
packaging/    Windows manifest compiled into the programs
results/      benchmark runs (CSV, figures, screenshots)
```

## License

MIT, see [`LICENSE`](LICENSE). Third-party components and their licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
