<div align="center">

<img src="assets/icon.svg" width="72" height="72" alt="">

# CUDA Particle System with Depth Sorting

**Millions of transparent particles, simulated, sorted and drawn on the GPU every frame.**

A CS380 GPGPU project. Every part is built step by step, from a simple version to a fast one, and each step is measured.

[![Release](https://img.shields.io/badge/release-v1.0.1-2a78d6)](https://github.com/Abdomash/cs380-particle-system-project/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-1baf7a)](LICENSE)
![CUDA 12.8+](https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white)
![OpenGL 4.6](https://img.shields.io/badge/OpenGL-4.6-5586A4?logo=opengl&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)

[Getting started](#getting-started) · [Features](#features) · [How it works](#how-it-works) · [Results](#results) · [Development](#development)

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

## Getting started

### Requirements

- Windows 10 or 11
- NVIDIA GeForce RTX 20 series or newer
- NVIDIA driver 580 or newer

### Run it

1. Download [`particles.exe`](https://github.com/Abdomash/cs380-particle-system-project/releases/latest/download/particles.exe).
2. Double-click it. Nothing to install.
3. If Windows warns you, click **More info**, then **Run anyway**.

The [release](https://github.com/Abdomash/cs380-particle-system-project/releases/latest) also has the [benchmarks](#benchmarks) and [tests](#testing).

### Controls

| Control | Action |
|---|---|
| Left-drag / right-drag | Orbit / pan |
| Scroll | Zoom |
| <kbd>1</kbd>–<kbd>4</kbd> | Switch scene |
| <kbd>S</kbd> | Blending: sorted, unsorted, OIT |
| <kbd>Space</kbd> | Pause |
| <kbd>R</kbd> / <kbd>C</kbd> | Restart / reset the camera |
| <kbd>H</kbd> | Hide the panels |
| <kbd>F11</kbd> / <kbd>F12</kbd> | Fullscreen / screenshot |
| <kbd>Ctrl</kbd> <kbd>+</kbd> / <kbd>-</kbd> / <kbd>0</kbd> | UI size |
| <kbd>F1</kbd> | All shortcuts |

The left panel holds the settings. The right panel shows the frame rate and the time of each stage.

<details>
<summary><b>Command-line options</b></summary>

All options are listed at the top of [`src/app/main.cpp`](src/app/main.cpp).

```powershell
particles.exe --scene smoke --n 2000000       # 2M particles
particles.exe --scene fountain --sort none    # no sorting
particles.exe --scene galaxy --oit            # order-independent transparency
particles.exe --scene galaxy --frames 300 --screenshot galaxy.png
```

</details>

<details>
<summary><b>Laptop with two GPUs</b></summary>

If the app runs on the integrated GPU, it still works but copies each frame through the CPU, so it is slower. To fix it, pick the NVIDIA GPU for `particles.exe` in the NVIDIA Control Panel, under **Manage 3D settings → Program Settings**.

</details>

## Features

- 🎆 **Real-time viewer:** four scenes and up to 16M particles.
- ⚡ **GPU simulation:** one CUDA thread per particle.
- 🔀 **Depth sorting:** a custom GPU radix sort every frame.
- 🫧 **OIT:** an alternative that skips the sort, measured against it.
- 🔗 **No CPU copies:** CUDA writes straight into OpenGL buffers.
- 🪜 **Step-by-step versions:** 5 to 9 versions of each part to compare.
- 📊 **Benchmarks and plots:** one command measures everything, one script plots it.
- ✅ **Tests:** 4,357 checks against CPU versions, plus rendering tests.

## How it works

### Why sort

Each particle is partly see-through. Whatever is drawn last ends up on top, so particles must be drawn from far to near. The camera moves, so we sort them again every frame.

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/visual_comparison.png" width="95%" alt="Sorted, unsorted and OIT rendering">
  <br><sub>Sorted, unsorted and OIT. Without sorting, 3–12% of the pixels change.</sub>
</p>

### One frame

```mermaid
flowchart LR
    A["Simulate"] --> B["Depth keys"]
    B --> C["Radix sort"]
    C --> D["Draw"]
    D -.-> A
```

1. **Simulate:** move each particle one time step.
2. **Depth keys:** turn each particle's distance to the camera into a number.
3. **Sort:** order the particles from far to near.
4. **Draw:** OpenGL draws them in that order.

All four steps use the same GPU buffers. No data goes to the CPU.

### Built step by step

Each part starts simple. Every step changes one thing and stays in the code, so any two steps can be compared.

| Part | Steps |
|---|---|
| **Scan** | CPU → Hillis–Steele → Blelloch → padding → warp shuffle → coarsening |
| **Sort** | CPU → bitonic → bitonic shared → 1-bit radix → 4-bit radix → warp scans → coarsening → 8-bit digits |
| **Simulation** | CPU → GPU structs → struct of arrays → constant / shared memory → fast `rsqrtf` |
| **Frame** | CPU → GPU with CPU copy → CUDA-OpenGL interop → fused keys → 16-bit keys |

NVIDIA's CUB library is included as a reference for the scan and sort.

## Results

Measured on an RTX 5080, median of 20 runs. All data is in [`results/`](results/20261214-195605_nvidia-geforce-rtx-5080).

| | Before | After | Faster |
|---|---:|---:|---:|
| Full frame, 1M particles | 68.4 ms (CPU) | **0.55 ms** | 125× |
| Sort, 4M keys | 224 ms (CPU) | **0.66 ms** | 338× |
| Sort, 16M keys | 82.3 ms (bitonic) | **3.10 ms** | 27× |
| Simulation, 4M particles | 0.678 ms (structs) | **0.337 ms** | 2× |
| Frame copy, 1M particles | 7.50 ms (via CPU) | **0.03 ms** | ~230× |

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/sort_ladder.png" width="90%" alt="Sort optimization steps">
</p>

### What we learned

- **Fewer memory passes win.** 8-bit radix digits need 4 passes instead of 32.
- **Data layout matters most.** A struct of arrays halved the simulation time.
- **Skip the CPU.** Copying through the CPU took 91% of the frame.
- **CUB is still 2.2–2.6× faster** than our best sort.

<details>
<summary><b>Numbers for every step</b></summary>

"×" is the speedup over the previous row.

**Scan, 16M values**

| Step | Change | Time |
|---|---|---:|
| Hillis–Steele | one launch per step, global memory | 4.40 ms |
| Blelloch | tree in shared memory | 0.381 ms (11.6×) |
| + padding | no bank conflicts | 0.345 ms (1.10×) |
| Warp shuffle | `__shfl_up_sync` | 0.338 ms (1.02×) |
| + coarsening | 8 values per thread | 0.336 ms (1.01×) |
| CUB | reference | 0.171 ms |

**Sort, depth keys**

| Step | Change | 4M | 16M |
|---|---|---:|---:|
| CPU `std::sort` | baseline | 224 ms | – |
| Bitonic | one launch per step | 4.29 ms | 82.3 ms |
| + shared memory | small steps in one launch | 3.08 ms (1.4×) | 31.0 ms (2.7×) |
| Radix, 1 bit | 32 passes | 4.22 ms (0.7×) | 31.2 ms (1.0×) |
| Radix, 4 bits | sorted in shared memory, 8 passes | 1.85 ms (2.3×) | 8.22 ms (3.8×) |
| + warp scans | faster scans per block | 1.16 ms (1.6×) | 5.79 ms (1.4×) |
| + 4 keys per thread | coarsening | 0.74 ms (1.6×) | 5.39 ms (1.1×) |
| + 8-bit digits | 4 passes | 0.66 ms (1.1×) | 3.10 ms (1.7×) |
| CUB | reference | 0.26 ms | 1.44 ms |

**Simulation, 4M particles**

| Step | Change | Time |
|---|---|---:|
| CPU | baseline | 137 ms |
| GPU, structs | one 64-byte struct per particle | 0.678 ms (202×) |
| Struct of arrays | only the fields the update needs | 0.337 ms (2.0×) |
| + constant memory | attractors in `__constant__` | 0.336 ms (1.0×) |
| + shared memory | attractors per block | 0.336 ms (1.0×) |
| + fast `rsqrtf` | hardware square root | 0.336 ms (1.0×) |

**Full frame, galaxy scene**

| Step | Change | 1M | 4M |
|---|---|---:|---:|
| CPU | everything on the CPU | 68.4 ms | – |
| GPU + CPU copy | results go through the CPU | 8.22 ms (8.3×) | 33.0 ms |
| GPU + interop | CUDA writes OpenGL buffers | 0.65 ms (12.6×) | 2.21 ms (14.9×) |
| + fused keys | keys computed in the simulation | 0.65 ms (1.0×) | 2.15 ms (1.0×) |
| + 16-bit keys | half the sort passes | 0.55 ms (1.2×) | 1.84 ms (1.2×) |

</details>

### Order-independent transparency

OIT blends particles in any order with a weighted average, so it needs no sort. It is only an approximation.

**Sorting wins.** OIT was 1.6–1.8× slower in the dense smoke scene and removed only 8–33% of the error. Press <kbd>S</kbd> in the viewer to compare.

<details>
<summary><b>OIT numbers</b></summary>

We used weighted blended OIT (McGuire and Bavoil, 2013).

| Frame, 4M particles | Sorted | Sorted (CUB) | Unsorted | OIT |
|---|---:|---:|---:|---:|
| Galaxy | 1.84 ms | 1.65 ms | 1.67 ms | 1.78 ms |
| Smoke | 3.82 ms | 3.62 ms | 3.27 ms | 6.95 ms |

| Error vs sorted (/255) | Fountain | Galaxy | Smoke | Swarm |
|---|---:|---:|---:|---:|
| Unsorted | 0.79 | 1.15 | 0.44 | 2.03 |
| OIT | 0.64 | 0.90 | 0.40 | 1.36 |
| Sorted, 16-bit keys | 0.002 | 0.003 | 0.001 | 0.001 |

<p align="center">
  <img src="results/20261214-195605_nvidia-geforce-rtx-5080/figures/oit_quality.png" width="90%" alt="OIT image error and weight sweep">
</p>

- 32-bit targets look the same as 16-bit ones and are 4.3× slower in smoke.
- A steeper weight lowers the error a little, but never reaches the sorted image.

</details>

## Development

### Build from source

You need Visual Studio 2022 or 2026 with C++, the CUDA Toolkit 12.8 or newer, and CMake 3.24 or newer.

```powershell
git clone https://github.com/Abdomash/cs380-particle-system-project.git
cd cs380-particle-system-project
cmake --preset windows
cmake --build --preset windows
.\bin\Release\particles.exe
```

The programs are built into `bin\Release\`. Other libraries are downloaded on the first build.

<details>
<summary><b>Visual Studio</b></summary>

After `cmake --preset windows`, open `build\CS380_ParticleSystem.slnx`, pick **Release** and press <kbd>F5</kbd>. For Visual Studio 2022, add `-G "Visual Studio 17 2022"` to the first command.

</details>

<details>
<summary><b>From WSL</b></summary>

The source can stay in WSL. The `wsl` preset builds on the Windows drive, because Visual Studio's CUDA tools fail on WSL paths.

```sh
cmake.exe --preset wsl
cmake.exe --build --preset wsl
./bin/Release/particles.exe
```

Run the programs from the WSL shell. Opening them from Explorer on a `\\wsl.localhost` path shows a security warning.

</details>

<details>
<summary><b>Release build</b></summary>

```powershell
cmake --preset release            # from WSL: cmake.exe --preset release-wsl
cmake --build --preset release    # from WSL: cmake.exe --build --preset release-wsl
```

This builds for every GPU from the RTX 20 series on. These are the files attached to each release.

</details>

### Testing

| Command | Checks |
|---|---|
| `particles_tests.exe` | every GPU version against a CPU version |
| `particles.exe --selftest` | the full pipeline in a hidden window |

<details>
<summary><b>What the tests cover</b></summary>

- **Scan:** every version, 22 sizes from 1 to 3M.
- **Sort:** every version, 6 key patterns and 22 sizes. Radix sorts must match `std::stable_sort` exactly.
- **Depth keys:** CPU and GPU keys are identical.
- **Simulation:** every GPU version matches the CPU, in every scene.
- **End to end:** the draw order is far to near, GPU and CPU orders draw the same image, and OIT does not depend on draw order.

`ctest --test-dir build -C Release` runs both suites.

</details>

### Benchmarks

```powershell
particles_bench.exe                               # everything, about 5 min
particles_bench.exe --quick                       # about 30 s
particles_bench.exe --experiments sort,radix_bits # only some experiments
```

Results go to `results/<date>_<gpu>/` as CSV files.

<details>
<summary><b>Experiments</b></summary>

| Experiment | Measures |
|---|---|
| `scan` | every scan version, 16K–16M values |
| `sort` | every sort version, 16K–16M keys |
| `sort_dist` | sorts on 5 key patterns |
| `radix_bits` | 1, 2, 4 and 8 bits per radix pass |
| `key_bits` | 32-bit vs 16-bit keys |
| `sim` | every simulation version, 16K–16M particles |
| `sim_attractors` | 0 to 1024 attractors |
| `pipeline` | full frames per mode, time per stage |
| `visual` | sorted, unsorted and OIT screenshots and their differences |

</details>

<details>
<summary><b>How timing works</b></summary>

- GPU work is timed with CUDA events.
- The GPU runs for 250 ms first, so it reaches full speed.
- The cache is cleared before every run.
- Kernels get 3 warm-up runs and 20 timed runs. Full frames get 10 warm-up frames. CPU versions get 5 runs.

</details>

<details>
<summary><b>Result format</b></summary>

Each run has a `meta.json` with the hardware and settings, one CSV per experiment, and an `images/` folder. Every CSV has the same columns, with one row per timed run:

```csv
experiment,variant,n,distribution,param,param_value,metric,rep,value
sort,radix_block_warp,4194304,scene,-,-,time_ms,0,1.155
```

The format is described in [`src/bench/results.h`](src/bench/results.h). If the current folder is read-only, results go to `CS380-Particles` in your user folder.

</details>

<details>
<summary><b>Plots</b></summary>

Needs [uv](https://docs.astral.sh/uv/). Works on any OS, no GPU needed.

```sh
uv run --project analysis analysis/plot.py results/<run>
```

This writes 20 figures to `results/<run>/figures/` and a table summary to `results/<run>/summary.md`.

</details>

<details>
<summary><b>Project layout</b></summary>

```text
src/
├── common/   CUDA helpers, shared math, PNG writer, GPU selection
├── scan/     prefix-sum versions
├── sort/     depth keys, bitonic and radix sorts, CUB
├── sim/      particles, scenes, simulation kernels
├── render/   OpenGL window, camera, renderer, OIT
├── app/      frame pipeline, viewer, end-to-end test
├── ui/       Dear ImGui panels
└── bench/    benchmark runner
tests/        unit tests
third_party/  glad OpenGL loader
analysis/     plotting scripts (Python)
packaging/    Windows manifest
results/      benchmark runs
```

</details>

## License

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
