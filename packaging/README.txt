CS380 Particle System with Depth Sorting
========================================

Millions of transparent particles, simulated, depth-sorted and drawn on the
GPU every frame.

Requirements
  - Windows 10 or 11, 64-bit
  - An NVIDIA GPU, GeForce RTX 20 series or newer
  - A recent NVIDIA driver (580 or newer)

Run
  Double-click particles.exe. Press F1 in the viewer for the shortcuts.

  Mouse     left-drag orbits, right-drag pans, wheel zooms
  1 - 4     switch scene
  S         blending: sorted, unsorted, order-independent (OIT)
  Space     pause      R  restart      C  reset camera
  H         hide panels      F11  fullscreen      F12  screenshot

Screenshots go to screenshots\ and benchmark results to results\, next to the
program. If that folder is read-only, they go to CS380-Particles\ in your user
folder instead.

If it does not start
  - "driver is missing or too old": install the latest driver from
    nvidia.com/drivers.
  - Laptop with two GPUs and a note about copying through the CPU: choose the
    NVIDIA GPU for particles.exe in the NVIDIA Control Panel, under Manage 3D
    settings, Program Settings.

Other programs (run them from a terminal)
  particles_tests.exe             unit tests of every GPU kernel
  particles.exe --selftest        end-to-end rendering tests
  particles_bench.exe             full benchmark; writes results\<time>_<gpu>\
  particles_bench.exe --quick     shorter benchmark run

Source, results and documentation:
  https://github.com/Abdomash/cs380-particle-system-project
