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

Other programs (run them from a terminal)
  particles_tests.exe             unit tests of every GPU kernel
  particles.exe --selftest        end-to-end rendering tests
  particles_bench.exe             full benchmark; writes results\<time>_<gpu>\
  particles_bench.exe --quick     shorter benchmark run

Source, results and documentation:
  https://github.com/Abdomash/cs380-particle-system-project
