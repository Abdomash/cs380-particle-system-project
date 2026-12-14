"""The optimization ladders: which variant is the "before" of which.

Each step names the variant it improves on, so every figure and table can show
a before/after pair. Steps marked as references (library code, lower bounds)
are compared against the best custom step instead.

Colors: the steps of a ladder are ordered, so they take evenly spaced colors
from one ordered colormap (dark = early, bright = late). The CPU baseline is
near-black and references are gray and dashed, so they never compete with the
custom steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl

CPU_COLOR = "#2b2b2b"
REFERENCE_COLOR = "#8a8a8a"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h", "<", ">"]


@dataclass(frozen=True)
class Step:
    key: str            # variant name in the CSV
    label: str          # legend label
    before: str | None  # variant this step improves on
    note: str           # one line: what changed
    reference: bool = False


LADDERS: dict[str, list[Step]] = {
    "scan": [
        Step("cpu", "CPU (sequential)", None, "single-threaded loop"),
        Step("hillis_steele", "Hillis-Steele (global)", "cpu", "log2(n) launches over global memory"),
        Step("blelloch", "Blelloch (shared mem.)", "hillis_steele", "work-efficient tree per tile in shared memory"),
        Step("blelloch_padded", "+ conflict-free padding", "blelloch", "padding removes shared-memory bank conflicts"),
        Step("warp_shuffle", "Warp shuffle", "blelloch_padded", "__shfl_up_sync instead of shared-memory trees"),
        Step("warp_coarsened", "+ thread coarsening", "warp_shuffle", "8 elements per thread, staged loads"),
        Step("cub", "CUB (reference)", "warp_coarsened", "single-pass decoupled look-back", reference=True),
    ],
    "sort": [
        Step("cpu_std_sort", "CPU std::sort", None, "single-threaded comparison sort"),
        Step("bitonic_global", "Bitonic (global)", "cpu_std_sort", "sorting network, one launch per step"),
        Step("bitonic_shared", "Bitonic + shared mem.", "bitonic_global", "small steps fused into shared-memory tiles"),
        Step("radix_split", "Radix, 1-bit split", "bitonic_shared", "O(n) per pass: flag, scan, scatter; 32 passes"),
        Step("radix_block_smem", "Radix, 4-bit block-local", "radix_split", "local sort in shared memory; 8 passes"),
        Step("radix_block_warp", "+ warp-shuffle scans", "radix_block_smem", "block scans via __shfl_up_sync"),
        Step("radix_block_coarse", "+ 4 keys / thread", "radix_block_warp", "thread coarsening"),
        Step("radix_block_coarse_8bit", "+ 8-bit digits", "radix_block_coarse", "4 passes instead of 8"),
        Step("cub", "CUB (reference)", "radix_block_coarse_8bit", "onesweep radix sort", reference=True),
    ],
    "sim": [
        Step("cpu", "CPU", None, "single-threaded loop"),
        Step("aos", "GPU, array of structs", "cpu", "one thread per particle, 64-byte structs"),
        Step("soa", "Struct of arrays (float4)", "aos", "only the needed fields, 16-byte loads"),
        Step("soa_const", "+ constant memory", "soa", "attractors in __constant__"),
        Step("soa_shared", "+ shared memory", "soa", "attractors staged per block (alternative to constant)"),
        Step("soa_shared_fast", "+ fast rsqrt", "soa_shared", "hardware rsqrtf instead of 1/sqrtf"),
    ],
    "pipeline": [
        Step("cpu", "CPU sim + sort + upload", None, "everything on the host"),
        Step("gpu_roundtrip", "GPU + host round trip", "cpu", "CUDA work, copy to host, upload to OpenGL"),
        Step("gpu_interop", "GPU + CUDA-GL interop", "gpu_roundtrip", "CUDA writes the OpenGL buffers directly"),
        Step("gpu_interop_fused", "+ fused key kernel", "gpu_interop", "keys written by the simulation kernel"),
        Step("gpu_interop_fused_16bit", "+ 16-bit depth keys", "gpu_interop_fused", "half the radix passes"),
        Step("gpu_interop_cub_16bit", "CUB sort (reference)", "gpu_interop_fused_16bit", "library sort", reference=True),
        Step("gpu_interop_nosort", "No sort (wrong blending)", "gpu_interop_fused_16bit",
             "skips the sort, but the unsorted draw is slower", reference=True),
    ],
}

# Sorting vs not sorting vs weighted blended OIT, all on the interop pipeline
# ("pipeline" experiment, galaxy and smoke scenes). Not a ladder: these are
# alternatives, so each gets a fixed categorical color; shuffled draw orders
# reuse their mode's color, dashed.
TRANSPARENCY = [
    # key, label, color, linestyle
    ("gpu_interop_fused_16bit", "Sorted (custom radix, 16-bit keys)", "#2a78d6", "-"),
    ("gpu_interop_cub_16bit", "Sorted (CUB, 16-bit keys)", "#2a78d6", ":"),
    ("gpu_interop_nosort", "Unsorted", "#eb6834", "-"),
    ("gpu_interop_nosort_shuffled", "Unsorted, shuffled order", "#eb6834", "--"),
    ("gpu_interop_oit", "OIT (fp16)", "#1baf7a", "-"),
    ("gpu_interop_oit_shuffled", "OIT, shuffled order", "#1baf7a", "--"),
    ("gpu_interop_oit_fp32", "OIT (fp32)", "#8a63d2", "-"),
]


def step(ladder: str, key: str) -> Step:
    for s in LADDERS[ladder]:
        if s.key == key:
            return s
    return Step(key, key, None, "")


def label(ladder: str, key: str) -> str:
    return step(ladder, key).label


def style(ladder: str, key: str) -> dict:
    """Line/marker style for one variant, fixed per ladder position."""
    steps = LADDERS[ladder]
    keys = [s.key for s in steps]
    i = keys.index(key) if key in keys else len(keys)
    s = step(ladder, key)
    marker = MARKERS[i % len(MARKERS)]
    if s.reference:
        return dict(color=REFERENCE_COLOR, linestyle="--", marker=marker)
    if s.before is None:
        return dict(color=CPU_COLOR, linestyle="-", marker=marker)
    custom = [x.key for x in steps if not x.reference and x.before is not None]
    j = custom.index(key) if key in custom else 0
    # viridis without its brightest end (too light on white).
    t = 0.05 + 0.78 * (j / max(1, len(custom) - 1))
    return dict(color=mpl.colormaps["viridis"](t), linestyle="-", marker=marker)


# Pipeline stages, in drawing order (validated categorical palette, fixed order).
STAGES = [
    ("sim_ms", "Simulate", "#2a78d6"),
    ("keys_ms", "Depth keys", "#eb6834"),
    ("sort_ms", "Sort", "#1baf7a"),
    ("transfer_ms", "Transfer / map", "#eda100"),
    ("draw_ms", "Draw", "#e87ba4"),
]
