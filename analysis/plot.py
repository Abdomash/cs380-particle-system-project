"""Figures and a Markdown summary for one benchmark run.

    uv run --project analysis analysis/plot.py results/<run>
    uv run --project analysis analysis/plot.py results/<run> --format pdf png --output figs/

Reads the canonical CSVs written by particles_bench (see src/bench/results.h)
and writes, into <run>/figures/ unless --output is given:

    <ladder>_runtime        runtime vs n for every step (log-log, median + IQR band)
    <ladder>_ladder         before/after bars at two representative sizes
    <ladder>_step_speedup   speedup of each step over its "before", vs n
    sort_throughput         sorted keys per second vs n
    sort_distribution       sort time per input distribution
    radix_bits              radix digit width sweep
    key_bits                32-bit vs 16-bit depth keys
    sim_attractors          simulation cost vs attractor count
    pipeline_frame          full frame time vs particle count, per pipeline mode
    pipeline_breakdown      where a frame's time goes, per mode
    oit_cost                frame and draw time: sorted vs unsorted vs OIT, galaxy and smoke
    oit_quality             image error against the sorted render, and the OIT weight sweep
    visual_comparison       sorted, unsorted and OIT renders of every scene
    summary.md              the same numbers as tables (written next to the CSVs)

Statistics: every point is the median of the raw repetitions; bands and
whiskers span the 25th-75th percentiles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from ladders import LADDERS, STAGES, TRANSPARENCY, label, step, style

STYLE = Path(__file__).with_name("publication.mplstyle")
WIDE = (7.0, 3.0)
NARROW = (3.4, 2.9)

# Representative sizes for the before/after bars (closest measured size is used).
LADDER_SIZES = {"scan": [2**20, 2**24], "sort": [2**22, 2**24], "sim": [2**20, 2**22], "pipeline": [2**20, 2**22]}


# ---------------------------------------------------------------- data

def load(run: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    data = {p.stem: pd.read_csv(p, dtype={"param": str, "param_value": str, "distribution": str})
            for p in sorted(run.glob("*.csv"))}
    meta_path = run / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
    return data, meta


def stats(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)["value"]
    out = g.agg(median="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75), reps="size")
    return out.reset_index()


def ordered(ladder: str, variants) -> list[str]:
    keys = [s.key for s in LADDERS.get(ladder, [])]
    present = list(dict.fromkeys(variants))
    return [k for k in keys if k in present] + [v for v in present if v not in keys]


def pipeline_ladder_data(df: pd.DataFrame) -> pd.DataFrame:
    """The pipeline ladder's steps on the galaxy scene (the OIT variants and smoke runs have own figures)."""
    keys = [s.key for s in LADDERS["pipeline"]]
    if "distribution" in df and "galaxy" in set(df.distribution):
        df = df[df.distribution == "galaxy"]
    return df[df.variant.isin(keys)]


def nearest(values, target):
    values = sorted(set(values))
    return min(values, key=lambda v: abs(np.log2(v) - np.log2(target)))


# ---------------------------------------------------------------- axes helpers

def pow2_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ticks = sorted(set(ns))
    if len(ticks) > 7:
        ticks = ticks[::2]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: size_label(x)))
    ax.xaxis.set_minor_formatter(NullFormatter())


def size_label(n: float) -> str:
    n = int(round(n))
    if n >= 2**20 and n % 2**20 == 0:
        return f"{n // 2**20}M"
    if n >= 2**10 and n % 2**10 == 0:
        return f"{n // 2**10}K"
    return str(n)


def log_time_axis(ax, label_text="Time (ms, log scale)"):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(label_text)
    ax.grid(axis="y", which="major")


def end_labels(ax, series: list[tuple[str, float, float, str]]):
    """Direct labels at the right end of lines, nudged apart in log space."""
    if not series:
        return
    series = sorted(series, key=lambda s: s[2])
    ys = [np.log10(s[2]) for s in series]
    lo, hi = ax.get_ylim()
    min_gap = (np.log10(hi) - np.log10(lo)) * 0.045
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (text, x, _, color), y in zip(series, ys):
        ax.annotate(text, xy=(x, 10**y), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=6.3, color="0.2", annotation_clip=False)


def legend_above(fig, ax, ncol=3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
               bbox_transform=fig.transFigure)


def save(fig, out: Path, name: str, formats: list[str]):
    for fmt in formats:
        kwargs = {"dpi": 220} if fmt == "png" else {"metadata": {"Creator": "particle-benchmark-plots",
                                                                 "CreationDate": None} if fmt == "pdf" else {}}
        fig.savefig(out / f"{name}.{fmt}", **kwargs)
    plt.close(fig)


def note(fig, text):
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=6.3, color="0.4", transform=fig.transFigure)


# ---------------------------------------------------------------- generic ladder figures

def runtime_figure(df, ladder, out, formats, title, metric="time_ms", dist=None, footnote="", name=None):
    d = df[df.metric == metric]
    if dist is not None:
        d = d[d.distribution == dist]
    s = stats(d, ["variant", "n"])
    fig, ax = plt.subplots(figsize=WIDE)
    ends = []
    for v in ordered(ladder, s.variant):
        r = s[s.variant == v].sort_values("n")
        st = style(ladder, v)
        ax.plot(r.n, r["median"], label=label(ladder, v), markerfacecolor="white", markeredgecolor=st["color"],
                **st)
        ax.fill_between(r.n, r.q1, r.q3, color=st["color"], alpha=0.15, linewidth=0)
        ends.append((label(ladder, v), r.n.iloc[-1], r["median"].iloc[-1], st["color"]))
    pow2_axis(ax, s.n)
    log_time_axis(ax)
    ax.set_xlabel("Problem size n")
    ax.set_title(title, loc="left")
    end_labels(ax, ends)
    legend_above(fig, ax, ncol=4)
    if footnote:
        note(fig, footnote)
    save(fig, out, name or f"{ladder}_runtime", formats)


def ladder_figure(df, ladder, out, formats, title, metric="time_ms", dist=None, name=None, unit="ms"):
    """Horizontal before/after bars: each step's median, annotated with its
    speedup over the step it improves on."""
    d = df[df.metric == metric]
    if dist is not None:
        d = d[d.distribution == dist]
    s = stats(d, ["variant", "n"])
    sizes = [nearest(s.n, t) for t in LADDER_SIZES[ladder]]
    sizes = list(dict.fromkeys(sizes))
    fig, axes = plt.subplots(1, len(sizes), figsize=(7.0, 0.42 * len(LADDERS[ladder]) + 0.9), sharey=True)
    axes = np.atleast_1d(axes)
    variants = ordered(ladder, s.variant)
    for ax, n in zip(axes, sizes):
        at = s[s.n == n].set_index("variant")
        y = np.arange(len(variants))[::-1]
        for yi, v in zip(y, variants):
            st = style(ladder, v)
            if v not in at.index:
                ax.text(0.02, yi, "not measured", transform=ax.get_yaxis_transform(), va="center",
                        fontsize=6.3, color="0.5")
                continue
            m, q1, q3 = at.loc[v, ["median", "q1", "q3"]]
            ax.barh(yi, m, height=0.62, color=st["color"], alpha=0.9 if not step(ladder, v).reference else 0.55,
                    edgecolor="white", linewidth=1.0, hatch="////" if step(ladder, v).reference else None)
            ax.errorbar(m, yi, xerr=[[m - q1], [q3 - m]], fmt="none", ecolor="0.25", elinewidth=0.7, capsize=1.5)
            before = step(ladder, v).before
            text = f"{m:.3g} {unit}"
            if before and before in at.index:
                sp = at.loc[before, "median"] / m
                text += f"   {sp:.2f}× vs {short(ladder, before)}"
            ax.annotate(text, xy=(m, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.3,
                        color="0.2")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"Median time ({unit}, log scale)")
        ax.set_title(f"n = {size_label(n)}", loc="left")
        ax.grid(axis="x", which="major")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi * 30)  # room for the annotations
        ax.set_yticks(y)
        ax.set_yticklabels([label(ladder, v) for v in variants])
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title, x=0.0, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, out, name or f"{ladder}_ladder", formats)


def short(ladder, key):
    lab = label(ladder, key)
    return lab.replace("+ ", "").split(" (")[0]


def step_speedup_figure(df, ladder, out, formats, title, metric="time_ms", dist=None):
    d = df[df.metric == metric]
    if dist is not None:
        d = d[d.distribution == dist]
    med = stats(d, ["variant", "n"]).pivot(index="n", columns="variant", values="median")
    fig, ax = plt.subplots(figsize=WIDE)
    ends = []
    for v in ordered(ladder, med.columns):
        st = step(ladder, v)
        if st.before is None or st.before not in med.columns or st.reference:
            continue
        if step(ladder, st.before).before is None:
            continue  # GPU vs CPU speedups are orders larger; they get their own table row
        sp = (med[st.before] / med[v]).dropna()
        if sp.empty:
            continue
        sty = style(ladder, v)
        ax.plot(sp.index, sp.values, label=f"{st.label}  (vs {short(ladder, st.before)})",
                markerfacecolor="white", markeredgecolor=sty["color"], **sty)
        ends.append((st.label, sp.index[-1], sp.values[-1], sty["color"]))
    ax.axhline(1, color="0.35", linewidth=0.8, linestyle="--", zorder=0)
    pow2_axis(ax, med.index)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Speedup over previous step (log scale)")
    ax.set_xlabel("Problem size n")
    ax.grid(axis="y", which="major")
    ax.set_title(title, loc="left")
    legend_above(fig, ax, ncol=2)
    note(fig, "Above 1×: the step helps at that size. Below 1×: it costs more than it saves.")
    save(fig, out, f"{ladder}_step_speedup", formats)


# ---------------------------------------------------------------- specific figures

def sort_throughput(df, out, formats):
    d = df[(df.metric == "time_ms") & (df.distribution == "scene")].copy()
    d["value"] = d.n / (d.value * 1e-3) / 1e9  # Gkeys/s
    s = stats(d, ["variant", "n"])
    fig, ax = plt.subplots(figsize=WIDE)
    for v in ordered("sort", s.variant):
        r = s[s.variant == v].sort_values("n")
        st = style("sort", v)
        ax.plot(r.n, r["median"], label=label("sort", v), markerfacecolor="white", markeredgecolor=st["color"],
                **st)
    pow2_axis(ax, s.n)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_ylabel("Throughput (billion key-value pairs / s, log)")
    ax.set_xlabel("Number of particles n")
    ax.grid(axis="y", which="major")
    ax.set_title("Sorting throughput on depth keys", loc="left")
    legend_above(fig, ax, ncol=3)
    save(fig, out, "sort_throughput", formats)


def sort_distribution(df, out, formats):
    s = stats(df[df.metric == "time_ms"], ["variant", "distribution"])
    dists = ["uniform", "scene", "nearly_sorted", "few_unique", "all_equal"]
    dists = [x for x in dists if x in set(s.distribution)]
    variants = ordered("sort", s.variant)
    n = int(df.n.iloc[0])
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    width = 0.8 / len(variants)
    x = np.arange(len(dists))
    for i, v in enumerate(variants):
        r = s[s.variant == v].set_index("distribution").reindex(dists)
        st = style("sort", v)
        ax.bar(x + (i - (len(variants) - 1) / 2) * width, r["median"], width * 0.92, color=st["color"],
               label=label("sort", v), hatch="////" if step("sort", v).reference else None, edgecolor="white",
               linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", " ") for d in dists])
    log_time_axis(ax)
    ax.set_title(f"Sort time by input distribution (n = {size_label(n)})", loc="left")
    legend_above(fig, ax, ncol=3)
    note(fig, "Radix sorts do the same work for every distribution; comparison sorts (std::sort) do not.")
    save(fig, out, "sort_distribution", formats)


def radix_bits(df, out, formats):
    s = stats(df[df.metric == "time_ms"], ["param_value", "n"])
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    bits = sorted(s.param_value.unique(), key=int)
    cmap = matplotlib.colormaps["viridis"]
    ax = axes[0]
    for i, b in enumerate(bits):
        r = s[s.param_value == b].sort_values("n")
        c = cmap(0.05 + 0.78 * i / max(1, len(bits) - 1))
        ax.plot(r.n, r["median"], marker="os^D"[i % 4], color=c, markerfacecolor="white", markeredgecolor=c,
                label=f"{b}-bit digits ({32 // int(b)} passes)")
    pow2_axis(ax, s.n)
    log_time_axis(ax)
    ax.set_xlabel("Number of keys n")
    ax.set_title("Digit width vs n", loc="left")
    ax = axes[1]
    nmax = s.n.max()
    r = s[s.n == nmax].set_index("param_value").reindex(bits)
    colors = [cmap(0.05 + 0.78 * i / max(1, len(bits) - 1)) for i in range(len(bits))]
    ax.bar([f"{b}" for b in bits], r["median"], color=colors, edgecolor="white")
    for i, m in enumerate(r["median"]):
        ax.annotate(f"{m:.2f} ms", xy=(i, m), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=6.3, color="0.2")
    ax.set_xlabel("Bits per radix pass")
    ax.set_ylabel("Median time (ms)")
    ax.set_title(f"n = {size_label(nmax)}", loc="left")
    ax.grid(axis="y")
    legend_above(fig, axes[0], ncol=4)
    note(fig, "More bits: fewer global passes, but more local split steps and a larger histogram table per pass.")
    fig.tight_layout()
    save(fig, out, "radix_bits", formats)


def key_bits(df, out, formats):
    s = stats(df[df.metric == "time_ms"], ["variant", "param_value", "n"])
    fig, ax = plt.subplots(figsize=WIDE)
    for v in ordered("sort", s.variant):
        st = style("sort", v)
        for bits, ls in (("32", "-"), ("16", ":")):
            r = s[(s.variant == v) & (s.param_value == bits)].sort_values("n")
            ax.plot(r.n, r["median"], color=st["color"], marker=st["marker"], linestyle=ls,
                    markerfacecolor="white" if bits == "32" else st["color"], markeredgecolor=st["color"],
                    label=f"{label('sort', v)}, {bits}-bit keys")
    pow2_axis(ax, s.n)
    log_time_axis(ax)
    ax.set_xlabel("Number of particles n")
    ax.set_title("32-bit float depth keys vs 16-bit quantized keys", loc="left")
    legend_above(fig, ax, ncol=2)
    note(fig, "Solid: 32-bit keys. Dotted, filled markers: 16-bit keys (half the radix passes).")
    save(fig, out, "key_bits", formats)


def sim_attractors(df, out, formats):
    s = stats(df[df.metric == "time_ms"], ["variant", "param_value"])
    s["k"] = s.param_value.astype(int)
    fig, ax = plt.subplots(figsize=WIDE)
    for v in ordered("sim", s.variant):
        r = s[s.variant == v].sort_values("k")
        st = style("sim", v)
        ax.plot(r.k, r["median"], label=label("sim", v), markerfacecolor="white",
                markeredgecolor=st["color"], **st)
    ax.set_xscale("symlog", base=4, linthresh=1)
    ks = sorted(s.k.unique())
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    log_time_axis(ax)
    ax.set_xlabel("Number of attractors (forces per particle)")
    n = int(df.n.iloc[0])
    ax.set_title(f"Simulation step vs attractor count (n = {size_label(n)})", loc="left")
    legend_above(fig, ax, ncol=3)
    note(fig, "Few attractors: memory bound, layout matters. Many: compute bound, the math (rsqrt) matters.")
    save(fig, out, "sim_attractors", formats)


def pipeline_breakdown(df, out, formats):
    s = stats(df, ["variant", "n", "metric"])
    med = s.pivot_table(index=["variant", "n"], columns="metric", values="median")
    sizes = list(dict.fromkeys(nearest(s.n, t) for t in LADDER_SIZES["pipeline"]))
    variants = [v for v in ordered("pipeline", s.variant) if v != "cpu"]
    fig, axes = plt.subplots(1, len(sizes), figsize=(7.0, 0.36 * len(variants) + 1.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, sizes):
        y = np.arange(len(variants))[::-1]
        for yi, v in zip(y, variants):
            if (v, n) not in med.index:
                continue
            row = med.loc[(v, n)]
            left = 0.0
            for metric, lab, color in STAGES:
                w = float(row.get(metric, 0.0))
                ax.barh(yi, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.0,
                        label=lab if yi == y[0] else None)
                left += w
            frame = float(row.get("frame_ms", np.nan))
            ax.plot([frame], [yi], marker="|", color="0.15", markersize=9, markeredgewidth=1.4,
                    label="Frame wall time" if yi == y[0] else None)
            ax.annotate(f"{frame:.2f} ms", xy=(max(frame, left), yi), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=6.3, color="0.2")
        ax.set_yticks(y)
        ax.set_yticklabels([label("pipeline", v) for v in variants])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Milliseconds per frame")
        ax.set_title(f"n = {size_label(n)} particles", loc="left")
        ax.grid(axis="x")
        ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6)
    fig.tight_layout()
    note(fig, "Stage times: CUDA events (GPU), steady clock (host transfers), GL timer queries (draw). "
              "Stages overlap little; the tick is the measured wall time. CPU mode is omitted (see pipeline_frame).")
    save(fig, out, "pipeline_breakdown", formats)


def visual_comparison(run: Path, df: pd.DataFrame | None, out, formats):
    img_dir = run / "images"
    scenes = sorted({p.stem.rsplit("_", 1)[0] for p in img_dir.glob("*_sorted.png")})
    if not scenes:
        return
    kinds = [("sorted", "sorted back to front"), ("unsorted", "unsorted"), ("oit", "weighted blended OIT")]
    kinds = [k for k in kinds if (img_dir / f"{scenes[0]}_{k[0]}.png").exists()]
    fig, axes = plt.subplots(len(scenes), len(kinds), figsize=(7.0, 1.55 * len(scenes) * 3 / len(kinds) + 0.2))
    axes = np.atleast_2d(axes)
    for r, scene in enumerate(scenes):
        for c, (kind, title) in enumerate(kinds):
            diff = ""
            if df is not None and kind != "sorted":
                q = df[(df.distribution == scene) & (df.variant == kind) & (df.param == "-")]
                q = q.set_index("metric").value
                if "mean_abs_diff" in q:
                    diff = f"  (|Δ| {q['mean_abs_diff']:.2f})"
            ax = axes[r, c]
            ax.imshow(plt.imread(img_dir / f"{scene}_{kind}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{scene}: {title}{diff}", loc="left", fontsize=6.5)
    fig.tight_layout()
    note(fig, "|Δ|: mean absolute pixel difference from the sorted render, out of 255.")
    save(fig, out, "visual_comparison", [f for f in formats if f != "pdf"] or ["png"])


def oit_cost(df, out, formats):
    """Frame and draw time of sorted, unsorted and OIT drawing vs n, per scene."""
    keys = [k for k, *_ in TRANSPARENCY if k in set(df.variant)]
    d = df[df.variant.isin(keys) & df.metric.isin(["frame_ms", "draw_ms"])]
    scenes = [x for x in ["galaxy", "smoke"] if x in set(d.distribution)]
    if not scenes:
        return
    s = stats(d, ["distribution", "variant", "metric", "n"])
    fig, axes = plt.subplots(2, len(scenes), figsize=(7.0, 5.0), sharex=True, squeeze=False)
    for c, scene in enumerate(scenes):
        for r, (metric, ylabel) in enumerate([("frame_ms", "Frame time (ms)"), ("draw_ms", "Draw time (ms)")]):
            ax = axes[r, c]
            for key, lab, color, ls in TRANSPARENCY:
                q = s[(s.distribution == scene) & (s.variant == key) & (s.metric == metric)].sort_values("n")
                if q.empty:
                    continue
                ax.plot(q.n, q["median"], color=color, linestyle=ls, marker="o", markersize=2.5, label=lab)
            pow2_axis(ax, s.n)
            log_time_axis(ax, ylabel + ", log scale")
            if r == 0:
                ax.set_title(f"{scene} scene", loc="left")
            else:
                ax.set_xlabel("Particles")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    note(fig, "Frame: wall time with the GPU synchronized. Draw: GL timer query, including the OIT clears and "
              "resolve pass. Shuffled: the same particles drawn through a fixed random permutation.")
    save(fig, out, "oit_cost", formats)


def oit_quality(df, out, formats):
    """Image error vs the sorted render per scene, and the OIT weight sweep."""
    d = df[df.metric == "mean_abs_diff"]
    if "oit" not in set(d.variant):
        return
    fixed = d[d.param == "-"]
    sweep = d[(d.variant == "oit") & (d.param == "weight_ratio")].copy()
    scenes = list(dict.fromkeys(fixed.distribution))
    kinds = [("unsorted", "Unsorted", "#eb6834"), ("oit", "OIT (fp16)", "#1baf7a"),
             ("oit_fp32", "OIT (fp32)", "#8a63d2"), ("sorted16", "Sorted, 16-bit keys", "#2a78d6")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(scenes))
    w = 0.8 / len(kinds)
    for i, (key, lab, color) in enumerate(kinds):
        vals = [fixed[(fixed.distribution == sc) & (fixed.variant == key)].value.mean() for sc in scenes]
        a1.bar(x + (i - (len(kinds) - 1) / 2) * w, vals, width=w, color=color, label=lab)
    a1.set_xticks(x)
    a1.set_xticklabels(scenes)
    a1.set_ylabel("Mean |Δ| from sorted (/255)")
    a1.set_title("Image error against the sorted render", loc="left")
    a1.grid(axis="y")
    a1.legend(fontsize=6.3)
    sweep["ratio"] = sweep.param_value.astype(float)
    for sc in scenes:
        q = sweep[sweep.distribution == sc].sort_values("ratio")
        a2.plot(q.ratio, q.value, marker="o", markersize=3, label=sc)
    a2.set_xscale("log")
    a2.set_xlabel("OIT front-to-back weight ratio")
    a2.set_ylabel("Mean |Δ| from sorted (/255)")
    a2.set_title("OIT weight sweep", loc="left")
    a2.grid(axis="y")
    a2.legend(fontsize=6.3)
    fig.tight_layout()
    note(fig, "1M particles, 1280x720. 16-bit key bars are near zero (under 0.004). Ratio 1 is a plain average of the overlapping colours.")
    save(fig, out, "oit_quality", formats)


def compress_images(run: Path):
    """The C++ PNG writer stores pixels uncompressed; re-encode in place."""
    try:
        from PIL import Image
    except ImportError:
        return
    for p in (run / "images").glob("*.png"):
        if p.stat().st_size > 2_000_000:
            Image.open(p).convert("RGB").save(p, optimize=True)


# ---------------------------------------------------------------- summary

def ladder_table(df, ladder, n, metric="time_ms", dist=None, throughput=False) -> str:
    d = df[(df.metric == metric) & (df.n == n)]
    if dist is not None:
        d = d[d.distribution == dist]
    s = stats(d, ["variant"]).set_index("variant")
    if s.empty:
        return ""
    custom = [x.key for x in LADDERS[ladder] if x.before is not None and not x.reference and x.key in s.index]
    first_gpu = custom[0] if custom else None
    head = "| Step | What changed | Median ms | IQR ms | vs before | vs first GPU step |"
    sep = "|---|---|---:|---:|---:|---:|"
    if throughput:
        head += " Gkeys/s |"
        sep += "---:|"
    rows = [head, sep]
    for v in ordered(ladder, s.index):
        st = step(ladder, v)
        m = s.loc[v, "median"]
        iqr = f"{s.loc[v, 'q1']:.3g}–{s.loc[v, 'q3']:.3g}"
        before = f"{s.loc[st.before, 'median'] / m:.2f}× vs {short(ladder, st.before)}" \
            if st.before in s.index else "–"
        vs_first = f"{s.loc[first_gpu, 'median'] / m:.2f}×" if first_gpu and v != "cpu" and \
            step(ladder, v).before is not None else "–"
        row = f"| {st.label} | {st.note} | {m:.4g} | {iqr} | {before} | {vs_first} |"
        if throughput:
            row += f" {n / (m * 1e-3) / 1e9:.2f} |"
        rows.append(row)
    return "\n".join(rows)


def summary(run: Path, data, meta) -> str:
    sysinfo = meta.get("system", {})
    gpu = sysinfo.get("gpu", {})
    lines = [f"# Benchmark summary: `{run.name}`", ""]
    if sysinfo:
        lines += [
            f"- GPU: {gpu.get('name')} (CC {gpu.get('compute_capability')}, {gpu.get('sm_count')} SMs, "
            f"~{gpu.get('peak_bandwidth_gbs', 0):.0f} GB/s peak)",
            f"- CPU: {sysinfo.get('cpu', {}).get('name')}",
            f"- CUDA: toolkit {sysinfo.get('cuda', {}).get('toolkit')}, driver {sysinfo.get('cuda', {}).get('driver')}",
            f"- Build: {sysinfo.get('build', {}).get('type')}, {sysinfo.get('build', {}).get('cxx_compiler')}",
            f"- Git: {sysinfo.get('git', {}).get('commit') or 'unknown'}"
            f"{' (dirty)' if sysinfo.get('git', {}).get('dirty') else ''}",
            f"- Run: {meta.get('run', {}).get('started')}, {meta.get('run', {}).get('reps')} reps after "
            f"{meta.get('run', {}).get('warmup')} warmup (CPU: {meta.get('run', {}).get('cpu_reps')})",
            "",
            "Medians of raw repetitions; IQR = 25th–75th percentile. GPU timings use CUDA events "
            "after an L2 flush.",
            "",
        ]
    sections = [
        ("scan", "Scan (exclusive prefix sum)", None, False),
        ("sort", "Sort (depth keys of the galaxy scene)", "scene", True),
        ("sim", "Simulation step (swarm scene, 16 attractors)", None, False),
    ]
    for ladder, title, dist, tp in sections:
        if ladder not in data:
            continue
        df = data[ladder]
        lines += [f"## {title}", ""]
        for t in LADDER_SIZES[ladder]:
            n = nearest(df.n, t)
            lines += [f"### n = {size_label(n)}", "", ladder_table(df, ladder, n, dist=dist, throughput=tp), ""]
    if "pipeline" in data:
        df = pipeline_ladder_data(data["pipeline"])
        lines += ["## Full frame (galaxy scene)", ""]
        med = stats(df, ["variant", "n", "metric"]).pivot_table(index=["variant", "n"], columns="metric",
                                                                values="median")
        for t in LADDER_SIZES["pipeline"]:
            n = nearest(df.n, t)
            lines += [f"### n = {size_label(n)}", "",
                      "| Mode | sim | keys | sort | transfer | draw | frame (ms) | vs before |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for v in ordered("pipeline", df.variant):
                if (v, n) not in med.index:
                    continue
                r = med.loc[(v, n)]
                st = step("pipeline", v)
                before = f"{med.loc[(st.before, n), 'frame_ms'] / r['frame_ms']:.2f}×" \
                    if st.before and (st.before, n) in med.index else "–"
                lines.append(f"| {st.label} | {r.get('sim_ms', 0):.3f} | {r.get('keys_ms', 0):.3f} | "
                             f"{r.get('sort_ms', 0):.3f} | {r.get('transfer_ms', 0):.3f} | {r.get('draw_ms', 0):.3f} | "
                             f"{r['frame_ms']:.3f} | {before} |")
            lines.append("")
    if "pipeline" in data:
        df = data["pipeline"]
        keys = [k for k, *_ in TRANSPARENCY if k in set(df.variant)]
        med = stats(df[df.variant.isin(keys)], ["distribution", "variant", "n", "metric"]).pivot_table(
            index=["distribution", "variant", "n"], columns="metric", values="median")
        names = {k: lab for k, lab, *_ in TRANSPARENCY}
        lines += ["## Sorting vs OIT", ""]
        for scene in [x for x in ["galaxy", "smoke"] if x in set(df.distribution)]:
            for t in LADDER_SIZES["pipeline"]:
                n = nearest(df.n, t)
                lines += [f"### {scene}, n = {size_label(n)}", "",
                          "| Drawing | sort | draw | frame (ms) | vs sorted (custom radix) |", "|---|---:|---:|---:|---:|"]
                ref = med.loc[(scene, "gpu_interop_fused_16bit", n), "frame_ms"] \
                    if (scene, "gpu_interop_fused_16bit", n) in med.index else np.nan
                for k in keys:
                    if (scene, k, n) not in med.index:
                        continue
                    r = med.loc[(scene, k, n)]
                    lines.append(f"| {names[k]} | {r.get('sort_ms', 0):.3f} | {r.get('draw_ms', 0):.3f} | "
                                 f"{r['frame_ms']:.3f} | {ref / r['frame_ms']:.2f}× |")
                lines.append("")
    if "visual" in data:
        df = data["visual"]
        lines += ["## Image differences", "",
                  "Mean absolute difference from the sorted render (/255), and the share of pixels that "
                  "change by more than 8/255.", "",
                  "| Scene | unsorted | changed | OIT | changed | OIT fp32 | 16-bit keys |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        fixed = df[df.param == "-"]
        for scene in fixed.distribution.unique():
            q = fixed[fixed.distribution == scene].set_index(["variant", "metric"]).value
            get = lambda v, m: q.get((v, m), np.nan)  # noqa: E731
            lines.append(f"| {scene} | {get('unsorted', 'mean_abs_diff'):.3f} | "
                         f"{100 * get('unsorted', 'changed_pixel_fraction'):.1f}% | "
                         f"{get('oit', 'mean_abs_diff'):.3f} | {100 * get('oit', 'changed_pixel_fraction'):.1f}% | "
                         f"{get('oit_fp32', 'mean_abs_diff'):.3f} | {get('sorted16', 'mean_abs_diff'):.4f} |")
        sweep = df[(df.param == "weight_ratio") & (df.metric == "mean_abs_diff")]
        if not sweep.empty:
            ratios = sorted(set(sweep.param_value), key=float)
            lines += ["", "OIT weight sweep, mean absolute difference from sorted (/255):", "",
                      "| Scene | " + " | ".join(f"ratio {r}" for r in ratios) + " |",
                      "|---|" + "---:|" * len(ratios)]
            for scene in sweep.distribution.unique():
                q = sweep[sweep.distribution == scene].set_index("param_value").value
                lines.append(f"| {scene} | " + " | ".join(f"{q[r]:.3f}" for r in ratios) + " |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="results/<run> directory")
    ap.add_argument("--output", type=Path, help="figure directory (default: <run>/figures)")
    ap.add_argument("--format", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"])
    args = ap.parse_args()

    run = args.run
    out = args.output or run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data, meta = load(run)
    if not data:
        raise SystemExit(f"no CSV files in {run}")
    compress_images(run)
    f = args.format

    with plt.style.context(STYLE):
        if "scan" in data:
            df = data["scan"]
            runtime_figure(df, "scan", out, f, "Exclusive scan of n uint32 values")
            ladder_figure(df, "scan", out, f, "Scan: each optimization step, before and after")
            step_speedup_figure(df, "scan", out, f, "Scan: speedup of each step over the previous one")
        if "sort" in data:
            df = data["sort"]
            runtime_figure(df, "sort", out, f, "Sorting depth keys (key-value pairs)", dist="scene",
                           footnote="Keys: view depths of the galaxy scene. CPU measured up to 4M keys.")
            ladder_figure(df, "sort", out, f, "Sort: each optimization step, before and after", dist="scene")
            step_speedup_figure(df, "sort", out, f, "Sort: speedup of each step over the previous one",
                                dist="scene")
            sort_throughput(df, out, f)
        if "sort_dist" in data:
            sort_distribution(data["sort_dist"], out, f)
        if "radix_bits" in data:
            radix_bits(data["radix_bits"], out, f)
        if "key_bits" in data:
            key_bits(data["key_bits"], out, f)
        if "sim" in data:
            df = data["sim"]
            runtime_figure(df, "sim", out, f, "One simulation step (16 attractors)",
                           footnote="CPU measured up to 4M particles.")
            ladder_figure(df, "sim", out, f, "Simulation: each optimization step, before and after")
            step_speedup_figure(df, "sim", out, f, "Simulation: speedup of each step over the previous one")
        if "sim_attractors" in data:
            sim_attractors(data["sim_attractors"], out, f)
        if "pipeline" in data:
            oit_cost(data["pipeline"], out, f)
            df = pipeline_ladder_data(data["pipeline"])
            runtime_figure(df, "pipeline", out, f, "Full frame: simulate, sort, draw (galaxy scene)",
                           metric="frame_ms", footnote="Wall time per frame with the GPU synchronized. "
                                                       "CPU mode measured up to 1M particles.",
                           name="pipeline_frame")
            ladder_figure(df, "pipeline", out, f, "Full frame: each pipeline step, before and after",
                          metric="frame_ms", name="pipeline_ladder")
            pipeline_breakdown(df, out, f)
        if "visual" in data:
            oit_quality(data["visual"], out, f)
        visual_comparison(run, data.get("visual"), out, f)

    (run / "summary.md").write_text(summary(run, data, meta), encoding="utf-8")
    print(f"figures: {out}\nsummary: {run / 'summary.md'}")


if __name__ == "__main__":
    main()
