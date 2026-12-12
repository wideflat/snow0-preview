"""Build the figures of the Snow0-Preview-LIBEROplus model card and of this repository's README (standalone SVG, English).

  python3 -m tools.build_figures --records results/paired --step 040000 --timing results/paired/finetune_timing_liberoplus.json --out-dir <dir>

Every measured number is read from the paired records (made by `tools/paired_s700_runs.py`) and the timing record (made by `tools/train_timing.py`):
  paired_s700_<step>.json         this model vs the no-robot-pretraining version (started from Florence-2-large; not released)
  paired_s700_oftplus_<step>.json this model vs OFT+ (our run, same 700 tasks, same harness)
The only numbers written in this file are the OFT+ authors' reported per-perturbation figures (a CLAIM): other people's numbers, the full 10,030 tasks,
conditions not stated, drawn with a different mark (a hollow diamond) from the measured bars.

  fig1_by_perturbation_vertical.svg  success rate per perturbation at --step, vertical bars
  fig1_by_perturbation.svg           the same data, horizontal bars (an alternative layout)
  fig3_training_curve.svg            700-task success rate against fine-tuning time (horizontal axis proportional to hours) for every step that has both records; OFT+ as a dashed line.
                                     The band is the binomial 95% interval of one model's rate on 700 tasks (not the paired interval)
Totals are unweighted over the 700 tasks (7 perturbations x 100). The SVG files were converted to PNG for the README with an SVG renderer (not part of this tool).
No default values. An existing output file is an error.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
from collections.abc import Sequence

DIM_EN = {"camera": "Camera viewpoint", "robot": "Robot initial pose", "language": "Language", "light": "Light",
          "background": "Background", "noise": "Sensor noise", "layout": "Object layout"}
# OFT+ authors' reported per-perturbation success rates (arXiv 2510.13626). Other people's numbers, full 10,030 tasks, conditions not stated.
CLAIM = {"camera": 92.8, "robot": 30.3, "language": 85.8, "light": 94.9, "background": 93.9, "noise": 89.3, "layout": 77.6}
N_TASKS = 700
W = 760
BLUE, GREY, ORANGE, INK, MUTED, GRID = "#2f6fdb", "#8b94a5", "#d9792b", "#1d2430", "#5d6675", "#e2ded4"
STYLE = (f".grid{{stroke:{GRID};stroke-width:1}}.tick,.note{{fill:{MUTED};font-size:11px}}.lab{{fill:{INK};font-size:13px}}"
         f".val{{fill:{INK};font-size:11px;font-weight:600}}.claim{{fill:#ffffff;stroke:{INK};stroke-width:1.8}}"
         f".oftline{{stroke:{ORANGE};stroke-width:2;stroke-dasharray:6 4}}.oftlab{{fill:{ORANGE};font-size:12px;font-weight:600}}"
         f".m1line{{fill:none;stroke:{BLUE};stroke-width:2.5}}.refline{{fill:none;stroke:{GREY};stroke-width:2;stroke-dasharray:2 4}}"
         f".ci{{stroke:{BLUE};stroke-width:3;stroke-linecap:round}}.legend{{fill:{INK};font-size:12px}}text{{font-family:Helvetica,Arial,sans-serif}}")
LABEL_OWN = "Snow0-Preview-LIBEROplus ({k}k steps)"
LABEL_REF = "No robot-data pretraining (from Florence-2-large; not released)"
LABEL_OFT = "OFT+ (7B; our run, same harness)"
LABEL_CLAIM = "OFT+ authors' reported value (not measured by us)"


def load(path: pathlib.Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def svg_open(width: int, height: int, label: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{label}">',
            f"<style>{STYLE}</style>", f'<rect width="{width}" height="{height}" fill="#ffffff"/>']


def rows(vs_ref: dict, vs_oft: dict) -> list[dict]:
    if set(vs_ref["per_dimension"]) != set(DIM_EN) or set(vs_oft["per_dimension"]) != set(DIM_EN):
        raise ValueError("perturbation names changed")
    out = []
    for d in DIM_EN:
        if vs_ref["per_dimension"][d]["a_rate"] != vs_oft["per_dimension"][d]["a_rate"]:
            raise ValueError(f"this model's rate differs between the two records for {d}")
        out.append({"name": DIM_EN[d], "own": vs_ref["per_dimension"][d]["a_rate"], "ref": vs_ref["per_dimension"][d]["b_rate"],
                    "oft": vs_oft["per_dimension"][d]["b_rate"], "claim": CLAIM[d]})
    return out


def legend(out: list[str], x: int, step_k: int) -> None:
    out.append(f'<rect x="{x}" y="8" width="12" height="12" rx="3" fill="{BLUE}"/><text x="{x + 18}" y="18" class="legend">{LABEL_OWN.format(k=step_k)}</text>')
    out.append(f'<rect x="{x + 250}" y="8" width="12" height="12" rx="3" fill="{GREY}"/><text x="{x + 268}" y="18" class="legend">{LABEL_REF}</text>')
    out.append(f'<rect x="{x}" y="28" width="12" height="12" rx="3" fill="{ORANGE}"/><text x="{x + 18}" y="38" class="legend">{LABEL_OFT}</text>')
    out.append(f'<path d="M{x + 256} 34 l5 5 l-5 5 l-5 -5 z" class="claim"/><text x="{x + 268}" y="43" class="legend">{LABEL_CLAIM}</text>')


def fig_bars_vertical(step_k: int, data: list[dict]) -> str:
    left, right, top, bottom = 52, 20, 66, 58
    height = 400
    plot_w, plot_h = W - left - right, height - top - bottom
    group_w = plot_w / len(data)
    bar_w = group_w * 0.26
    out = svg_open(W, height, "Success rate per perturbation: this model, the no-pretraining version and OFT+")
    legend(out, left, step_k)

    def py(v: float) -> float:
        return top + plot_h * (100 - v) / 100

    for tick in range(0, 101, 20):
        out.append(f'<line x1="{left}" y1="{py(tick):.1f}" x2="{W - right}" y2="{py(tick):.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{py(tick) + 4:.1f}" class="tick" text-anchor="end">{tick}%</text>')
    for i, row in enumerate(data):
        cx = left + group_w * (i + 0.5)
        for dx, key, color in ((-1.5 * bar_w - 1, "own", BLUE), (-0.5 * bar_w, "ref", GREY), (0.5 * bar_w + 1, "oft", ORANGE)):
            v, x = row[key], cx + dx
            out.append(f'<rect x="{x:.1f}" y="{py(v):.1f}" width="{bar_w:.1f}" height="{py(0) - py(v):.1f}" rx="3" fill="{color}"/>')
            out.append(f'<text x="{x + bar_w / 2:.1f}" y="{py(v) - 5:.1f}" class="val" text-anchor="middle">{v:.0f}</text>')
        dx = cx + 0.5 * bar_w + 1 + bar_w + 8                                     # the OFT+ authors' value sits just right of the OFT+ bar (clear of its label)
        out.append(f'<path d="M{dx:.1f} {py(row["claim"]) - 5:.1f} l5 5 l-5 5 l-5 -5 z" class="claim"/>')
        words = row["name"].split(" ")
        lines = [words[0], " ".join(words[1:])] if len(words) > 1 else [row["name"]]
        for k, line in enumerate(lines):
            out.append(f'<text x="{cx:.1f}" y="{height - bottom + 18 + 14 * k}" class="lab" text-anchor="middle">{line}</text>')
    out.append("</svg>")
    return "".join(out)


def fig_bars_horizontal(step_k: int, data: list[dict]) -> str:
    row_h, top, left = 58, 58, 150
    height = top + row_h * len(data) + 34
    plot = W - left - 30
    out = svg_open(W, height, "Success rate per perturbation: this model, the no-pretraining version and OFT+")
    legend(out, left, step_k)
    for tick in range(0, 101, 20):
        x = left + plot * tick / 100
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{height - 28}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{height - 10}" class="tick" text-anchor="middle">{tick}%</text>')
    for i, row in enumerate(data):
        y = top + i * row_h
        out.append(f'<text x="{left - 10}" y="{y + 25}" class="lab" text-anchor="end">{row["name"]}</text>')
        cx = left + plot * row["claim"] / 100
        for j, (key, color) in enumerate((("own", BLUE), ("ref", GREY), ("oft", ORANGE))):
            v, yy = row[key], y + 4 + j * 15
            end = left + plot * v / 100
            label_x = cx + 9 if (j == 2 and end - 6 <= cx <= end + 24) else end + 5
            out.append(f'<rect x="{left}" y="{yy}" width="{plot * v / 100:.1f}" height="12" rx="3" fill="{color}"/>')
            out.append(f'<text x="{label_x:.1f}" y="{yy + 10}" class="val">{v:.0f}</text>')
        out.append(f'<path d="M{cx:.1f} {y + 34} l5 5 l-5 5 l-5 -5 z" class="claim"/>')
    out.append("</svg>")
    return "".join(out)


def fig_curve(points: list[dict], oft_rate: float, released_k: int) -> str:
    top, left, height = 40, 56, 320
    plot_w, plot_h = W - left - 80, height - top - 80
    lo, hi = 55.0, 92.0
    hours_max = 13.0                      # the horizontal axis is proportional to fine-tuning hours (0 to 13)

    def px(hours: float) -> float:
        return left + plot_w * hours / hours_max

    def py(v: float) -> float:
        return top + plot_h * (hi - v) / (hi - lo)

    out = svg_open(W, height, "700-task success rate against fine-tuning time")
    out.append(f'<text x="{left}" y="20" class="legend">700 tasks (7 x 100). Blue: this model (ring = released). Grey dotted: no robot-data pretraining. Band: 95%.</text>')
    for tick in range(60, 91, 10):
        out.append(f'<line x1="{left}" y1="{py(tick):.1f}" x2="{left + plot_w}" y2="{py(tick):.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{py(tick) + 4:.1f}" class="tick" text-anchor="end">{tick}%</text>')
    axis_y = top + plot_h
    for hour in range(0, 13, 2):
        out.append(f'<line x1="{px(hour):.1f}" y1="{top}" x2="{px(hour):.1f}" y2="{axis_y}" class="grid"/>')
        out.append(f'<text x="{px(hour):.1f}" y="{axis_y + 16}" class="tick" text-anchor="middle">{hour} h</text>')
    out.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 12}" class="tick" text-anchor="middle">Fine-tuning time on one NVIDIA L40S (hours; the labels in the second row are the checkpoint steps)</text>')
    oy = py(oft_rate)
    out.append(f'<line x1="{left}" y1="{oy:.1f}" x2="{left + plot_w}" y2="{oy:.1f}" class="oftline"/>')
    out.append(f'<text x="{left + 6}" y="{oy - 8:.1f}" class="oftlab">OFT+ (our run) {oft_rate:.1f}%</text>')
    ref_pts = " ".join("%.1f,%.1f" % (px(p["hours"]), py(p["ref"])) for p in points)
    out.append(f'<polyline points="{ref_pts}" class="refline"/>')
    for p in points:
        out.append(f'<circle cx="{px(p["hours"]):.1f}" cy="{py(p["ref"]):.1f}" r="3.5" fill="{GREY}"/>')
    for p in points:
        band = 1.96 * math.sqrt(p["rate"] / 100 * (1 - p["rate"] / 100) / N_TASKS) * 100
        out.append(f'<line x1="{px(p["hours"]):.1f}" y1="{py(p["rate"] + band):.1f}" x2="{px(p["hours"]):.1f}" y2="{py(p["rate"] - band):.1f}" class="ci"/>')
    own_pts = " ".join("%.1f,%.1f" % (px(p["hours"]), py(p["rate"])) for p in points)
    out.append(f'<polyline points="{own_pts}" class="m1line"/>')
    for p in points:
        x, y = px(p["hours"]), py(p["rate"])
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
        label_y = y + 20 if abs(p["rate"] - oft_rate) < 2.5 else y - 8          # keep the value clear of the OFT+ line
        if p["step_k"] == released_k:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="none" stroke="{INK}" stroke-width="1.6"/>')
        if p is points[0]:          # the first value sits to the left of its point: to the right it would lie on the rising line
            out.append(f'<text x="{x - 16:.1f}" y="{label_y - 2:.1f}" class="val" text-anchor="end">{p["rate"]:.1f}</text>')
        else:
            out.append(f'<text x="{x + 16:.1f}" y="{label_y - 2:.1f}" class="val">{p["rate"]:.1f}</text>')
        out.append(f'<text x="{x + 8:.1f}" y="{py(p["ref"]) + 16:.1f}" class="tick">{p["ref"]:.1f}</text>')
        out.append(f'<text x="{x:.1f}" y="{axis_y + 32}" class="tick" text-anchor="middle">{p["step_k"]}k ({p["hours"]:.1f} h)</text>')
    out.append("</svg>")
    return "".join(out)


def build(records: pathlib.Path, step: str, timing: dict) -> dict[str, str]:
    steps_ref = sorted(re.fullmatch(r"paired_s700_(\d{6})\.json", f.name).group(1) for f in records.glob("paired_s700_[0-9]*.json"))
    steps_oft = sorted(re.fullmatch(r"paired_s700_oftplus_(\d{6})\.json", f.name).group(1) for f in records.glob("paired_s700_oftplus_*.json"))
    if steps_ref != steps_oft:
        raise ValueError(f"steps with a no-pretraining pairing {steps_ref} differ from steps with an OFT+ pairing {steps_oft}")
    if step not in steps_ref:
        raise ValueError(f"no records for --step {step}; have {steps_ref}")
    hours = {c["step"]: c["train_elapsed_s"] / 3600 for c in timing["checkpoints"]}
    points, oft_rates = [], set()
    for s in steps_ref:
        ref, oft = load(records / f"paired_s700_{s}.json"), load(records / f"paired_s700_oftplus_{s}.json")
        if ref["total"]["a_rate"] != oft["total"]["a_rate"]:
            raise ValueError(f"this model's total differs between the records at {s}")
        oft_rates.add(oft["total"]["b_rate"])
        points.append({"step_k": int(s) // 1000, "rate": ref["total"]["a_rate"], "ref": ref["total"]["b_rate"], "hours": hours[int(s)]})
    if len(oft_rates) != 1:
        raise ValueError(f"OFT+ rate is not one value: {oft_rates}")
    data = rows(load(records / f"paired_s700_{step}.json"), load(records / f"paired_s700_oftplus_{step}.json"))
    k = int(step) // 1000
    return {"fig1_by_perturbation_vertical.svg": fig_bars_vertical(k, data), "fig1_by_perturbation.svg": fig_bars_horizontal(k, data),
            "fig3_training_curve.svg": fig_curve(points, oft_rates.pop(), k)}


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=pathlib.Path, required=True)
    parser.add_argument("--step", required=True, help="6 digits, the checkpoint shown in the per-perturbation figures")
    parser.add_argument("--timing", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(list(argv))
    for name, content in build(args.records, args.step, load(args.timing)).items():
        with (args.out_dir / name).open("x", encoding="utf-8") as handle:      # FileExistsError if present
            handle.write(content)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
