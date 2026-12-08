"""Validate schema-2 ReLU locality outputs and produce compact CSV/SVG comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path


def validate_and_compare(root: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((root / "summary.json").read_text())
    args = summary["args"]
    assert summary["schema_version"] == 2
    assert summary["completed_sequences"] == args["num_sequences"]
    modes = [(mode, None) if mode == "positive_only" else (mode, frac)
             for mode in args["selection_modes"]
             for frac in ([None] if mode == "positive_only" else args["mlp_keep_fracs"])]
    expected = {(mode, frac, layer, lag, condition)
                for mode, frac in modes for layer in range(summary["num_layers"])
                for lag in args["lags"] for condition in ["actual", "shuffled"]}
    seen = defaultdict(set)
    pooled = defaultdict(lambda: [0., 0.])
    for line in (root / "sequence_local_metrics.jsonl").open():
        row = json.loads(line)
        key = (row["selection_mode"], row["keep_frac"], row["layer"], row["lag"], row["condition"])
        assert key in expected and row["sequence_id"] not in seen[key]
        seen[key].add(row["sequence_id"])
        pairs = (args["decode_len"] - row["lag"]) * (args["shuffle_repeats"] if row["condition"] == "shuffled" else 1)
        assert row["num_pairs"] == pairs
        assert row["valid_recall_pairs"] + row["empty_current_pairs"] == pairs
        assert row["valid_jaccard_pairs"] + row["empty_both_pairs"] == pairs
        assert math.isclose(row["intersection_mean"], row["positive_intersection_mean"] + row["zero_intersection_mean"], abs_tol=1e-8)
        for metric in ["overlap_recall", "jaccard", "mask_agreement", "zero_intersection_fraction"]:
            value = row[metric]
            assert value is None or math.isfinite(value) and 0 <= value <= 1
        if row["selection_mode"] == "positive_only":
            assert row["zero_intersection_mean"] == 0
        totals = pooled[(key[0], key[1], key[3], key[4])]
        totals[0] += row["zero_intersection_mean"] * pairs
        totals[1] += row["intersection_mean"] * pairs
    assert set(seen) == expected
    assert all(ids == set(range(args["num_sequences"])) for ids in seen.values())
    frequency_keys = set()
    for line in (root / "sequence_frequency_metrics.jsonl").open():
        row = json.loads(line)
        key = (row["selection_mode"], row["keep_frac"], row["layer"], row["sequence_id"])
        assert key not in frequency_keys
        frequency_keys.add(key)
        assert row["num_tokens"] == args["decode_len"]
        assert 0 <= row["positive_fraction"] <= 1 and 0 <= row["selected_fraction"] <= 1
        if row["selection_mode"] == "positive_only":
            assert row["zero_fill_count_mean"] == 0
            assert row["positive_fraction"] == row["selected_fraction"]
        else:
            k = max(1, min(summary["mlp_target_dim"], round(summary["mlp_target_dim"] * row["keep_frac"])))
            assert row["selected_count_mean"] == k
    assert frequency_keys == {(mode, frac, layer, seq) for mode, frac in modes
                              for layer in range(summary["num_layers"]) for seq in range(args["num_sequences"])}
    summary_keys = [(r["selection_mode"], r["keep_frac"], r["layer"], r["lag"]) for r in summary["results"]]
    expected_summary = {(mode, frac, layer, lag) for mode, frac in modes
                        for layer in [*range(summary["num_layers"]), "all"] for lag in args["lags"]}
    assert len(summary_keys) == len(set(summary_keys)) and set(summary_keys) == expected_summary
    frequency_summary_keys = [(r["selection_mode"], r["keep_frac"], r["layer"]) for r in summary["frequency_results"]]
    assert len(frequency_summary_keys) == len(set(frequency_summary_keys))
    assert set(frequency_summary_keys) == {(mode, frac, layer) for mode, frac in modes
                                         for layer in [*range(summary["num_layers"]), "all"]}
    freq = {(r["selection_mode"], r["keep_frac"]): r for r in summary["frequency_results"] if r["layer"] == "all"}
    comparison = []
    for r in summary["results"]:
        if r["layer"] != "all":
            continue
        f = freq[(r["selection_mode"], r["keep_frac"])]
        zero, inter = pooled[(r["selection_mode"], r["keep_frac"], r["lag"], "actual")]
        comparison.append(dict(selection_mode=r["selection_mode"], keep_frac=r["keep_frac"], lag=r["lag"],
            positive_fraction=f["positive_fraction"], selected_fraction=f["selected_fraction"],
            zero_fill_fraction=f["zero_fill_fraction"], zero_intersection_fraction_pooled=zero / inter if inter else None,
            actual_recall=r["actual_overlap_recall"], shuffled_recall=r["shuffled_overlap_recall"],
            excess_recall=r["actual_minus_shuffled_overlap_recall"],
            excess_recall_ci_low=r["actual_minus_shuffled_overlap_recall_ci_low"],
            excess_recall_ci_high=r["actual_minus_shuffled_overlap_recall_ci_high"],
            actual_jaccard=r["actual_jaccard"], shuffled_jaccard=r["shuffled_jaccard"],
            excess_intersection_mean=r["actual_minus_shuffled_intersection_mean"],
            excess_positive_intersection_mean=r["actual_minus_shuffled_positive_intersection_mean"],
            excess_zero_intersection_mean=r["actual_minus_shuffled_zero_intersection_mean"]))
    return summary, comparison


def write_svg(root: Path, summary: dict, rows: list[dict]) -> None:
    """Small dependency-free vector chart; source CSV remains the numeric authority."""
    width, height = 1100, 790
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:sans-serif;fill:#243247} .grid{stroke:#e1e5eb;stroke-width:1}</style>']
    def text(x, y, value, size=14, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{html.escape(str(value))}</text>')
    text(40, 32, f"ReLU temporal locality | {summary['model_name']} | {summary['completed_sequences']} {summary['args']['dataset']} windows", 22)
    text(40, 58, "Recall: all-layer window means. Zero-involved intersection share: pooled counts (ratio of sums).", 14)
    colors = {"post_relu_topk": "#c34a36", "pre_relu_topk": "#286bb0", "positive_only": "#288251"}
    fracs = summary["args"]["mlp_keep_fracs"]
    lag1 = { (r["selection_mode"],r["keep_frac"]):r for r in rows if r["lag"] == 1}
    def panel(x, y, title, curves, labels, bounds=(0., 1.), intervals=None):
        w, h = 420, 235
        lo, hi = bounds
        def ordinate(value):
            return y+h*(hi-value)/(hi-lo)
        text(x, y-14, title, 17)
        for tick in [lo+(hi-lo)*i/4 for i in range(5)]:
            yy=ordinate(tick)
            svg.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" class="grid"/>')
            text(x-9, yy+4, f"{tick:.3f}" if hi-lo<.5 else f"{tick:.2f}", 12, "end")
        if lo<0<hi:
            yy=ordinate(0)
            svg.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="#6d7785" stroke-dasharray="4 3"/>')
        if intervals:
            for name, values in intervals:
                for i,(low,high) in enumerate(values):
                    if low is None or high is None:
                        continue
                    xx=x+w*i/max(1,len(values)-1)
                    svg.append(f'<line x1="{xx}" y1="{ordinate(low)}" x2="{xx}" y2="{ordinate(high)}" stroke="{colors[name]}" stroke-width="2" opacity=".6"/>')
        for i,label in enumerate(labels):
            xx=x+w*i/max(1,len(labels)-1)
            text(xx,y+h+22,label,12,"middle")
        for name, values, dashed in curves:
            color=colors[name]
            coords=[(x+w*i/max(1,len(values)-1), ordinate(v)) for i,v in enumerate(values) if v is not None]
            pts=" ".join(f"{a:.2f},{b:.2f}" for a,b in coords)
            dash=' stroke-dasharray="7 5"' if dashed else ''
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
            if not dashed:
                for a,b in coords:
                    svg.append(f'<circle cx="{a}" cy="{b}" r="3.5" fill="{color}"/>')
    budget_modes=["post_relu_topk","pre_relu_topk"]
    labels=[f"{frac:.0%}" for frac in fracs]
    curves=[(mode,[lag1[(mode,f)][metric] for f in fracs],shuffled)
            for mode in budget_modes for metric,shuffled in [("actual_recall",False),("shuffled_recall",True)]]
    pos=lag1[("positive_only",None)]
    curves.extend([("positive_only",[pos["actual_recall"]]*len(fracs),False),("positive_only",[pos["shuffled_recall"]]*len(fracs),True)])
    panel(80,110,"Lag 1 recall: actual / shuffled",curves,labels)
    panel(650,110,"Zero-involved intersections: pooled share",[(m,[lag1[(m,f)]["zero_intersection_fraction_pooled"] for f in fracs],False) for m in budget_modes],labels)
    lags=summary["args"]["lags"]
    reference=min(fracs,key=lambda x:abs(x-.2))
    excess_curves, intervals = [], []
    for mode, frac in [("post_relu_topk",reference),("pre_relu_topk",reference),("positive_only",None)]:
        points=[next(r for r in rows if r["selection_mode"]==mode and r["keep_frac"]==frac and r["lag"]==lag) for lag in lags]
        excess_curves.append((mode,[r["excess_recall"] for r in points],False))
        intervals.append((mode,[(r["excess_recall_ci_low"],r["excess_recall_ci_high"]) for r in points]))
    limits=[v for _,pairs in intervals for pair in pairs for v in pair if v is not None]+[0.]
    margin=max(.005,(max(limits)-min(limits))*.08)
    panel(80,470,f"Above shuffle: 95% CI, budget {reference:.0%}",excess_curves,[str(l) for l in lags],
          bounds=(min(limits)-margin,max(limits)+margin),intervals=intervals)
    panel(650,470,"Selected entries that are zero-filled",[(m,[lag1[(m,f)]["zero_fill_fraction"] for f in fracs],False) for m in budget_modes],labels)
    for i,(name,color) in enumerate(colors.items()):
        xx=80+i*320
        svg.append(f'<line x1="{xx}" y1="760" x2="{xx+30}" y2="760" stroke="{color}" stroke-width="3"/>')
        text(xx+40,765,name,14)
    svg.append('</svg>')
    (root/'comparison.svg').write_text('\n'.join(svg)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args()
    summary,rows=validate_and_compare(args.run_dir)
    with (args.run_dir/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    write_svg(args.run_dir,summary,rows)
    print(json.dumps(dict(validated_sequences=summary['completed_sequences'],lag1=[r for r in rows if r['lag']==1]),indent=2))


if __name__=='__main__':
    main()
