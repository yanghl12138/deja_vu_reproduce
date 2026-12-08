"""Plot completed positive-frequency summaries without optional plotting dependencies."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path


def validate_run(root: Path, reference_dir: Path | None = None) -> dict:
    summary = json.loads((root/"summary.json").read_text())
    layers, length, neurons = summary["mask_shape_per_sequence"]
    n = summary["completed_sequences"]
    windows = summary["frequency_windows"]
    if "args" in summary:
        assert n == summary["args"]["num_sequences"]
    expected = {(seq, layer, w) for seq in range(n) for layer in range(layers) for w in windows}
    seen = set()
    previous = {}
    if reference_dir is not None:
        old_summary = json.loads((reference_dir/"summary.json").read_text())
        assert summary["token_blocks_sha256"] == old_summary["token_blocks_sha256"], "Different input token blocks"
        for line in (reference_dir/"sequence_frequency_metrics.jsonl").open():
            row = json.loads(line)
            if row["selection_mode"] == "positive_only":
                previous[(row["sequence_id"], row["layer"])] = row
    reference_checks = 0
    for line in (root/"sequence_window_frequency.jsonl").open():
        row = json.loads(line)
        key = (row["sequence_id"], row["layer"], row["window_size"])
        assert key in expected and key not in seen
        seen.add(key)
        w = row["window_size"]
        hist = row["histogram_counts"]
        denominator = neurons*(length-w+1)
        assert row["num_windows"] == length-w+1 and row["num_neurons"] == neurons
        assert len(hist) == w+1 and all(isinstance(x,int) and x>=0 for x in hist)
        assert sum(hist) == denominator
        assert row["mean_frequency"] == sum(i*x for i,x in enumerate(hist))/(denominator*w)
        assert row["always_on_rate"] == hist[-1]/denominator
        assert row["never_on_rate"] == hist[0]/denominator
        assert row["mostly_on_rate"] == sum(hist[(4*w+4)//5:])/denominator
        coverages = [row[f"hot_{p}pct_coverage"] for p in (1,5,10)]
        assert coverages == [None]*3 or all(0<=v<=1 for v in coverages) and coverages == sorted(coverages)
        if reference_dir is not None and w == length:
            old = previous[(row["sequence_id"],row["layer"])]
            for metric in ["mean_frequency","always_on_rate","mostly_on_rate","never_on_rate","unique_selected_fraction"]:
                assert abs(row[metric]-old[metric])<1e-12, (key,metric,row[metric],old[metric])
            reference_checks += 1
    assert seen == expected
    expected_summary = {(layer,w) for layer in [*range(layers),"all"] for w in windows}
    keys = [(r["layer"],r["window_size"]) for r in summary["results"]]
    assert len(set(keys)) == len(keys) and set(keys) == expected_summary
    if (root/"masks").exists():
        assert len(list((root/"masks").glob("sequence_*.npz"))) == n
    else:
        assert "args" not in summary, "Collected run is missing its packed masks"
    hist_keys = set()
    hist_totals = defaultdict(float)
    for row in csv.DictReader((root/"frequency_histograms.csv").open()):
        layer = "all" if row["layer"] == "all" else int(row["layer"])
        w, count = int(row["window_size"]), int(row["activation_count"])
        key=(layer,w,count)
        assert key not in hist_keys
        hist_keys.add(key)
        hist_totals[(layer,w)] += float(row["fraction"])
        assert math.isclose(float(row["fraction"]),int(row["neuron_window_count"])/int(row["total_neuron_windows"]),abs_tol=1e-15)
    assert hist_keys == {(layer,w,count) for layer,w in expected_summary for count in range(w+1)}
    assert all(abs(value-1)<1e-12 for value in hist_totals.values())
    identity_keys, persistent, frequent = set(), 0, 0
    for row in csv.DictReader((root/"neuron_identity_frequency.csv").open()):
        key = (int(row["layer"]),int(row["neuron_id"]))
        assert 0<=key[0]<layers and 0<=key[1]<neurons and key not in identity_keys
        identity_keys.add(key)
        mean,low,high = (float(row[k]) for k in ["mean_frequency","min_sequence_frequency","max_sequence_frequency"])
        always,hot = (float(row[k]) for k in ["fraction_sequences_always_on","fraction_sequences_high_frequency"])
        assert 0<=low<=mean<=high<=1 and 0<=always<=hot<=1
        persistent += always == 1
        frequent += hot >= .8
    assert len(identity_keys) == layers*neurons
    identities = next(row for row in summary["neuron_identity_results"] if row["layer"]=="all")
    assert math.isclose(identities["always_in_every_sequence_fraction"],persistent/(layers*neurons),abs_tol=1e-15)
    assert math.isclose(identities["high_in_at_least_80pct_sequences_fraction"],frequent/(layers*neurons),abs_tol=1e-15)
    if reference_dir is not None:
        assert reference_checks == n*layers
    return dict(validated_sequences=n, sequence_layer_window_rows=len(seen), legacy_reference_rows=reference_checks,
                persistent_across_all_sequences=persistent, high_frequency_in_80pct_sequences=frequent)


def plots(root: Path) -> None:
    summary = json.loads((root / "summary.json").read_text())
    rows = sorted([r for r in summary["results"] if r["layer"] == "all"], key=lambda r:r["window_size"])
    def begin(w,h,title):
        return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<style>text{font-family:sans-serif;fill:#26364a}</style>',
                f'<text x="30" y="32" font-size="22">{html.escape(title)}</text>']
    def text(svg,x,y,label,size=13,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{html.escape(str(label))}</text>')
    def lines(svg,x,y,w,h,title,series,upper):
        text(svg,x,y-25,title,17)
        for i in range(5):
            value=upper*i/4;yy=y+h*(1-i/4)
            svg.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="#e0e5e8"/>')
            text(svg,x-8,yy+4,f'{value:.2%}',12,"end")
        for i,row in enumerate(rows):
            xx=x+w*i/max(1,len(rows)-1)
            text(svg,xx,y+h+22,row['window_size'],12,"middle")
        for name,color,label in series:
            coords=[(x+w*i/max(1,len(rows)-1),y+h*(1-r[name]/upper)) for i,r in enumerate(rows) if r[name] is not None]
            pts=' '.join(f'{a:.2f},{b:.2f}' for a,b in coords)
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for a,b in coords:svg.append(f'<circle cx="{a}" cy="{b}" r="3" fill="{color}"/>')
        for i,(_,color,label) in enumerate(series):
            yy=y+h+52+i*22
            svg.append(f'<line x1="{x}" y1="{yy}" x2="{x+24}" y2="{yy}" stroke="{color}" stroke-width="3"/>')
            text(svg,x+32,yy+5,label,13)
    svg=begin(1150,500,f"Positive activation frequency | {summary.get('model_name','replay')} | {summary['completed_sequences']} sequences")
    text(svg,30,57,"Window length W (categorical spacing); rates are equal-sequence/all-layer means. Hot coverage is retrospective, not an online hit rate.")
    upper=max(r['mostly_on_rate'] for r in rows)*1.1 or .01
    lines(svg,80,115,280,230,"Persistent / high-frequency population",[("always_on_rate","#176c9a","Every step (100%)"),("mostly_on_rate","#b06623","At least 80% of steps")],upper)
    lines(svg,450,115,280,230,"Population used within the window",[("unique_selected_fraction","#2c8255","At least once"),("never_on_rate","#7f8792","Never activated")],1.)
    lines(svg,820,115,280,230,"Oracle hot-set event coverage",[("hot_1pct_coverage","#176c9a","Top 1% of neurons"),("hot_5pct_coverage","#b06623","Top 5% of neurons"),("hot_10pct_coverage","#2c8255","Top 10% of neurons")],1.)
    svg.append('</svg>');(root/'frequency_overview.svg').write_text('\n'.join(svg)+'\n')
    histogram=defaultdict(list)
    for row in csv.DictReader((root/'frequency_histograms.csv').open()):
        if row['layer']=='all':histogram[int(row['window_size'])].append(row)
    svg=begin(1150,900,"Activation-frequency distributions (all layers)")
    text(svg,30,57,"Each bar: neuron/window fraction with exactly k activations. Log axis floor 0.001%; CSV retains every bin.")
    for panel,wsize in enumerate(sorted(histogram)):
        x=85+(panel%2)*565;y=115+(panel//2)*260;w=450;h=175
        text(svg,x,y-18,f'Window W={wsize}',17)
        for power in range(6):
            yy=y+h*power/5
            svg.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="#e0e5e8"/>')
            text(svg,x-8,yy+4,f'{100*10**(-power):g}%',12,'end')
        bars=sorted(histogram[wsize],key=lambda r:int(r['activation_count']))
        step=w/len(bars)
        for i,row in enumerate(bars):
            value=float(row['fraction'])
            if value<=0:continue
            height=h*max(0.,(math.log10(value)+5)/5)
            svg.append(f'<rect x="{x+i*step+step*.08}" y="{y+h-height}" width="{step*.84}" height="{height}" fill="#286e85"/>')
        for i in sorted({0,wsize//2,wsize}):
            text(svg,x+(i+.5)*step,y+h+20,f'{i}/{wsize}',12,'middle')
        text(svg,x+w/2,y+h+43,'Activation count / window length',12,'middle')
    svg.append('</svg>');(root/'frequency_distributions.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--reference-dir',type=Path,default=None,help='Prior selection-comparison run for exact full-window positive-only regression')
    args=parser.parse_args()
    print(json.dumps(validate_run(args.run_dir,args.reference_dir)))
    plots(args.run_dir)
    with (args.run_dir/'neuron_identity_frequency.csv').open() as stream:
        reader=csv.DictReader(stream)
        fields=reader.fieldnames
        persistent,frequent=[],[]
        for row in reader:
            if float(row['fraction_sequences_always_on'])==1:
                persistent.append(row)
            if float(row['fraction_sequences_high_frequency'])>=.8:
                frequent.append(row)
    for name,rows in [('persistent_neurons.csv',persistent),('frequent_neurons.csv',frequent)]:
        rows.sort(key=lambda r:(-float(r['mean_frequency']),int(r['layer']),int(r['neuron_id'])))
        with (args.run_dir/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
