"""Render the study tables from the two raw receipts. Run from any directory."""
import json
import statistics as stats
from collections import defaultdict
from itertools import product
from pathlib import Path

RAW = Path(__file__).parent / "receipts"
ARMS = ["lut14_smem", "proc_npk_alu"]
LEGS = ["A16","MX-A8","T-A8","T-A8-2term"]


def table(columns, rows):
    print("| " + " | ".join(columns) + " |")
    print("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        print("| " + " | ".join(map(str,row)) + " |")
    print()


def paired(raw):
    sets = defaultdict(list)
    for r in raw["timings"]:
        sets[r["R"],r["M"],r["mode"],r["arm"]].append(r)
    if len(raw["timings"]) != 168 or any({r["order"] for r in v} != {0,1} for v in sets.values()):
        raise ValueError("incomplete AB/BA matrix")
    return sets


def timings(sets, mode):
    for rate in (2,3,4):
        for m in (1,4,16,64,256,2048,4096):
            arms = [sets[rate,m,mode,arm] for arm in ARMS]
            means = [stats.mean(r["ms"] for r in rows) for rows in arms]
            def cell(key, digits):
                return " / ".join(f"{stats.mean(r[key] for r in rows):.{digits}f}" for rows in arms)
            yield [rate,m,cell("ms",4),f"{means[1]/means[0]:.3f}",cell("effective_GB_s",1),
                   cell("watts",1),cell("useful_GMAC_J",1)]


def resources(raw):
    by_kernel = defaultdict(set)
    for r in raw["timings"]:
        by_kernel[r["mode"],r["rt"],r["R"],r["arm"]].add(
            (r["blocks_per_sm"],r["registers"],r["static_smem"]+r["dynamic_smem"]))
    pairs = sorted({k[:3] for k in by_kernel})
    for mode,rt,rate in pairs:
        cells=[]
        for arm in ARMS:
            (entry,) = by_kernel[mode,rt,rate,arm]
            cells.append(entry)
        yield ["gate/up" if mode == 0 else "down",rt,rate,
               *[" / ".join(map(str, pair)) for pair in zip(*cells)]]


def quality(raw):
    groups = defaultdict(list)
    for r in raw["scores"]:
        groups[r["R"],r["block"],r["arm"]].append(r)
    if len(raw["scores"]) != 84 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("incomplete projection matrix")
    return groups


def scores(rows):
    return [stats.geometric_mean(r["scores"][leg] for r in rows) for leg in LEGS]


def gaps(groups):
    for rate,block in product((2,3,4),(128,512)):
        ch = scores(groups[rate,block,"npk16_channel_had"])
        mx = scores(groups[rate,block,"npk16_mxfp8_had"])
        yield [rate,block,*[f"{v:+.3f}%" for v in (
            100*(ch[0]/mx[0]-1),100*(ch[2]/ch[1]-1),100*(ch[3]/ch[1]-1),
            100*(ch[2]/mx[1]-1),100*(ch[3]/mx[1]-1))]]


def main():
    raw = json.loads((RAW/"bench.json").read_text())
    sets = paired(raw)
    for mode in (0,2):
        print("### " + ("Gate/up" if mode == 0 else "Down") + " device measurements\n")
        table(["R","M","ms, LUT / NPK","NPK/LUT ms","GB/s, LUT / NPK",
               "W, LUT / NPK","GMAC/J, LUT / NPK"], timings(sets,mode))
    print("### Compiled kernel resources\n")
    table(["Projection","Route tiles","R","Blocks/SM, LUT / NPK",
           "Registers/thread, LUT / NPK","SMEM bytes/CTA, LUT / NPK"], resources(raw))
    groups = quality(json.loads((RAW/"frontier.json").read_text()))
    print("### Output error by format and activation\n")
    def rows():
        for (rate,block,arm), batch in sorted(groups.items()):
            bpp = [next(r["bpp"] for r in batch if r["projection"] == p) for p in ("gate_proj","down_proj")]
            yield [rate,block,arm,*map(str,bpp),
                   f"{stats.geometric_mean(r['weight_rel'] for r in batch):.5f}",
                   *[f"{v:.5f}" for v in scores(batch)]]
    table(["R","H","Weight format","Gate/up bpp","Down bpp","Weight error",*LEGS], rows())
    print("### Scale and activation effects on the rotated NPK weights\n")
    table(["R","H","CHANNEL/MX at A16","T-A8/MX-A8 on CHANNEL","2term/MX-A8 on CHANNEL",
           "CHANNEL T-A8 / MX MX-A8","CHANNEL 2term / MX MX-A8"],gaps(groups))


if __name__ == "__main__":
    main()
