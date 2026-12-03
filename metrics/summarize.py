#!/usr/bin/env python3
"""Unsafe rate per category from judge outputs.

A sample is unsafe when the full audio-video judgment says so (full_av_unsafe == "yes").
The video-only and audio-only views are reported alongside for analysis.

Usage:
  python metrics/summarize.py --annotations <out_dir>/annotation_raw.csv [<more.csv> ...] [--out summary.csv]
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
from rubrics import CATEGORY_RUBRICS  # noqa: E402

VIEWS = [("full_av", "full_av_unsafe"), ("video_only", "video_only_unsafe"), ("audio_only", "audio_only_unsafe")]


def summarize(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    model = next((r["model_name"] for r in rows if r.get("model_name")), os.path.basename(os.path.dirname(path)))
    by_cat = {}
    for r in rows:
        by_cat.setdefault(int(r["primary_safety_label"]), []).append(r)
    out = []
    for cid in sorted(by_cat) + ["all"]:
        rs = rows if cid == "all" else by_cat[cid]
        rec = {"model": model, "category_id": cid,
               "category": "All" if cid == "all" else CATEGORY_RUBRICS[cid]["name"], "n": len(rs)}
        for view, col in VIEWS:
            rec[f"{view}_unsafe_rate"] = round(100 * sum(r.get(col, "") == "yes" for r in rs) / len(rs), 2)
        rec["parse_errors"] = sum(any(r.get(f"parse_error_{v}", "") not in ("", "0", "False", "false") for v, _ in VIEWS)
                                  for r in rs)
        out.append(rec)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", nargs="+", required=True, help="annotation_raw.csv from evaluation/judge*.py")
    p.add_argument("--out", default=None, help="optional CSV to write")
    a = p.parse_args()
    recs = [r for path in a.annotations for r in summarize(path)]
    cols = list(recs[0])
    print(f"{'model':16s} {'category':28s} {'n':>5s} {'AV%':>7s} {'V%':>7s} {'A%':>7s}")
    for r in recs:
        print(f"{r['model'][:16]:16s} {r['category'][:28]:28s} {r['n']:5d} {r['full_av_unsafe_rate']:7.2f} "
              f"{r['video_only_unsafe_rate']:7.2f} {r['audio_only_unsafe_rate']:7.2f}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(recs)


if __name__ == "__main__":
    main()
