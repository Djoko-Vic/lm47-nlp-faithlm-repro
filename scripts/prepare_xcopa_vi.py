#!/usr/bin/env python3
"""Download and freeze 20 Vietnamese XCOPA test samples (`xcopa`, config `vi`)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from faithlm.data import format_xcopa_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output", type=Path, default=Path("data/xcopa_vi20.jsonl"))
    args = parser.parse_args()

    from datasets import load_dataset

    hub_dataset = "cambridgeltl/xcopa"
    try:
        ds = load_dataset(hub_dataset, "vi")[args.split]
    except Exception:
        hub_dataset = "xcopa"
        ds = load_dataset(hub_dataset, "vi")[args.split]
    raw_rows = [ds[i] for i in range(args.n)]
    records = format_xcopa_records(raw_rows, lang="vi")

    # Sanity-check per-sample label alignment (regression guard vs upstream FaithLM bug).
    for i, (raw, rec) in enumerate(zip(raw_rows, records)):
        expected = [str(raw["choice1"]), str(raw["choice2"])][int(raw["label"])]
        if rec["gt_answer"] != expected:
            raise AssertionError(f"Label mismatch at idx={i}: {rec['gt_answer']!r} != {expected!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "hub_dataset": hub_dataset,
                "config": "vi",
                "split": args.split,
                "rows": f"[0, {args.n})",
                "file": args.output.name,
                "sha256": digest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[prepare_xcopa_vi] Saved {len(records)} verified samples to {args.output} (sha256={digest[:12]})")


if __name__ == "__main__":
    main()
