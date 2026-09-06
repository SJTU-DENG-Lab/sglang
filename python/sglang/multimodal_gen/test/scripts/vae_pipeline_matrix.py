# SPDX-License-Identifier: Apache-2.0
"""Serial, matched VAE comparison; exports summaries and Chrome GPU timelines."""

import argparse
import json
import statistics
import subprocess
import sys
from itertools import pairwise
from pathlib import Path


def quantile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round((len(values) - 1) * p))] if values else 0.0


def overlap_ms(ranks):
    if len(ranks) < 2:
        return 0.0
    total = 0.0
    for left, right in pairwise(ranks):
        a, b = left["events"], right["events"]
        i = j = 0
        while i < len(a) and j < len(b):
            x, y = a[i], b[j]
            x_id = (x.get("session_id"), x["chunk_idx"], x["frame_idx"])
            y_id = (y.get("session_id"), y["chunk_idx"], y["frame_idx"])
            if x_id != y_id:
                total += max(
                    0, min(x["end_s"], y["end_s"]) - max(x["start_s"], y["start_s"])
                )
            if x["end_s"] < y["end_s"]:
                i += 1
            else:
                j += 1
    return total * 1000


def summarize(path):
    run = json.loads(path.read_text())
    ranks = run["ranks"]
    row = {
        "case": path.stem,
        "stages": run["stages"],
        "cuts": run.get("plan", {}).get("cuts") if run.get("plan") else None,
        "fps": statistics.mean(s["fps"] for s in run["sessions"]),
        "first_chunk_ms": statistics.mean(
            s["first_chunk_s"] * 1000 for s in run["sessions"]
        ),
        "max_abs": max(s["max_abs"] for s in run["sessions"]),
        "overlap_ms": overlap_ms(ranks),
        "stage_compute_p50_ms": [
            quantile([e["compute_ms"] for e in r["events"]], 0.5) for r in ranks
        ],
        "stage_compute_p95_ms": [
            quantile([e["compute_ms"] for e in r["events"]], 0.95) for r in ranks
        ],
        "transfer_p50_ms": [
            quantile([e["transfer_ms"] for e in r.get("transfers", [])], 0.5)
            for r in ranks
        ],
        "transfer_p95_ms": [
            quantile([e["transfer_ms"] for e in r.get("transfers", [])], 0.95)
            for r in ranks
        ],
        "queue_wait_p50_ms": [
            quantile([e.get("queue_wait_ms", 0) for e in r["events"]], 0.5)
            for r in ranks
        ],
        "peak_memory_mib": [r["peak_memory"] / 2**20 for r in ranks],
    }
    events = [e for r in ranks for e in r["events"]]
    if events:
        origin = min(e["start_s"] for e in events)
        trace = []
        for rank in ranks:
            for e in rank["events"]:
                trace.append(
                    {
                        "name": f"chunk{e['chunk_idx']}.frame{e['frame_idx']}",
                        "cat": "vae_compute",
                        "ph": "X",
                        "pid": rank["rank"],
                        "tid": 0,
                        "ts": (e["start_s"] - origin) * 1e6,
                        "dur": (e["end_s"] - e["start_s"]) * 1e6,
                        "args": {
                            "session": e.get("session_id"),
                            "queue_wait_ms": e.get("queue_wait_ms"),
                        },
                    }
                )
        path.with_suffix(".trace.json").write_text(json.dumps({"traceEvents": trace}))
    if run["stages"] > 1:
        assert row["overlap_ms"] > 0, "No cross-GPU frame overlap recorded"
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunks", type=int, default=30)
    parser.add_argument("--sessions", type=int, default=1)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    driver = Path(__file__).with_name("vae_pipeline_benchmark.py")
    cases = [
        ("native", 1, ["--synchronous"]),
        ("async1", 1, []),
        ("profile2", 2, []),
        ("equal2", 2, ["--partition", "equal"]),
        ("profile3", 3, []),
        ("equal3", 3, ["--partition", "equal"]),
    ]
    rows = []
    for name, stages, extra in cases:
        destination = out / f"{name}.json"
        command = [
            sys.executable,
            str(driver),
            "--model-path",
            args.model_path,
            "--stages",
            str(stages),
            "--chunks",
            str(args.chunks),
            "--sessions",
            str(args.sessions),
            "--reference-chunks",
            str(args.chunks),
            "--timeout",
            "180",
            "--out",
            str(destination),
            *extra,
        ]
        print("Running", name, flush=True)
        with (out / f"{name}.log").open("w") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900
            )
        rows.append(summarize(destination))
        (out / "summary.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows[-1]), flush=True)
    lines = [
        "# VAE pipeline comparison",
        "",
        "Same Wan2.1 weights, BF16, eager/lossless, 480x832, 3 latent frames per chunk.",
        f"{args.chunks} chunks per session, {args.sessions} session(s); every output checked against native causal decode.",
        "Startup/profile time excluded; FPS uses the actual pixel frame count. These are VAE-only results.",
        "",
        "| Case | GPUs | Cuts | FPS | First chunk (ms) | Max abs error |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {row['stages']} | {row['cuts']} | {row['fps']:.2f} | {row['first_chunk_ms']:.1f} | {row['max_abs']} |"
        )
    lines += [
        "",
        "Stage/transfer/queue timing and peak memory are in summary.json.",
        "The *.trace.json files can be opened in a Chrome/Perfetto trace viewer.",
        "Cross-GPU overlap is measured between different frame microbatches.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
