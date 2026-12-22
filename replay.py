"""Recompute the six comparisons offline with only the Python standard library."""
from pathlib import Path
from collections import Counter
from statistics import median
import argparse
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
import engine
import report
from protocol import LOCK, digest, ROOT as CODE
from report import check


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(ROOT in path.parents and path.is_file(), "Missing input: " + name)
        check(digest(path.read_bytes()) == expected, "Changed input: " + name)


def load(folder, reference=True):
    meta = json.loads((folder / "manifest.json").read_bytes())
    check(meta["mode"] == "gpu" and meta["levels"] == [0, 4, 8], "Need a complete 0/4/8 GPU run")
    check(meta["threads"] == 8 and meta["hardware"]["vram_class_gb"] == 24, "Wrong platform settings")
    if reference:
        check("RTX 4090" in meta["hardware"]["gpu"], "Wrong GPU")
        for name in ["engine.py", "protocol.py", "report.py", "meter.py", "simulator.py"]:
            check(digest((CODE / name).read_bytes()) == meta["source"][name], "Source changed: " + name)
        check(meta["build"]["llama_commit"] == LOCK["llama_cpp"]["commit"], "Server commit mismatch")
        check(meta["build"]["quant_commit"] == LOCK["q4"]["rev"], "Weights revision mismatch")
        exc = json.loads((folder / "excluded.json").read_bytes())
        check(exc["status"] == "interrupted" and exc["included_measurements"] == 0, "Excluded run")
    groups = [g for g in meta["groups"] if not g["pilot"]]
    check([g["name"] for g in groups] == list("ABC"), "Expected only the three manual splits")
    buffers = {}
    for g in groups:
        name = g["name"]
        flags = list(g["flags"])
        flags[flags.index("--port") + 1] = "PORT"
        check(flags == engine.flags("gpu", "PORT", "unused", 8, g["n"], "off")[2:], "Flags changed")
        log = (folder / (name + ".log")).read_text(encoding="utf-8")
        actual = engine.log_buffers(log)
        check(actual == g["buffers_mib"], "Buffer mismatch")
        buffers[name] = actual["CUDA0"]
        if reference:
            check("offloaded 42/42 layers to GPU" in log, "Missing placement line")
    rows = report.read_rows(folder / "samples.jsonl")
    traces = report.read_rows(folder / "trace.jsonl")
    if reference:
        check(Counter(r["phase"] for r in rows) == dict(measure=30, warm=6, probe=6, **{"probe-warm":6}),
              "Unexpected number of calibration, warm-up or measured rows")
    kept = report.audit(folder, meta, rows, traces)
    check(len(kept) == 30 and all(not r["warnings"] for r in kept), "Expected 30 clean measurements")
    return kept, buffers


def compare(kept, buffers, ttft_ms, free_mib):
    """Apply both limits to the same request before counting successes."""
    if not (math.isfinite(ttft_ms) and ttft_ms > 0 and math.isfinite(free_mib) and free_mib >= 0):
        raise ValueError("Use a finite positive latency and nonnegative free-memory floor")
    result = []
    for length in (512, 4096):
        for name, cpu in zip("ABC", (0, 4, 8)):
            rows = [r for r in kept if r["length"] == length and r["group"] == name]
            check(sorted(r["repeat"] for r in rows) == [1, 2, 3, 4, 5], "Wrong sample set")
            def stat(fn, k):
                return round(fn(r[k] for r in rows), 4)
            result.append(dict(
                input_tokens=length, cpu_expert_layers=cpu, n=len(rows),
                first_ms=stat(median, "ttft_ms"), first_min_ms=stat(min, "ttft_ms"),
                first_max_ms=stat(max, "ttft_ms"), total_ms=stat(median, "elapsed_ms"),
                total_min_ms=stat(min, "elapsed_ms"), total_max_ms=stat(max, "elapsed_ms"),
                after_first_ms=round(median(r["elapsed_ms"] - r["ttft_ms"] for r in rows), 4),
                prompt_ms=stat(median, "prompt_ms"), decode_tps=stat(median, "decode_tps"),
                model_mib=buffers[name], min_free_mib=stat(min, "vram_free_mib_min"),
                median_free_floor_mib=stat(median, "vram_free_mib_min"),
                deadline_ms=ttft_ms, reserve_mib=free_mib,
                pass_both=sum(r["ttft_ms"] <= ttft_ms and r["vram_free_mib_min"] >= free_mib for r in rows),
                output_variants=len({r["output_sha"] for r in rows})))
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ttft-ms", type=float, default=1000.0)
    p.add_argument("--free-mib", type=float, default=2048.0)
    p.add_argument("--run", type=Path, help="A separate complete local 0/4/8 run")
    p.add_argument("--out", type=Path, help="Create a NEW directory for CSV and SVG results")
    args = p.parse_args()
    if args.run is None:
        verify_files()
    kept, buffers = load(args.run or (ROOT / "data"), reference=args.run is None)
    results = compare(kept, buffers, args.ttft_ms, args.free_mib)
    print("Source:", "bundled RTX 4090 data" if args.run is None else "independent local run")
    print(f"30 requests. Both limits: first text <= {args.ttft_ms:g} ms, free VRAM >= {args.free_mib:g} MiB")
    print("Input  CPU layers  First ms  Total ms  Decode tok/s  Pass")
    for r in results:
        print(f"{r['input_tokens']:5} {r['cpu_expert_layers']:11} {r['first_ms']:9.2f} "
              f"{r['total_ms']:9.2f} {r['decode_tps']:13.2f} {r['pass_both']:3}/5")
    a, c = results[3], results[5]
    print(f"4K, 0 to 8: first text {c['first_ms']/a['first_ms']:.2f}x, "
          f"decode {100*(c['decode_tps']/a['decode_tps']-1):+.1f}%, "
          f"GPU model buffer {(c['model_mib']-a['model_mib'])/1024:+.2f} GiB")
    if args.out is not None:
        from figure import draw
        args.out.mkdir(parents=True, exist_ok=False)
        write_csv(args.out / "summary.csv", results)
        write_csv(args.out / "measurements.csv", kept)
        device = json.loads(((args.run or ROOT / "data") / "manifest.json").read_bytes())["hardware"]["gpu"]
        draw(results, args.out / "first-text.svg", device)


if __name__ == "__main__":
    main()
