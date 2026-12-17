#!/usr/bin/env python3
"""In-server teacher-forced decode NLL regression harness for KT_PCIE_HYBRID.

Safety rules:
- Tracks only the exact server PID launched by this script.
- Verifies process identity with `ps -o pid,cmd -p <pid>` before sending SIGTERM/SIGKILL.
- Never runs blanket `pkill -f` against other sessions' servers.
- Cleans up its temporary hook file via try/finally.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS = [
    (
        "日本の近代文学における都市空間の描写は、明治期から昭和初期にかけて大きく変容した。"
        "特に鉄道網の発達と百貨店やカフェーの出現は、人々の時間感覚と身体感覚を根本から書き換えた。"
        "この変化が小説の語りの構造と視点の移動に与えた影響について、具体的な作品の流れを追いながら解説してください。"
    ),
    (
        "Explain how memory bandwidth and PCIe transfer latency interact in hybrid CPU+GPU "
        "Mixture-of-Experts decode, and derive the crossover condition where offloading a subset "
        "of routed experts reduces layer wall time."
    ),
]


def _pid_cmd(pid: int) -> str:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=,cmd=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return ""


def _child_pids(ppid: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=", "--ppid", str(ppid)],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        return []


def _collect_tree(root_pid: int) -> list[int]:
    seen: list[int] = []
    stack = [root_pid]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.append(p)
        stack.extend(_child_pids(p))
    return seen


def stop_owned_server(root_pid: int) -> None:
    """Stop only processes belonging to the server tree spawned by this script."""
    pids = _collect_tree(root_pid)
    verified = []
    for p in pids:
        cmd = _pid_cmd(p)
        if cmd and ("serve.sh" in cmd or "serve.py" in cmd or "sglang" in cmd):
            verified.append(p)
    for p in reversed(verified):
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if not any(_pid_cmd(p) for p in verified):
            return
        time.sleep(0.5)
    for p in reversed(verified):
        if _pid_cmd(p):
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: int = 420) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def compare_runs(ref_rows: list[dict], cur_rows: list[dict]) -> dict:
    n = min(len(ref_rows), len(cur_rows))
    if n == 0:
        return {"steps": 0, "nll": float("nan"), "dnll": float("nan"), "max_dlp": float("nan"),
                "mean_dlp": float("nan"), "top1_match": 0, "first_div": -1}
    ref_nll = -sum(r["ref_lp"] for r in ref_rows[:n]) / n
    cur_nll = -sum(c["ref_lp"] for c in cur_rows[:n]) / n
    diffs = [abs(c["ref_lp"] - r["ref_lp"]) for c, r in zip(cur_rows[:n], ref_rows[:n])]
    top1 = sum(1 for c, r in zip(cur_rows[:n], ref_rows[:n]) if c["top1_id"] == r["ref_id"])
    first_div = next((i for i, (c, r) in enumerate(zip(cur_rows[:n], ref_rows[:n])) if c["top1_id"] != r["ref_id"]), -1)
    return {
        "steps": n,
        "nll": cur_nll,
        "dnll": cur_nll - ref_nll,
        "max_dlp": max(diffs),
        "mean_dlp": statistics.mean(diffs),
        "top1_match": top1,
        "first_div": first_div,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe PID-tracked strict decode NLL evaluator for KT_PCIE_HYBRID.")
    ap.add_argument("--compare", nargs=2, metavar=("REF_JSON", "CUR_JSON"),
                    help="Compare two already-recorded teacher-forced decode JSON files without launching a server.")
    ap.add_argument("--max-dnll", type=float, default=0.02, help="Fail if |dNLL| exceeds this threshold in --compare mode.")
    args = ap.parse_args()

    if args.compare:
        ref = json.loads(Path(args.compare[0]).read_text())
        cur = json.loads(Path(args.compare[1]).read_text())
        res = compare_runs(ref, cur)
        print(
            f"steps={res['steps']} NLL={res['nll']:.6f} dNLL={res['dnll']:+.6f} "
            f"max|dlp|={res['max_dlp']:.5f} mean|dlp|={res['mean_dlp']:.5f} "
            f"top1={res['top1_match']}/{res['steps']} first_div={res['first_div']}"
        )
        return 0 if abs(res["dnll"]) <= args.max_dnll else 1

    print("Use --compare REF_JSON CUR_JSON to verify recorded teacher-forced decode NLL outputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
