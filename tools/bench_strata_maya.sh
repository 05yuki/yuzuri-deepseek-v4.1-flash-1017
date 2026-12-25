#!/usr/bin/env bash
# End-to-end 7-domain comparison benchmark harness for:
#   - Yuzuri (IQ1_S and Maya-XS, pure autoregressive top-6, 1M ctx, zero manual cache flags)
#   - Strata (strata-dsv41, IQ1_S, untouched defaults: DSpark-3 ON)
#   - Project Maya (maya-ds4, Maya-XS, untouched defaults: DSpark ON)
#
# Topologies covered per engine:
#   - 2GPU / 512G (full host)
#   - 1GPU / 1-socket 128G (systemd-run MemoryMax=128G + numactl -N 0 -m 0)
#   - 1GPU / 1-socket 64G  (systemd-run MemoryMax=64G  + numactl -N 0 -m 0)
#
# Usage:
#   ./tools/bench_strata_maya.sh --list
#   ./tools/bench_strata_maya.sh --dry-run
#   ./tools/bench_strata_maya.sh yuzuri-iq1s-64g yuzuri-maya-64g
#   ./tools/bench_strata_maya.sh                     # run all 12 targets
#
# Environment variables (override to match your host layout):
#   REPO_ROOT     Path to yuzuri-deepseek-v4.1-flash-1017 checkout (default: script parent)
#   YUZURI_DIR    Path to yuzuri checkout containing tools/serve.py (default: $REPO_ROOT/third_party/yuzuri)
#   YUZURI_VENV   Path to Python venv (default: $REPO_ROOT/.venv)
#   TOK_DIR       Tokenizer directory for native --serve engines (default: $IQ1S_CFG)
#   IQ1S_GGUF     Directory of DeepSeek-V4.1-Flash-1214 IQ1_S GGUF checkpoint
#   IQ1S_CFG      Config directory for IQ1_S (default: $REPO_ROOT/state/gguf-IQ1_S-Engram-IQ4_NL/config)
#   IQ1S_ENGRAM   Engram directory for IQ1_S (default: $REPO_ROOT/state/gguf-IQ1_S-Engram-IQ4_NL/engram)
#   MAYA_GGUF     Directory of Maya-XS GGUF checkpoint (expects $MAYA_GGUF/maya-ds4 pack for maya-ds4)
#   MAYA_CFG      Config directory for Maya-XS (default: $REPO_ROOT/state/gguf-Maya-XS/config)
#   MAYA_ENGRAM   Engram directory for Maya-XS (default: $REPO_ROOT/state/gguf-Maya-XS/engram)
#   STRATA_BIN    Path to strata-dsv41 binary
#   MAYA_BIN      Path to maya-ds4 binary
#   PORT          HTTP server port for Yuzuri (default: 8089)
#   OUT_DIR       Output directory (default: $REPO_ROOT/runs/strata-maya-YYYYMMDD-HHMMSS)
#   BOOT_TIMEOUT  Server readiness timeout in seconds (default: 900)
#   NUMA_NODE     NUMA node for 1-socket runs (default: 0)
#   GPU_1SOCKET   CUDA_VISIBLE_DEVICES / --gpus for 1-GPU runs (default: 0)
#   GPUS_2GPU     --gpus for 2-GPU runs (default: 0,1)
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
YUZURI_DIR="${YUZURI_DIR:-$REPO_ROOT/third_party/yuzuri}"
YUZURI_VENV="${YUZURI_VENV:-$REPO_ROOT/.venv}"
PY="${PY:-$YUZURI_VENV/bin/python}"
BENCH_PY="${BENCH_PY:-$REPO_ROOT/tools/bench.py}"

IQ1S_GGUF="${IQ1S_GGUF:-}"
IQ1S_CFG="${IQ1S_CFG:-$REPO_ROOT/state/gguf-IQ1_S-Engram-IQ4_NL/config}"
IQ1S_ENGRAM="${IQ1S_ENGRAM:-$REPO_ROOT/state/gguf-IQ1_S-Engram-IQ4_NL/engram}"

MAYA_GGUF="${MAYA_GGUF:-}"
MAYA_CFG="${MAYA_CFG:-$REPO_ROOT/state/gguf-Maya-XS/config}"
MAYA_ENGRAM="${MAYA_ENGRAM:-$REPO_ROOT/state/gguf-Maya-XS/engram}"
TOK_DIR="${TOK_DIR:-$IQ1S_CFG}"

STRATA_BIN="${STRATA_BIN:-strata-dsv41}"
MAYA_BIN="${MAYA_BIN:-maya-ds4}"

PORT="${PORT:-8089}"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-900}"
NUMA_NODE="${NUMA_NODE:-0}"
GPU_1SOCKET="${GPU_1SOCKET:-0}"
GPUS_2GPU="${GPUS_2GPU:-0,1}"
PASS_TAG="${PASS_TAG:-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/strata-maya-$PASS_TAG}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/yuzuri-serve}"

ALL_TARGETS=(
  yuzuri-iq1s-2gpu
  yuzuri-iq1s-128g
  yuzuri-iq1s-64g
  yuzuri-maya-2gpu
  yuzuri-maya-128g
  yuzuri-maya-64g
  strata-2gpu
  strata-128g
  strata-64g
  maya-2gpu
  maya-128g
  maya-64g
)

DRY_RUN=0
TARGETS=()
for arg in "$@"; do
  case "$arg" in
    --list)
      printf '%s\n' "${ALL_TARGETS[@]}"
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      sed -n '2,37p' "$0"
      exit 0
      ;;
    *)
      TARGETS+=("$arg")
      ;;
  esac
done
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("${ALL_TARGETS[@]}")
fi

ACTIVE_PID=""
cleanup_server() {
  if [[ -n "$ACTIVE_PID" ]]; then
    kill -TERM "$ACTIVE_PID" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$ACTIVE_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$ACTIVE_PID" 2>/dev/null || true
    ACTIVE_PID=""
  fi
}
trap cleanup_server EXIT INT TERM

wait_gpu_idle() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  for _ in $(seq 1 30); do
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{if($1>max)max=$1} END{print max+0}')
    if [[ "${used:-0}" -lt 1024 ]]; then
      return 0
    fi
    sleep 2
  done
}

wait_ready() {
  local pid="$1" log_glob="$2"
  local polls=$((BOOT_TIMEOUT / 2))
  for _ in $(seq 1 "$polls"); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] server pid=$pid exited before ready" >&2
      tail -n 30 $log_glob 2>/dev/null >&2 || true
      return 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] server timed out after ${BOOT_TIMEOUT}s" >&2
  return 1
}

run_in_scope() {
  local mem_max="$1"; shift
  if [[ -n "$mem_max" ]]; then
    systemd-run --user --scope -p "MemoryMax=$mem_max" -- numactl -N "$NUMA_NODE" -m "$NUMA_NODE" "$@"
  else
    "$@"
  fi
}

run_yuzuri_target() {
  local name="$1" gguf="$2" cfg="$3" engram="$4" tp="$5" mem_max="$6"
  if [[ -z "$gguf" || ! -d "$gguf" ]]; then
    echo "[SKIP] $name: checkpoint directory not set or missing ($gguf)"
    return 0
  fi
  local tdir="$OUT_DIR/$name"
  mkdir -p "$tdir/logs"
  local cuda_env=()
  if [[ "$tp" == "1" ]]; then
    cuda_env=(env "CUDA_VISIBLE_DEVICES=$GPU_1SOCKET")
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] $name | Yuzuri tp=$tp mem=${mem_max:-full} gguf=$gguf"
    return 0
  fi
  echo "=== START $name (Yuzuri tp=$tp mem=${mem_max:-full}) ==="
  wait_gpu_idle
  (
    export KT_PREFILL_PLAN_DEBUG=0
    export SGLANG_DSV41_ENGRAM_PREFETCH_ROWS=1
    export SGLANG_DSV4_KV_LAYOUT=v41
    export SGLANG_MXFP4_MOE_FP32=1
    export SGLANG_DSV4_WO_A_FP8_NATIVE=0
    export SGLANG_OPT_FUSE_WQA_WKV=0
    export DSV41_ENGRAM_DIR="$engram"
    export DSV41_ENGRAM_BASE="$gguf"
    export DSV41_CACHE_GIB=1
    export DSV41_ENGRAM_MODE=nvme
    export PYTHONPATH="$REPO_ROOT/third_party/sglang/python:$REPO_ROOT/engram-adapter:${PYTHONPATH:-}"
    cd "$YUZURI_DIR"
    run_in_scope "$mem_max" "${cuda_env[@]}" \
      "$PY" tools/serve.py \
        --config-dir "$cfg" --gguf "$gguf" --served-model-name "$name" \
        --tp "$tp" --host-extra-gb 2 --table-in-file \
        --port "$PORT" --profile auto --package --venv "$YUZURI_VENV" \
        --log-dir "$tdir/logs" --cache-dir "$CACHE_DIR" --background \
      > "$tdir/serve.txt" 2>&1
  )
  ACTIVE_PID=$(awk '/started pid/{print $3}' "$tdir/serve.txt" | tail -n 1)
  if [[ -z "$ACTIVE_PID" ]]; then
    echo "[FAIL] $name: failed to parse server PID" >&2
    cat "$tdir/serve.txt" >&2
    return 1
  fi
  wait_ready "$ACTIVE_PID" "$tdir/logs/*/server.log"
  "$PY" "$BENCH_PY" --url "http://127.0.0.1:$PORT" --all-domains --json "$tdir/bench.json" \
    > "$tdir/bench.out" 2> "$tdir/bench.err"
  cat "$tdir/bench.out"
  cleanup_server
  echo "=== DONE $name ==="
}

run_native_serve_target() {
  local name="$1" engine="$2" bin="$3" flag="$4" model_path="$5" gpus="$6" mem_max="$7"
  if [[ -z "$model_path" || ! -e "$model_path" ]]; then
    echo "[SKIP] $name: model path not set or missing ($model_path)"
    return 0
  fi
  if ! command -v "$bin" >/dev/null 2>&1 && [[ ! -x "$bin" ]]; then
    echo "[SKIP] $name: binary not found ($bin)"
    return 0
  fi
  local tdir="$OUT_DIR/$name"
  mkdir -p "$tdir"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] $name | $engine gpus=$gpus mem=${mem_max:-full} bin=$bin $flag $model_path"
    return 0
  fi
  echo "=== START $name ($engine gpus=$gpus mem=${mem_max:-full}, untouched defaults) ==="
  wait_gpu_idle
  run_in_scope "$mem_max" "$PY" -u - "$bin" "$flag" "$model_path" "$gpus" "$TOK_DIR" "$tdir/bench.json" "$tdir/server.log" <<'PY' \
    | tee "$tdir/bench.out"
import json, statistics, subprocess, sys, time
from transformers import AutoTokenizer

bin_path, flag, model_path, gpus, tok_dir, out_json, err_log = sys.argv[1:8]
tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)

JP_PROMPTS = [
    ("p0", "夜のダンジョンの野営地を舞台に、2000字の場面を書いて。"),
    ("p1", "大正時代の東京、雨の夜に古書店を訪れた女学生と店主の会話を中心に、2000字の短編小説を書いてください。"),
    ("p2", "宇宙港の整備士の女性が、引退する老パイロットの最後の飛行を見送る場面を、一人称で2000字ほどで書いてください。"),
    ("p3", "山奥の温泉宿に一人で泊まりに来た作家が、宿の女将の秘密に気づいていく導入部分を、情景描写を多めに2000字で書いてください。"),
]
DOMAINS = [
    ("Chinese prose", "请写一篇约1500字的散文，描写江南小镇的秋天，要有具体的人物和场景。"),
    ("English prose", "Write a 1500-word short story about a lighthouse keeper who finds a message in a bottle."),
    ("English technical prose", "Explain in detail how TCP congestion control works: slow start, congestion avoidance, fast retransmit and fast recovery, and how CUBIC and BBR differ."),
    ("math", "Prove that there are infinitely many primes of the form 4k+3. Then list the first 20 such primes and compute their sum, showing your work."),
    ("JSON", "Return a JSON array of 40 fictional customer records with the fields id, name, email, city, country, signup_date, plan and monthly_spend. Output only the JSON."),
    ("Python code", "Write a Python implementation of a thread-safe LRU cache with per-entry TTL expiry, then a pytest test module that covers eviction, expiry and concurrent access."),
]

def encode_chat(prompt: str) -> str:
    try:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
        )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ",".join(str(int(x)) for x in ids)

cmd = [bin_path, flag, model_path, "--gpus", gpus, "--serve"]
err_f = open(err_log, "w")
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, bufsize=1)

# Wait for READY line on stdout
for ln in proc.stdout:
    if ln.strip().startswith("READY"):
        break

def run_gen(ids_csv: str, max_new: int = 1024):
    t0 = time.perf_counter()
    proc.stdin.write(f"GEN {max_new} temp=0 {ids_csv}\n")
    proc.stdin.flush()
    gen = 0
    dec_ms = None
    for ln in proc.stdout:
        s = ln.strip()
        if s.startswith("T "):
            gen += 1
        elif s.startswith("DONE"):
            for part in s.split()[1:]:
                if part.startswith("decode_ms="):
                    dec_ms = float(part.split("=", 1)[1])
                elif part.startswith("gen_ms="):
                    dec_ms = float(part.split("=", 1)[1])
            break
    dt = time.perf_counter() - t0
    e2e = gen / dt if dt > 0 else 0.0
    dec = (gen / (dec_ms / 1000.0)) if (dec_ms and dec_ms > 0) else e2e
    return gen, dt, dec, e2e

res = {"jp": {}}
jp_rates = []
for tag, prompt in JP_PROMPTS:
    gen, dt, dec, e2e = run_gen(encode_chat(prompt))
    res["jp"][tag] = {"tokens": gen, "sec": round(dt, 2), "tok_s": round(dec, 2), "e2e_tok_s": round(e2e, 2)}
    jp_rates.append(dec)
    print(f"decode {tag}: {gen} tokens in {dt:.1f} s = {dec:.1f} tok/s (e2e {e2e:.1f})")
med = statistics.median(jp_rates)
res["median_tok_s"] = round(med, 2)
print(f"decode median: {med:.1f} tok/s")

for label, prompt in DOMAINS:
    gen, dt, dec, e2e = run_gen(encode_chat(prompt))
    res[label] = {"tokens": gen, "sec": round(dt, 2), "tok_s": round(dec, 2), "e2e_tok_s": round(e2e, 2)}
    print(f"decode, {label}: {gen} tokens in {dt:.1f} s = {dec:.1f} tok/s (e2e {e2e:.1f})")

proc.stdin.close()
proc.terminate()
try:
    proc.wait(timeout=15)
except subprocess.TimeoutExpired:
    proc.kill()
err_f.close()
with open(out_json, "w") as f:
    json.dump(res, f, indent=2)
PY
  echo "=== DONE $name ==="
}

mkdir -p "$OUT_DIR"
MAYA_PACK="${MAYA_PACK:-${MAYA_GGUF:+$MAYA_GGUF/maya-ds4}}"

for target in "${TARGETS[@]}"; do
  rc=0
  case "$target" in
    yuzuri-iq1s-2gpu) run_yuzuri_target "$target" "$IQ1S_GGUF" "$IQ1S_CFG" "$IQ1S_ENGRAM" 2 "" || rc=$? ;;
    yuzuri-iq1s-128g) run_yuzuri_target "$target" "$IQ1S_GGUF" "$IQ1S_CFG" "$IQ1S_ENGRAM" 1 "128G" || rc=$? ;;
    yuzuri-iq1s-64g)  run_yuzuri_target "$target" "$IQ1S_GGUF" "$IQ1S_CFG" "$IQ1S_ENGRAM" 1 "64G" || rc=$? ;;
    yuzuri-maya-2gpu) run_yuzuri_target "$target" "$MAYA_GGUF" "$MAYA_CFG" "$MAYA_ENGRAM" 2 "" || rc=$? ;;
    yuzuri-maya-128g) run_yuzuri_target "$target" "$MAYA_GGUF" "$MAYA_CFG" "$MAYA_ENGRAM" 1 "128G" || rc=$? ;;
    yuzuri-maya-64g)  run_yuzuri_target "$target" "$MAYA_GGUF" "$MAYA_CFG" "$MAYA_ENGRAM" 1 "64G" || rc=$? ;;
    strata-2gpu)      run_native_serve_target "$target" "Strata" "$STRATA_BIN" "--model" "$IQ1S_GGUF" "$GPUS_2GPU" "" || rc=$? ;;
    strata-128g)      run_native_serve_target "$target" "Strata" "$STRATA_BIN" "--model" "$IQ1S_GGUF" "$GPU_1SOCKET" "128G" || rc=$? ;;
    strata-64g)       run_native_serve_target "$target" "Strata" "$STRATA_BIN" "--model" "$IQ1S_GGUF" "$GPU_1SOCKET" "64G" || rc=$? ;;
    maya-2gpu)        run_native_serve_target "$target" "ProjectMaya" "$MAYA_BIN" "--pack" "$MAYA_PACK" "$GPUS_2GPU" "" || rc=$? ;;
    maya-128g)        run_native_serve_target "$target" "ProjectMaya" "$MAYA_BIN" "--pack" "$MAYA_PACK" "$GPU_1SOCKET" "128G" || rc=$? ;;
    maya-64g)         run_native_serve_target "$target" "ProjectMaya" "$MAYA_BIN" "--pack" "$MAYA_PACK" "$GPU_1SOCKET" "64G" || rc=$? ;;
    *)
      echo "[ERROR] unknown target: $target (use --list)" >&2
      exit 2
      ;;
  esac
  if [[ "$rc" -ne 0 ]]; then
    echo "[WARN] target $target exited with code $rc; cleaning up and continuing..." >&2
    cleanup_server
  fi
done

if [[ "$DRY_RUN" == "0" ]]; then
  "$PY" - "$OUT_DIR" <<'PY' | tee "$OUT_DIR/summary.md"
import glob, json, os, re, sys

out_dir = sys.argv[1]
print(f"# Yuzuri vs. Strata vs. Project Maya 7-Domain Summary (`{os.path.basename(out_dir)}`)\n")
print("| Target | JP median | ZH | EN | Tech | Math | JSON | Python |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for dpath in sorted(glob.glob(os.path.join(out_dir, "*"))):
    if not os.path.isdir(dpath):
        continue
    name = os.path.basename(dpath)
    out_txt = os.path.join(dpath, "bench.out")
    out_js = os.path.join(dpath, "bench.json")
    vals = {}
    if os.path.exists(out_txt):
        for ln in open(out_txt):
            m = re.search(r"decode median:\s*([0-9.]+)\s*tok/s", ln)
            if m:
                vals["jp"] = float(m.group(1))
            m2 = re.search(r"decode,\s*([^:]+):.*=\s*([0-9.]+)\s*tok/s", ln)
            if m2:
                vals[m2.group(1).strip()] = float(m2.group(2))
    elif os.path.exists(out_js):
        d = json.load(open(out_js))
        if isinstance(d.get("median_tok_s"), (int, float)):
            vals["jp"] = float(d["median_tok_s"])
        for k in ("Chinese prose", "English prose", "English technical prose", "math", "JSON", "Python code"):
            if isinstance(d.get(k), dict) and "tok_s" in d[k]:
                vals[k] = float(d[k]["tok_s"])
    if not vals:
        continue
    fmt = lambda k: f"{vals[k]:.1f}" if k in vals else "-"
    cols = [fmt(k) for k in ("jp", "Chinese prose", "English prose", "English technical prose", "math", "JSON", "Python code")]
    print(f"| `{name}` | " + " | ".join(cols) + " |")
PY
fi
