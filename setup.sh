#!/usr/bin/env bash
# Build everything serve.sh needs, inside this directory.
#
#   [MODEL=<checkpoint dir>] [GGUF=<GGUF pack dir> [BASE=<dir with the model's config and tokenizer>]]
#   [PREBUILT=<archive or directory>] ./setup.sh
#
# 1. SGLang at SGLANG_COMMIT with the six model patches of patches/sglang-v41/ (nothing else is changed in it);
# 2. kt-kernel at KT_COMMIT with patches/kt-*.patch, built here, or the wheel of a PREBUILT archive;
# 3. a Python 3.12 venv (.venv) from requirements.txt;
# 4. the engram row store (engram-adapter/librow_store.so);
# 5. Yuzuri at YUZURI_REF (default: main, third_party/yuzuri), attached to the venv by its own setup.sh --package.
# Re-running skips the finished steps. PREBUILT is the archive on this repository's release page
# (kt-kernel and the MMQ kernels, built); without it kt-kernel's CMake
# build needs a system CUDA 13 toolkit.
set -Eeuo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
SGLANG_COMMIT=75665bacb0fb32edba2e6a48ffc103b55a0b5402
KT_COMMIT=ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876
YUZURI_REPO="${YUZURI_REPO:-https://github.com/05yuki/yuzuri.git}"
YUZURI_REF="${YUZURI_REF:-${YUZURI_COMMIT:-b786fae}}"
sglang_patches=()
for f in "$here"/patches/sglang-v41/[0-9][0-9]-*.patch; do sglang_patches+=("sglang-v41/$(basename "$f")"); done
kt_patches=(kt-kernel-tree.patch kt-kernel-cpu-handoff.patch kt-kernel-expert-cache.patch kt-kernel-gguf.patch
            kt-llamafile-iq2xs.patch kt-llamafile-iquants.patch kt-llamafile-iq4lut.patch kt-llamafile-mxfp4.patch kt-llamafile-q1_0.patch
            kt-kernel-gguf-kernel-guard.patch kt-kernel-decode-tasks.patch kt-kernel-mxfp4-e8m0-arena.patch
            kt-kernel-nvfp4-scale-codes.patch kt-kernel-backend-by-launch.patch
            kt-kernel-bf16-p12-arena.patch kt-kernel-bf16-mxfp4-prefill.patch
            kt-llamafile-iq1mt-fast.patch kt-llamafile-iq1mt-ram.patch
            kt-llamafile-forward-one.patch kt-llamafile-iqk-avx2-n1.patch
            kt-gguf-cache-64g.patch kt-pcie-hybrid.patch kt-gguf-cache-hot-repack.patch
            kt-kernel-nongated-relu2-mxfp4.patch kt-cache-promote.patch)
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p third_party build state
step() { printf '\n== %s\n' "$*"; }
# a step's marker file holds what it built (a hash of the patches and the pinned commit), so a changed
# patch or a moved pin is checked out, applied and built again
built_as() { [[ -f "$1" && "$(cat "$1")" == "$2" ]]; }
patch_hash() { (cd "$here/patches" && cat "$@") | sha256sum | cut -c1-12; }
# a patch is checked against the pinned tree first; nothing is applied when it does not fit
apply_checked() {
  local tree="$1" patch="$2"
  if ! git -C "$tree" apply --check --whitespace=nowarn "$patch"; then
    echo "$patch does not apply to $tree; the tree was left as checked out" >&2
    exit 4
  fi
  git -C "$tree" apply --whitespace=nowarn "$patch"
}

sglang_state="$(patch_hash "${sglang_patches[@]}") ${SGLANG_COMMIT:0:12}"
step "SGLang @ ${SGLANG_COMMIT:0:8} with ${#sglang_patches[@]} model patches"
if [[ ! -d third_party/sglang/.git ]]; then
  git clone --filter=blob:none https://github.com/sgl-project/sglang.git third_party/sglang
fi
if ! built_as third_party/sglang/.yuzuri-1017-patched "$sglang_state"; then
  # a commit on sgl-project/sglang's main branch
  git -C third_party/sglang fetch --quiet origin "$SGLANG_COMMIT"
  git -C third_party/sglang checkout --quiet --force "$SGLANG_COMMIT"
  git -C third_party/sglang clean -fdq
  for p in "${sglang_patches[@]}"; do apply_checked third_party/sglang "$here/patches/$p"; done
  echo "$sglang_state" > third_party/sglang/.yuzuri-1017-patched
fi

kt_variant="patched $(patch_hash "${kt_patches[@]}" kt-kernel-llama-cpp.patch kt-kernel-load-prefetch.py) ${KT_COMMIT:0:12}"
step "KTransformers @ ${KT_COMMIT:0:8}"
if [[ ! -d third_party/ktransformers/.git ]]; then
  git clone --filter=blob:none https://github.com/kvcache-ai/ktransformers.git third_party/ktransformers
fi
if ! built_as third_party/ktransformers/.yuzuri-1017-patched "$kt_variant"; then
  git -C third_party/ktransformers fetch --quiet origin "$KT_COMMIT"
  git -C third_party/ktransformers checkout --quiet --force "$KT_COMMIT"
  git -C third_party/ktransformers clean -fdq
  git -C third_party/ktransformers submodule update --init --force --quiet third_party/llama.cpp third_party/pybind11
  git -C third_party/ktransformers/third_party/llama.cpp clean -fdq
  for p in "${kt_patches[@]}"; do apply_checked third_party/ktransformers "$here/patches/$p"; done
  apply_checked third_party/ktransformers/third_party/llama.cpp "$here/patches/kt-kernel-llama-cpp.patch"
  # kt-kernel's CMake applies its own two llama.cpp patches and stops on a tree that has more than them;
  # kt-kernel-llama-cpp.patch holds both and the GGUF types of this recipe, so the two files go
  rm third_party/ktransformers/kt-kernel/third_party_patches/llama.cpp/0001-ggml-mxfp4-type.patch \
     third_party/ktransformers/kt-kernel/third_party_patches/llama.cpp/0002-gguf-numpy2-byteorder.patch
  echo "$kt_variant" > third_party/ktransformers/.yuzuri-1017-patched
fi

step "Python environment (.venv)"
if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 --seed .venv
  elif command -v python3.12 >/dev/null; then
    python3.12 -m venv .venv
  else
    echo "neither uv nor python3.12 is on PATH: install uv (https://docs.astral.sh/uv/, it fetches Python 3.12) or Python 3.12" >&2
    exit 2
  fi
fi
py="$here/.venv/bin/python"
pip_install() {
  if command -v uv >/dev/null; then
    uv pip install --python "$py" "$@"
  else
    "$py" -m pip install "$@"
  fi
}
if [[ ! -f .venv/.requirements-done ]] || [[ requirements.txt -nt .venv/.requirements-done ]]; then
  # torch and its CUDA 13.4 wheels come from PyTorch's index, the rest from PyPI
  if command -v uv >/dev/null; then
    pip_install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu134 -r requirements.txt
  else
    pip_install --extra-index-url https://download.pytorch.org/whl/cu134 -r requirements.txt
  fi
  touch .venv/.requirements-done
fi
# The toolkit for the run-time JITs and the small builds. A system toolkit is used when it is CUDA 13
# (torch's cu134 build refuses another major) and its headers match this glibc (lib/cuda-home.sh).
# Otherwise NVIDIA's toolkit wheels (lib/cuda-wheels.txt, 1.3 GB) go under build/ and serve as CUDA_HOME:
# nothing outside this directory changes. CUDA_WHEELS=0 forbids that download.
source "$here/lib/cuda-home.sh"
why="$(cuda_home_unusable "$CUDA_HOME")"
if [[ -n "$why" ]]; then
  [[ -x "$CUDA_HOME/bin/nvcc" ]] && echo "the system toolkit is not used: $why"
  if [[ "${CUDA_WHEELS:-1}" == 0 ]]; then
    echo "no usable CUDA 13 toolkit under CUDA_HOME ($CUDA_HOME: $why) and CUDA_WHEELS=0: install one (13.2 or later) or allow the wheels" >&2
    exit 2
  fi
  pip_cuda="$(cuda_home_from_wheels "$py" "$here/build")"
  if [[ -n "$pip_cuda" ]]; then
    export CUDA_HOME="$pip_cuda"
    echo "CUDA toolkit: NVIDIA's wheels, $("$pip_cuda/bin/nvcc" --version | tail -1 | sed 's/.*cuda_//; s/,.*//'), under build/cuda-home (lib/cuda-wheels.txt)"
  else
    echo "no usable CUDA 13 toolkit under CUDA_HOME and the toolkit wheels could not be installed (lib/cuda-wheels.txt)" >&2
    exit 2
  fi
fi
# the SGLang tree, installed in place (serve.sh also puts it first on PYTHONPATH)
if ! "$py" -c "import sglang, sys; sys.exit(0 if sglang.__file__.startswith('$here/third_party/sglang') else 1)" 2>/dev/null; then
  # the Rust extensions (router, gRPC) are not used here and would need cargo
  SGLANG_BUILD_RUST_EXTS=none pip_install --no-deps -e third_party/sglang/python
fi

prebuilt=""
if [[ -n "${PREBUILT:-}" ]]; then
  step "prebuilt pieces from $PREBUILT"
  if [[ -d "$PREBUILT" ]]; then
    [[ "$(cd "$PREBUILT" && pwd)" == "$here/prebuilt" ]] || { rm -rf prebuilt; cp -a "$PREBUILT" prebuilt; }
  else
    rm -rf prebuilt build/prebuilt-unpack; mkdir -p build/prebuilt-unpack
    tar -xzf "$PREBUILT" -C build/prebuilt-unpack
    mv "$(ls -d build/prebuilt-unpack/*/ | head -1)" prebuilt; rmdir build/prebuilt-unpack
  fi
  "$py" - "$here/prebuilt" "${kt_patches[@]}" <<'PY'
import hashlib, json, os, platform, sys
d = sys.argv[1]; kt_patches = sys.argv[2:]
m = json.load(open(os.path.join(d, "manifest.json")))
bad = [f for f, h in m["files"].items() if hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() != h]
if bad:
    sys.exit("prebuilt files do not match manifest.json: " + ", ".join(bad))
want = [l.split("==")[1].strip() for l in open("requirements.txt") if l.startswith("torch==")][0]
if m["torch"] != want:
    sys.exit(f"prebuilt is for torch {m['torch']}, requirements.txt pins {want}")
if platform.python_version().rsplit(".", 1)[0] != m["python"].rsplit(".", 1)[0]:
    sys.exit(f"prebuilt is for Python {m['python']}, this is {platform.python_version()}")
kt = [l.split("=")[1].strip() for l in open("setup.sh") if l.startswith("KT_COMMIT=")][0]
if m["pins"]["ktransformers"] != kt:
    sys.exit(f"prebuilt holds kt-kernel of KTransformers {m['pins']['ktransformers'][:8]}, setup.sh pins {kt[:8]}")
h = hashlib.sha256()
for p in [*[os.path.join("patches", x) for x in kt_patches], "patches/kt-kernel-llama-cpp.patch", "engram-adapter/row_store.cpp"]:
    h.update(p.encode() + b"\0" + open(p, "rb").read())
cur_patches = h.hexdigest()
if m.get("patches_sha256") != cur_patches:
    msg = (
        f"prebuilt manifest patch hash ({m.get('patches_sha256', 'missing')[:12]}) does not match current "
        f"recipe patches ({cur_patches[:12]}); build from source or set ALLOW_STALE_PREBUILT=1 to override"
    )
    if os.environ.get("ALLOW_STALE_PREBUILT") == "1":
        print("WARNING:", msg, file=sys.stderr)
    else:
        sys.exit("ERROR: " + msg)
print(f"recipe {m['recipe']}, torch {m['torch']}, CUDA {m['cuda']}, GPU archs {' '.join(m['gpu_archs'])}, "
      f"{len(m['files'])} files verified")
PY
  prebuilt="$here/prebuilt"
fi

step "kt-kernel (CPU experts)"
site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
kt_marker=".venv/.kt-kernel-done"
if [[ -n "$prebuilt" ]]; then
  kt_built="prebuilt $(sha256sum "$prebuilt"/kt_kernel-*.whl | cut -c1-12)"
  if ! built_as "$kt_marker" "$kt_built"; then
    echo "the archive's wheel: $(basename "$prebuilt"/kt_kernel-*.whl) (every CPU variant, picked at import)"
    pip_install --no-deps "$prebuilt"/kt_kernel-*.whl
    "$py" patches/kt-kernel-load-prefetch.py "$site"
    echo "$kt_built" > "$kt_marker"
  fi
else
  if [[ -z "${KT_CUDA_ARCHS:-}" ]] && command -v nvidia-smi >/dev/null; then
    KT_CUDA_ARCHS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d . | sort -u | paste -sd';')"
  fi
  export CPUINFER_CUDA_ARCHS="${KT_CUDA_ARCHS:-80;86;89;90;120}"
  export CPUINFER_CPU_INSTRUCT="${CPUINFER_CPU_INSTRUCT:-NATIVE}"
  # the CUDA side (stream memops, the streamed prefill's helpers)
  export CPUINFER_USE_CUDA="${CPUINFER_USE_CUDA:-1}"
  kt_build_key="$kt_variant arch=$CPUINFER_CUDA_ARCHS cpu=$CPUINFER_CPU_INSTRUCT cuda=$CPUINFER_USE_CUDA"
  if ! built_as "$kt_marker" "$kt_build_key"; then
    echo "CUDA archs $CPUINFER_CUDA_ARCHS, CPU target $CPUINFER_CPU_INSTRUCT"
    PATH="$CUDA_HOME/bin:$here/.venv/bin:$PATH" pip_install --no-deps --no-build-isolation third_party/ktransformers/kt-kernel
    # each expert layer is read into the page cache in parallel before kt-kernel copies it
    "$py" patches/kt-kernel-load-prefetch.py "$site"
    echo "$kt_build_key" > "$kt_marker"
  fi
fi

step "engram row store (engram-adapter/librow_store.so)"
if [[ -n "$prebuilt" ]]; then
  cp "$prebuilt/lib/librow_store.so" engram-adapter/librow_store.so
elif [[ ! -f engram-adapter/librow_store.so || engram-adapter/row_store.cpp -nt engram-adapter/librow_store.so ]]; then
  g++ -O2 -std=c++17 -shared -fPIC -pthread engram-adapter/row_store.cpp -o engram-adapter/librow_store.so
fi

step "Yuzuri @ ${YUZURI_REF} (third_party/yuzuri)"
if [[ ! -d third_party/yuzuri/.git ]]; then
  git clone --quiet "$YUZURI_REPO" third_party/yuzuri
fi
if git -C third_party/yuzuri fetch --quiet origin "$YUZURI_REF" 2>/dev/null; then
  git -C third_party/yuzuri checkout --quiet --detach FETCH_HEAD
else
  git -C third_party/yuzuri fetch --quiet origin
  git -C third_party/yuzuri checkout --quiet --detach "$YUZURI_REF"
fi
git -C third_party/yuzuri clean -fdq
echo "Yuzuri: $(git -C third_party/yuzuri rev-parse --short HEAD) ($YUZURI_REF)"
# The streamed prefill multiplies the MXFP4 experts with llama.cpp's MMQ, a torch extension. The archive has
# it built for the common GPU archs (serve.sh hands it over); otherwise its llama.cpp sources are fetched,
# patched and checked here (lib/llama-mmq.sh) and given to Yuzuri, which builds the extension at the first launch.
mmq_arch=""
if command -v nvidia-smi >/dev/null; then
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
  case "$cap" in 9.0|10.0|10.3|12.0|12.1) mmq_arch="${cap/./}a" ;; *) mmq_arch="${cap/./}" ;; esac
fi
fetched=()
if [[ -n "$prebuilt" && -n "$mmq_arch" && -f "$prebuilt/mmq/kt_gguf_moe_mmq_$mmq_arch.so" ]]; then
  echo "MMQ kernels: prebuilt/mmq/kt_gguf_moe_mmq_$mmq_arch.so"
else
  mmq_tree="$here/build/mmq-src"
  mmq_sig="$(sha256sum "$here/lib/llama-mmq.sh" | awk '{print $1}')"
  if [[ ! -f "$mmq_tree/.done" || "$(cat "$mmq_tree/.done" 2>/dev/null || true)" != "$mmq_sig" ]]; then
    rm -rf "$mmq_tree"
    mkdir -p "$mmq_tree/python/sglang/srt/layers/moe/kt_gguf_moe_mmq/llama_mmq"
    git -C "$mmq_tree" init -q
    bash "$here/lib/llama-mmq.sh" "$mmq_tree"
    printf '%s\n' "$mmq_sig" > "$mmq_tree/.done"
  fi
  fetched=(--fetched-from "$mmq_tree")
fi
[[ -n "$prebuilt" ]] && export LD_LIBRARY_PATH="$prebuilt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PYTHONPATH="$here/third_party/sglang/python" bash third_party/yuzuri/setup.sh --package "$here/.venv" "${fetched[@]}"

if [[ -n "${MODEL:-}" ]]; then
  model_abs="$(cd "$MODEL" && pwd)"
  model_id="$(printf '%s' "$model_abs" | sha256sum | cut -c1-8)"
  step "engram manifest for $model_abs"
  "$py" tools/make-engram-manifest.py "$model_abs" "state/engram-$(basename "$model_abs")-${model_id}"
fi

if [[ -n "${GGUF:-}" ]]; then
  # a GGUF pack of the model (llama.cpp's "deepseek41" layout): a config directory with no weights, and the engram
  # manifest over the pack's own Engram rows
  gguf_dir="$(cd "$GGUF" && pwd)"
  out="state/gguf-$(basename "$gguf_dir")"
  step "SGLang config for $gguf_dir"
  if [[ ! -f "$out/config/config.json" ]]; then
    base="${BASE:-${MODEL:-}}"
    if [[ -z "$base" ]]; then
      # the base model's config, tokenizer and chat encoding only
      base="state/base-DeepSeek-V4.1-Flash-1017"
      "$here/.venv/bin/hf" download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir "$base" \
        --include config.json --include tokenizer.json --include tokenizer_config.json \
        --include "encoding/*" --include "inference/*"
    fi
    "$py" tools/make-gguf-config.py "$base" "$out/config"
  fi
  step "engram manifest for $gguf_dir"
  [[ -f "$out/engram/engram-manifest.json" ]] || "$py" tools/make-engram-manifest-gguf.py "$gguf_dir" "$out/engram"
fi

step "check: the attention-output FP8 kernel on this GPU"
"$py" tools/dsv4-o-fp8-qdq-test.py ${MODEL:+"$MODEL"} 2>&1 | grep -v -i warn | tail -3

printf '\nDone. Start the server with: MODEL=<checkpoint dir> ./serve.sh   (a GGUF pack: GGUF=<dir> ./serve.sh)\n'
