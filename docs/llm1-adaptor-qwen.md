# Test plan: the fork on one 96 GB card (llm1), for a test agent that does not live on the box

This document is the test plan for this fork (branch `feat_rtxpro6000`): what to run on llm1 (Xeon 6 676X, 32 cores one node,
498 GiB RAM, one RTX PRO 6000 Blackwell 96 GB, driver 595.91.07 open module, Ubuntu 26.04.1,
checkpoint at /mnt/data1/llm/models/DeepSeek-V4.1-Flash-1017), in what order, and what each step must show.

**Run it from a session that is not served by this machine.**
This box serves the model its own clients converse through: the Qwen 3.8 Flash-Next adaptor answers the
sessions that work on the box, on the one card, behind the gate at 11434.
Stage D takes the card: the recipe loads the experts (~370 GiB of RAM), fills the card by design and swaps the
other engine out, as the gate is built to do.
A test agent running on that answered model would end itself at Stage D.
Stages A, B and C are safe against live traffic; everything from D on needs the window.

What the fork changes, and therefore what this plan proves:

1. serve.sh launches with SGLang's decoder SWA bounded replay off (the long-context fix; `DSV41_BOUNDED_REPLAY=1` restores it).
2. Yuzuri carries `patches/yuzuri/01-prefill-plan-margin.patch`: plan margin 6144 MiB, chunk ceiling `DSV41_MAX_CHUNK` capped at 32,768 (serve.sh exports it).
3. serve.sh exports `KT_MXFP4_BACKEND=avx2`: only the patched AVX2 experts carry the streamed prefill. Without
   `patches/kt-kernel-backend-by-launch.patch` this CPU picks AMX on its own and the launch dies at the load.
4. SGLang takes a seventh patch (`07-tool-name-sanitize`): tool calls with awkward names are served, not refused.
5. `tools/host-prep.sh` sets the host: headers, THP, min_free_kbytes, and the NVIDIA UVM HMM off switch that the 120,832-row hang taught.
6. README, docs and the two reports tell the machine's story; the numbers in them come from the records, and Stage F checks them.

## Stage A. Static and CPU only — anytime

From the fork checkout:

```
bash -n serve.sh setup.sh tools/host-prep.sh tools/qualify.sh lib/*.sh
python3 -m py_compile tools/*.py engram-adapter/*.py patches/*.py
git -C third_party/yuzuri apply --check "$PWD/patches/yuzuri/01-prefill-plan-margin.patch"  # clone stays clean
sg=$(mktemp -d)/sglang && git init -q "$sg" && cd "$sg"
git fetch -q --depth 1 https://github.com/sgl-project/sglang.git a9a27e9255863d44e15a2965b9cf550ffcd19e9b
git checkout -q FETCH_HEAD
for t in <repo>/patches/sglang-v41/[0-9][0-9]-*.patch; do git apply --whitespace=nowarn "$t" || echo "FAIL $t"; done
python3 <repo>/tools/test_sm89_dispatch.py "$sg"
```

Expect: no syntax errors; all seven apply, in order, each to the tree the earlier ones left (the patches overlap
one file, so a check of a clean tree is not what CI and `setup.sh` do); the dispatch contracts pass, needing the
applied tree; `git -C third_party/yuzuri status --porcelain` stays empty (Stage A must not dirty the clone).
The engram row store tests (`engram-adapter/test_*.py`, g++ line of setup.sh) run on the CPU; use the `.venv`
they need read-only. `.github/workflows/patches-apply.yml` is the same battery: a green CI run on the branch
satisfies Stage A entirely.

## Stage B. Host preparation — sudo, no disruption

```
sudo bash tools/host-prep.sh
cat /sys/module/nvidia_uvm/parameters/uvm_disable_hmm
```

Expect: the script's tail reports the headers installed, `shmem_enabled: advise`,
`vm.min_free_kbytes = 8388608`, and the UVM parameter.
The UVM file only takes effect at the next load of the module: `Y` after a reboot or
`rmmod nvidia_uvm` with no GPU user; `N` with the card in use is correct and not a failure —
note which state the box is in when Stage D runs.

## Stage C. Build — network-heavy, no GPU

```
MODEL=/mnt/data1/llm/models/DeepSeek-V4.1-Flash-1017 ./setup.sh
```

Expect: SGLang at the pin with seven patches; the Yuzuri step now says the fork's patches are applied and
recorded (`third_party/yuzuri/.yuzuri-1017-patched` exists and holds the pin and the patch hash);
kt-kernel built with the AVX2 class present; the last step compiles and passes the FP8 attention-output test
on the GPU it can see (this one touches CUDA briefly: run it with the card otherwise idle — an ordinary model
launch, not the recipe's).
Re-running setup.sh skips all of it: the second run prints the step headers and changes nothing.

## Stage D. The launch window — disruptive: it drops the engine serving other sessions

Tell the clients. On the box: `llm stop` (the gate then has nothing loaded). In the fork:

```
CUDA_VISIBLE_DEVICES=0 MODEL=/mnt/data1/llm/models/DeepSeek-V4.1-Flash-1017 ./serve.sh --background
```

Watch `logs/DeepSeek-V4.1-Flash-1017/current/server.log`. Expect, in order:

- `profile auto` and the plan line: `tp 1`, `threads 30 on nodes [0]`, `context 1048576 (pool = context)`,
  `KV fp8`, `static 1.0 of the card`; a chunk ceiling of 32768, not the ~309,248 an uncapped 96 GB card measures.
- the `server_args` dump: `enable_decoder_swa_bounded_replay: False`, `chunked_prefill_size: 32768`,
  `kt_cpuinfer: 30`, `mem_fraction_static: 1.0`, `hicache_ratio: 2.0`.
  A `True` here means the fix did not reach the launch: stop and find out why before timing anything.
- warm (caches kept) up after about 172 s; the first launch ever about 549 s; the log line with
  `max_total_num_tokens=1048576`.
- `free -g`: host RAM climbing past 300 GiB during the expert load, peaking 364 to 374 GiB.
- `nvidia-smi`: the card full — nearly all of the 97,887 MiB used. This is by design: the first lend moves
  about 4,700 hot expert slots into the pool's free pages (the log says the count; the 16 GB cards lend 893).
- `journalctl -k --since "-10 min"`: no oops, no `uvm_hmm` frames, nothing hung; `ps` answers instantly.

## Stage E. The long-context battery — the point of the fork

The bug this fork fixes was silent: replies to fresh prompts of about 1,000 tokens or more could start
mid-word, in another language, or on another topic, while every quality score stayed perfect (logprob requests
run every row and bypass the broken path). These tests exist to catch it and its regressions.

```
MODEL=/mnt/data1/llm/models/DeepSeek-V4.1-Flash-1017 tools/qualify.sh report-fork.md
```

qualify.sh starts its own server (Stage D's must be stopped first), runs the checks — answer, tool calls,
NLL within 0.01 of the reference, the prefix cache, and the first-token check — measures, stops, and writes
`report-fork.md`.
Expect: every line pass, `first token: 10 of 10 pairs agree` (the check asks plain against reference at about
1,800, 4,600, 20,000, 60,000 and 150,000 characters, twice each; on the broken replay the deployment's sweep of
the same failure scored 0 of 32 at 1,000 tokens and above), NLL −0.0005 ± 0.0046 against the reference, exit 0.

Then, because the bug only showed in fresh prose — after qualify, a direct probe at three sizes,
one system prompt of a few thousand words of fresh text and the instruction to answer with exactly OK,
temperature 0, at about 2,000, 8,000 and 32,000 tokens: the reply is `OK`, four times each, no other text.
(`research/dsv41-bench-20261201/sweep.py` in the deployment's records, not in this repository, is the version the
fix was judged with; `tools/first-token-check.py` is what ships.)

And the stability trio at the sizes that hurt on 2026-12-01:
one fresh prompt of about 78,000 tokens and one of about 130,000, twice each: no OOM in the server log,
no GPU wedge, the kernel log clean; the prompt answers sensibly the first time and fast the second (prefix cache).
The old crash needed one chunk above ~78K; with the cap, these arrive as three or five chunks —
`grep -a 'kt-prefill-plan\] [0-9]' server.log` shows chunks of at most 32,768.

To show the fix is the load-bearing part (optional, but do it once): restart with
`DSV41_BOUNDED_REPLAY=1` and repeat the OK probe.
On this stack it must now fail in the documented way (wrong first token at ≥ about 1K tokens, while logprob
requests stay right). Turn the switch back off; never leave the box on it.

## Stage F. Numbers, so the reports are honest

Decode (bench.py, temperature 1): median of the four Japanese prose prompts 76.2 tok/s (the 12-01 restart
measured 79.6); Chinese 65.3, English 47 to 58; the 16 GB two-card figure was 57.5 — a single card here beats
a pair of the author's cards on cores alone (30 threads against 60): expect inside ±10 %.
Prefill on the fixed path: a 16K prompt about 2,480 tok/s, a 35K cold about 3,380 minus the ~35 % the replay
cost stands for (the honest 35K figure has not been measured — record it as new data).
Warm prefix-cache re-read about 2 s for 35K.
Concurrent streams, with `SGLANG_MAX_RUNNING_REQUESTS=4` and four 1,024-token requests at once:
total 116 to 167 tok/s, 29 to 42 each; a long prompt arriving in the middle pauses the others for its prefill.
Stop: 11 s, clean, RAM back.

## Stage G. The seventh patch

A chat request whose tool names carry `:` (AnythingLLM sends `create-files-agent:create-pptx-presentation`)
or the same name twice: expect HTTP 200, and `tool_calls` back under the client's own names, streamed and not.
An ordinary request with plain names is unchanged by the patch — check both.
`tools/tool-call-check.py` covers the normal four; a namespaced call is the patch's own case.

## Pass criteria

| | |
|---|---|
| A | syntax, CI battery, seven patches apply in order, CPU tests pass |
| B | host-prep tail as above, UVM state noted |
| C | setup.sh completes; second run changes nothing |
| D | plan and args lines carry the three fixes; RAM 364–374 GiB; kernel log clean |
| E | qualify all-pass, first token 10/10; OK probes clean at 2K/8K/32K and on replay-on broken; 78K and 130K prompts safe |
| F | decode within ±10 % of 76.2, concurrency within the band, stop clean |
| G | 200 with names preserved |

Record: put the timings and the report (Stage E) into a `reports/` file named for the day, replacing the
compiled `2026-12-01-rtx-pro-6000.md` — that one is assembled from the bench records, and this plan produces
the qualify version of the same facts.

## If it fails, where to look

| symptom | meaning |
|---|---|
| crash at the expert load, `expert_arena_infos` or AMX in the message | a tree without `patches/kt-kernel-backend-by-launch.patch`, or `KT_MXFP4_BACKEND=amx` forced past the gate: the load says what the named class lacks |
| garbled fresh prompts ≥ about 1K tokens | the replay is on: the server_args dump shows `enable_decoder_swa_bounded_replay: True` — find who set it, and whether `serve.sh` was bypassed |
| OOM inside one very long prefill | the chunk reached the server uncapped: check the exported `DSV41_MAX_CHUNK` and that the Yuzuri patch was applied (marker file) |
| GPU wedged at 100 %, reboot only | a big single chunk on a box without the HMM switch: Stage B's UVM state was `N` and the cap failed — record both, and report |
| 400 on a tool name with a colon | the 07 patch is not on the served tree (a stale checkout, or a fork without it) |
| NLL drift, replies fine | unrelated to this fork's changes; compare against the report and the pin first |

## Rollback

The gate: restart it after the window and it manages engines as before.
The fork: every Stage D behaviour is a serve.sh default with its variable
(`DSV41_BOUNDED_REPLAY=1`, `DSV41_MAX_CHUNK=0`, `KT_MXFP4_BACKEND=amx` — the last refused at the load on this
stack, not a way back) or `YUZURI_WITHOUT=hot-lend,prefill-lend` for the VRAM side; the host settings undo per
the block at the head of `tools/host-prep.sh`.
`git checkout main && ./setup.sh` returns the box to the un-forked recipe; Stage D then behaves as the 16 GB cards
do, and the bug this page tests against returns with it.
