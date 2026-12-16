# Serving

The server speaks SGLang's OpenAI-compatible API on `127.0.0.1:8080`.

To serve other machines, set `SGLANG_HOST=0.0.0.0` and `SGLANG_API_KEY=<key>`.
Clients then send `Authorization: Bearer <key>`.

## Concurrent requests

`SGLANG_MAX_RUNNING_REQUESTS` sets an upper bound on active requests. It defaults to 1.
With `MODEL` exported, start a server that can handle up to four requests:

```bash
SGLANG_MAX_RUNNING_REQUESTS=4 ./serve.sh
```

With the recipe's default scheduling options, SGLang gives eligible prefills priority.
For example, if a fourth prompt arrives while three requests are decoding, those streams can pause.
Once the new prompt is ready, all four can decode in a single batch.
If the active slots are full or the next prompt cannot fit, decode can continue while requests wait.

The aim is to improve aggregate throughput and reduce the time to complete the group.
Consecutive streamed prefills can share scratch space across prompts, reducing repeated memory transfers.
Short prompts can end that reuse. Each active sequence also consumes space in the shared KV pool.
A longer gap between output tokens is possible even when the group finishes sooner.

The [published results](../README.md#results) measure single requests.
They do not predict throughput or per-stream latency at higher limits.

## The prefix cache

The prefix cache is on, with a copy in host memory (SGLang's HiCache) when usable RAM is at least 320 GiB.

- A prompt that starts like an earlier one reads that part from the cache.
- In the [two-GPU test](../reports/2026-12-05-two-gpus.md), the first 35,000-token request took 11.2 s.
  Repeating it took 2.0 s and reused 34,816 tokens.
- A prefix the GPU has given up is loaded back from host memory instead of computed again.
- The host copy is twice the GPU pool (`DSV41_HICACHE_RATIO`).
- Below 320 GiB of usable RAM (such as a 256 GiB single-socket host or `numactl -m 0`), `serve.sh` defaults `DSV41_HICACHE=0` so more RAM stays free for the MXFP4 expert cache.
- Set `DSV41_HICACHE=0` to force GPU-only, or `DSV41_HICACHE=1` to force HiCache on.

## Sampling

The model card recommends `temperature` 1.0 and `top_p` 1.0.
A request that sets neither gets these.

## Tool calls and thinking

The server starts with V4.1's tool-call parser and reasoning parser.
The OpenAI API returns a tool call in `message.tool_calls` and the model's thinking in `reasoning_content`, streamed or not.

- Thinking is off unless a request turns it on: `"chat_template_kwargs": {"thinking": true}`.
- The prompt is rendered by SGLang's `deepseek-recipe` package.
- It differs from the checkpoint's `encoding/encoding.py` in three places, tool namespaces among them ([model.md](model.md#encoding-encoding)).
- `tools/tool-call-check.py [URL]` checks a running server: a call, the same call streamed, the answer after the tool's result, and a call with thinking on.
- All four checks passed in the [two-GPU report](../reports/2026-12-05-two-gpus.md). See [namespace limitations](model.md#encoding-encoding).
