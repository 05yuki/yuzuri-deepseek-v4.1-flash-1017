#!/usr/bin/env python3
"""The first output token of a plain request against the same prompt asked with its last prompt logprob.

A plain request runs the late layers over the bounded tail of a streamed prefill; a request that reads a prompt
logprob runs them over every row. The two must begin a reply with the same token. Every prompt is a fresh read
(a new first line each), from below the stream threshold to about 35,000 tokens.

A pair passes when the plain request's first token is the reference's, or stands in the reference's top three
within GAP nats of its first (the two requests are different prompts by their first line, and a near tie between
two openings goes either way).

usage: first-token-check.py <url> <tokenizer dir> <sglang python dir> [api key]
Exit status 0 when every pair passed. From 05yuki/yuzuri#1 (the probe is the reporter's).
"""
import glob
import json
import os
import sys
import time
import urllib.request

from tokenizers import Tokenizer

from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

GAP = float(os.environ.get("QUALIFY_FIRST_TOKEN_GAP", "1.0"))
url, tok_dir, sglang_dir = sys.argv[1], sys.argv[2], sys.argv[3]
key = sys.argv[4] if len(sys.argv) > 4 else ""
headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
recipe = DeepSeekRecipe("dsv41", tok)
doc = "\n\n".join(open(f).read() for f in sorted(glob.glob(os.path.join(sglang_dir, "sglang/srt/managers/*.py"))))
if len(doc) < 150000:
    sys.exit(f"no text to read under {sglang_dir}/sglang/srt/managers")

count = 0


def prompt(chars):
    global count
    count += 1
    text = "[%f %d] %s\n\nWhat do these files implement? One sentence." % (time.time(), count, doc[:chars])
    return list(recipe.encode({"messages": [{"role": "user", "content": text}], "thinking": True,
                               "reasoning_effort": "high"}))


def generate(ids, reference):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 6, "temperature": 0}}
    if reference:
        body.update(return_logprob=True, logprob_start_len=len(ids) - 1, top_logprobs_num=3)
    req = urllib.request.Request(url + "/generate", json.dumps(body).encode(), headers)
    return json.load(urllib.request.urlopen(req, timeout=1800))


failed = pairs = 0
for chars in (1800, 4600, 20000, 60000, 150000):
    for _ in range(2):
        plain = generate(prompt(chars), False)
        ref = generate(prompt(chars), True)
        first, ref_first = plain["output_ids"][0], ref["output_ids"][0]
        top = (ref["meta_info"].get("output_top_logprobs") or [[]])[0] or []  # (logprob, token id, text)
        at = {t[1]: t[0] for t in top}
        if first == ref_first:
            verdict = "same"
        elif first in at and top and top[0][0] - at[first] <= GAP:
            verdict = "near tie (%.2f nats)" % (top[0][0] - at[first])
        else:
            verdict = "DIFFERENT"
            failed += 1
        pairs += 1
        shown = ", ".join("%r %.2f" % (tok.decode([t[1]]), t[0]) for t in top)
        print("%7d tokens: plain %r, reference %r: %s | reference top: %s" % (
            plain["meta_info"]["prompt_tokens"], tok.decode([first]), tok.decode([ref_first]), verdict, shown),
            flush=True)
print("first token: %d of %d pairs agree with the prompt-logprob path" % (pairs - failed, pairs))
sys.exit(1 if failed else 0)
