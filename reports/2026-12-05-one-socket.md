# Qualification report

2026-12-05, `tools/qualify.sh` at `092f175` (SGLang `ab8a0456`, Yuzuri `dfeacb8-dirty`).

## Machine

- GPU: NVIDIA GeForce RTX 5070 Ti, 12.0, 16303 MiB, 615.71.09, PCIe gen 4 x16 (max gen 4 x16)
- CPU: AMD EPYC 7452 32-Core Processor, 2 socket(s) x 32 cores, 2 NUMA node(s); avx2
- RAM: 499 GiB
- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic
- Python 3.12.14, torch 2.14.1+cu130 (CUDA 13.0), FlashInfer 0.7.5.post1; CUDA toolkit 13.1
- checkpoint: model.safetensors.index.json sha256 `74b0686a3d28`

## Checks

| check | result | detail |
|---|---|---|
| answer | pass | 233 characters |
| tool calls | pass | 4 of 4 passed |
| NLL | pass | served 0.7183, minus reference -0.0002, SE 0.0040 over 24 pieces (z -0.06); mean \|diff\| a token 0.1207; 665 of 11496 tokens identical |
| prefix cache | pass | first 32.5 s, again 6.0 s with 34816 of 35000 tokens from the cache |
| first token | pass | first token: 10 of 10 pairs agree with the prompt-logprob path |

## Measured

- server up after 1032 s; hot slots at the first lend: 251
```
decode median: 24.5 tok/s
prefill, first 35000-token prompt: 35.06 s = 998 tok/s
prefill, second 35000-token prompt: 32.83 s = 1066 tok/s
decode, Chinese prose: 1024 tokens in 50.9 s = 20.1 tok/s
decode, English prose: 1024 tokens in 55.3 s = 18.5 tok/s
decode, English technical prose: 1024 tokens in 63.9 s = 16.0 tok/s
decode, math: 832 tokens in 45.8 s = 18.2 tok/s
decode, JSON: 1024 tokens in 58.3 s = 17.6 tok/s
decode, Python code: 1024 tokens in 65.9 s = 15.5 tok/s
```

## Launch

```
profile auto: DeepseekV41ForCausalLM, experts MXFP4 (packed weights I8, block scales F8_E8M0), stream group 4
deepseek-v41-flash-1017 tp 1: hot 1 per layer (plan 1), chunk 40960, threads 30 on nodes [0], context 1048576 (pool = context), KV fp8, static 1.0 of the card
[yuzuri-features] 36 hooks on, 0 the tree's own, 0 off, 0 gone, 7 idle 
```
