# spark-nemochonk

Reproducible NVIDIA DGX Spark (`aarch64` GB10, SM 12.1) inference stack for `mistralai/NemoChonk-Flash-422B-A24B-Preview` across 4× 200GbE RoCEv2 nodes (TP4).

## Quick Start

1. **Build the Docker image** on all 4 nodes (starting from Mistral's `nemochonk-vllm:preview` base image):
   ```bash
   docker build -t nemochonk-vllm:fast-v6 .
   ```
2. **Configure your 4-node cluster** on rank 0 (the head node):
   ```bash
   cp scripts/nodes.conf.example scripts/nodes.conf
   # Edit FABRIC IPs, SSH targets, RoCE subnets, and Hugging Face cache paths
   chmod +x scripts/launch_tp4.sh scripts/stop_tp4.sh
   ```
3. **Launch (choose preset below):**
   - **Lossless Production (`Stage I1` — `NVFP4 all`, zero MoE pruning, `MTP=3`, `49/50` GSM8K-50, `17/17` functional):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --sm121-bf16 --sm121-wideres --mtp-depth 3 --draft-method probabilistic --reject-method block --no-breakable-cg --compile-mode 3
     ```
     *(Pass `--max-model-len 1048576 --gpu-memory-utilization 0.79` for 1M context.)*
   - **Lossless `FP8 lm_head` Variant (`Stage I2` — `NVFP4 trunk + FP8 lm_head`, `MTP=3`, `49/50` GSM8K-50, `17/17` functional):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --fp8-lmhead --shard-routed-up --sm121-bf16 --sm121-wideres --mtp-depth 3 --draft-method probabilistic --reject-method block --no-breakable-cg --compile-mode 3
     ```
   - **Fast `top_k=6` (`Stage H2` — `88.0 tok/s` 4k, `135.6 / 216.3 tok/s` `c4/c8`, `49/50` GSM8K-50, `17/17` functional):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --sm121-bf16 --sm121-wideres --moe-topk 6 --mtp-depth 4 --draft-method probabilistic --reject-method block --no-breakable-cg --compile-mode 3
     ```
   - **Turbo (`Stage H3a` — `49/50` GSM8K-50, `17/17` functional, up to `65.1/73.3` `c1`, `146.3` `c4`, `219.5` `c8`):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --sm121-bf16 --sm121-wideres --moe-topk 6 --mtp-depth 4 --draft-method probabilistic --reject-method block --lenient-delta 0.6 --no-breakable-cg --compile-mode 3
     ```
   - **Max Single-User Turbo (`Stage H3b` — `49/50` GSM8K-50, `17/17` functional, `63.8` `c1 temp=0`, `74.0` code):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --sm121-bf16 --sm121-wideres --moe-topk 6 --moe-min-p 0.25 --moe-min-k 3 --mtp-depth 5 --draft-method probabilistic --reject-method block --lenient-delta 1.1 --no-breakable-cg --compile-mode 3
     ```
4. **Verify quality & speed:**
   ```bash
   python3 scripts/quality.py --out results/quality.json
   python3 scripts/eval_suite.py --out results/eval.json
   python3 scripts/bench.py results/bench.json
   ./scripts/stop_tp4.sh
   ```

---

## Side-by-Side Comparison vs `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`

`eval_suite.py` probes use `reasoning_effort="low"`, `max_tokens=400`, streaming SSE. `bench.py` runs use Mistral's recommended `temperature=1.0, top_p=1.0, min_p=0.005` (`comp=256`; `c1_4k` has `7,342` prompt tokens). External reference numbers are from [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark) (`--gpu-memory-utilization 0.79`, 1M context); local runs used `--gpu-memory-utilization 0.78`, `256k` context.

| Metric | `tonyd2wild` Default (MTP 3) | `tonyd2wild` Opt (MTP 4) | **Stage I1 (Lossless NVFP4 all, MTP 3)** | Stage I2 (NVFP4 trunk + FP8 head, MTP 3) | Stage H2 (`top_k=6`, MTP 4) | Stage H3a (`top_k=6, ld=0.6`, MTP 4) | Stage H3b (`top_k=6, mp=0.25, ld=1.1`, MTP 5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | 49/50 (44s) | 49/50 (43s) | **49/50 (41.4s)** | **49/50 (41.6s)** | **49/50 (39.9s)** | **49/50 (36.4s)** | **49/50 (35.2s)** |
| **Functional checks** | 17/17 | 17/17 | **17/17** | **17/17** | **17/17** | **17/17** | **17/17** |
| **Smoke / `quality.py`** | 5/5 | 4/5 | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **`c1 temp=0` decode (400 tok)** | 55.3 tok/s | 57.7 tok/s | **57.6 tok/s** | 55.1 tok/s | 56.0 tok/s | **63.1 tok/s** | **63.8 tok/s** |
| **`c1 temp=0.3` decode (400 tok)** | 57.3 tok/s | 59.5 tok/s | 55.1 tok/s | 51.9 tok/s | 58.1 tok/s | **59.5 tok/s** | **60.8 tok/s** |
| **`c1` e2e 400-tok (`t=0 / t=0.3`)** | 42.0 | 40.7 | **53.4 / 51.2 tok/s** | **50.9 / 48.3 tok/s** | **52.4 / 53.8 tok/s** | **58.0 / 55.1 tok/s** | **58.5 / 56.3 tok/s** |
| **`c1` TTFT (`t=0 / t=0.3`)** | **0.49 s** | **0.50 s** | 0.57 / 0.57 s | 0.61 / 0.59 s | 0.52 / 0.57 s | 0.57 / 0.56 s | 0.58 / 0.54 s |
| **`c4 temp=0.3` per-user / combined** | **38.6** / 71.5 | **38.7** / 69.8 | 30.0 / **115.1** *(119.9 sum, 104.0 e2e)* | 29.1 / **110.3** *(116.3 sum, 100.3 e2e)* | 34.6 / **131.5** *(138.4 sum, 118.3 e2e)* | 36.9 / **137.0** *(147.5 sum, 122.7 e2e)* | 36.4 / **134.9** *(145.8 sum, 121.4 e2e)* |
| **`bench.py` `c1_prose` (`low/high`, `t=1.0`)** | — | — | **60.4 / 61.9** | 59.5 / 60.2 | 61.0 / 63.8 | **65.1 / 70.8** | 62.5 / 68.5 |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | — | — | **67.2 / 78.3** | 61.2 / 67.6 | **66.2 / 88.0** | 73.3 / 81.3 | **74.0 / 84.9** |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | — | — | **121.1 / 191.6** | 121.2 / 189.8 | 135.6 / 216.3 | **146.3 / 219.5** | 146.3 / 215.3 |
| **Weights per rank** | 60.92 GiB | 60.92 GiB | **57.18 GiB** | 57.33 GiB | 57.21 GiB | 57.21 GiB | 57.24 GiB |
| **KV pool (tokens)** | **3,392,153** *(1M)* | **3,384,592** *(1M)* | 3,091,032 *(256k)* | 3,056,047 *(256k)* | 3,017,101 *(256k)* | 3,013,677 *(256k)* | 2,905,790 *(256k)* |
| **Free RAM (`MemAvailable` idle / post-eval)** | 9.13 / 10.66 GiB | 9.41 / 10.91 GiB | **9.27–13.26** / 7.8–11 GiB | **9.21–13.28** / 7.8–11 GiB | **9.04–13.10** / 7.6–11 GiB | **9.26–13.27** / 7.8–11 GiB | **9.29–13.30** / 7.9–11 GiB |
| **Δ vs `tonyd2wild` Default (`c1 temp=0` decode)** | baseline *(55.3)* | +4.3% | **+4.2%** | -0.4% | **+1.3%** | **+14.1%** | **+15.4%** |
| **Δ vs `tonyd2wild` Default (`c1` e2e 400-tok)** | baseline *(42.0)* | -3.1% | **+27.1%** *(t=0)* | **+21.2%** *(t=0)* | **+24.8%** *(t=0)* | **+38.1%** *(t=0)* | **+39.3%** *(t=0)* |
| **Δ vs `tonyd2wild` Default (`c4` combined)** | baseline *(71.5)* | -2.4% | **+61.0%** | **+54.3%** | **+83.9%** | **+91.6%** | **+88.7%** |
| **Δ vs `tonyd2wild` Default (weights / rank)** | baseline *(60.92)* | 0 GiB | **-3.74 GiB** | **-3.59 GiB** | **-3.71 GiB** | **-3.71 GiB** | **-3.68 GiB** |

> **At a glance vs `tonyd2wild` Default (`MTP 3`):** up to **+15.4%** faster 1-user `temp=0` decode (**+39.3%** 1-user e2e), up to **+91.6%** faster 4-user combined throughput, **−3.74 GiB/rank** lower weight memory, and identical **49/50 GSM8K-50** + **17/17 functional** accuracy.

---

## Quality Eval Suite (`scripts/eval_suite.py`)

`eval_suite.py` verifies:
- **GSM8K-50** (`reasoning_effort="low"`, `temperature=0.0`): All five tested Stage H/I configs scored **`49/50`** (only problem #12, `gold=13` vs `pred=12`, identical to the MXFP8 baseline).
- **17 functional checks (`17/17`):** `basic_factual`, `streaming_sse`, `reasoning_low`, `reasoning_high`, `max_tokens_cap`, `stop_sequence`, `json_object_mode`, `json_schema_mode`, `tool_call_auto`, `tool_call_forced`, `tool_call_none`, `tool_call_multi_turn`, `tool_call_parallel`, `code_lru_5of5`, `code_merge_intervals`, `multi_step_math`, and `long_ctx_needle`.

---

## Architecture, CUDA Kernels & Patch Stack

### `csrc/` (`spark_sm121_ops`, SM 12.0/12.1 CUDA extension)
- `spark_sm121::fp8_linear`: Warp-cooperative SM 12.1 FP8 W8A16 GEMV (`__ldcg`, intrinsic FP8 E4M3 decode, FP32 accumulation) for small `M` + `scaled_fp8_quant` / `torch._scaled_mm` fallback for larger `M`.
- `spark_sm121::bf16_linear_fp32` & `spark_sm121::bf16_linear_bf16`: Split-K BF16 GEMV saturating GB10's 48 SMs for small unquantized GEMMs (`mlp.gate`, `w_decay_beta`, `indexer.wq_b`, `indexer.wk_weights_proj`).
- `spark_sm121::wide_read_rms_norm`: Vectorized (`uint4` / 128-bit) single-CTA CUDA kernel replacing Triton `_fused_wide_read_rms_norm_kernel` for `num_streams=3, H<=6144, M<=16` (`4.90x` microbenchmark speedup, bit-exact).

### `patches/sparknet/` (`dgx-spark-networking@0.6.0`)
- `0001-roce-proxy-event-driven-futex-wakeup.patch`: Event-driven futex proxy parking + `wake_proxies()`.
- `0002-roce-proxy-poll-busy-mode-for-large-prefill.patch`: Prefill busy-poll threshold (`SPARKNET_ROCE_PREFILL_POLL_BUSY=1`).

### `patches/vllm/`
- `0001-sparknet-oneshot-collectives.patch`: TileLang one-shot RoCE collectives (`SPARKNET_ONESHOT`) on `tp` group (`all_reduce`, `all_gather`, `reduce_scatter`) + CUDA graph capture hook.
- `0002-ml5-online-fp8-trunk.patch`: Online PTPC FP8 trunk + LM head gating (`VLLM_ML5_ONLINE_FP8_TRUNK=1`, `VLLM_ML5_ONLINE_FP8_LMHEAD=1`).
- `0003-custom-op-fill-defaults-one-read.patch`: Port of `spark-ds41f` `_fill_defaults_one_read` in `vllm/env_override.py`.
- `0004-ml5-fp8-lmhead-fp32-logits.patch`: Quantized `lm_head` with `head_dtype=float32` in `LogitsProcessor._apply_head`.
- `0005-ml5-online-fp8-w8a16.patch`: Marlin W8A16 online FP8 path (`VLLM_ML5_ONLINE_FP8_W8A16=1`).
- `0006-ml5-sm121-fp8-gemv.patch`: `SparkSm121Fp8OnlineLinearMethod` (`VLLM_ML5_SM121_GEMV=1`).
- `0007-ml5-sm121-bf16-and-wideres.patch`: `VLLM_ML5_SM121_BF16_GEMV=1` + `VLLM_ML5_SM121_WIDERES=1`.
- `0008-ml5-online-4bit-humming.patch`: Online NVFP4 (`Nvfp4WeightOnlyOnlineLinearMethod`) / MXFP4 (`Mxfp4OnlineLinearMethod`) across all `257 + 8` trunk/MTP/`routed_expert_down_proj`/`lm_head` linears via `HummingNvFp4LinearKernel`, with `SparkSm121Fp8OnlineLinearMethod` fallback for `--fp8-lmhead`.
- `0009-ml5-shard-routed-up-proj-fuse-ar.patch`: Shard `MistralLatentMoE.routed_expert_up_proj` (`[5632, 1536] → [5632, 384]/rank`) across TP ranks and fuse its partial sum with `shared_experts` into one AllReduce.
- `0010-ml5-moe-topk-and-dynamic-pruning.patch`: Runtime `--moe-topk` override and dynamic probability-cutoff pruning (`--moe-min-p`, `--moe-min-k`) in `FusedMoE`.
- `0011-spec-lenient-rejection-delta.patch`: Runtime `--lenient-delta` margin in `rejection_sampler_utils.py`.
- `0012-ml5-fast-moe-act-fused-mtp-cg-and-warmup-peak.patch`: Exact BF16 `clamped_relu2` Triton kernel (`VLLM_ML5_FAST_MOE_ACT=1`), fused multi-step MTP CUDA graph updates (`sparse_mqa.py`), and `prompt_logprob.py` `CHUNK_SIZE=128` warmup memory trim.

---

## Full Benchmark Progression (`bench.py`, `temp=1.0`, TP4)

| Stage | `c1_prose_low` (TTFT) | `c1_prose_high` | `c1_code` | `c1_4k` (TTFT) | `c4_short` | `c8_short` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`preview`) | 23.7 (693.5ms) | 25.9 | 24.8 | 30.9 (5410.4ms) | 63.8 | 90.9 |
| Stage A (`fast-v1`, SparkNet + `OMP=1`) | 26.3 (656.9ms) | 29.2 | 27.9 | 36.4 (4317.8ms) | 74.7 | 124.3 |
| Stage D4b (Marlin FP8 W8A16 + compile, `MTP=2`) | 42.1 (584.3ms) | 44.5 | 41.0 | 47.4 (4178.4ms) | 110.9 | 162.2 |
| Stage F2-Hybrid (`--w8a16 --sm121-bf16 --sm121-wideres`) | 45.0 (605.0ms) | 46.5 | 45.2 | 53.2 (4220.2ms) | 105.1 | 167.1 |
| Stage G2 (`fast-v5`, NVFP4 all, `MTP=2`) | 59.4 (570.8ms) | 61.1 | 56.5 | 71.2 (3707.6ms) | 120.8 | 192.5 |
| Stage G2b (`fast-v5`, MXFP4 all, `MTP=2`) | 56.2 (572.6ms) | 61.6 | 60.4 | 66.9 (3690.1ms) | 124.6 | 191.4 |
| **Stage I1 (Lossless NVFP4 all, `prob+block`, `MTP=3`)** | **60.4** (571.8ms) | **61.9** | **67.2** | **78.3** (3419.0ms) | **121.1** | **191.6** |
| Stage I2 (NVFP4 trunk + FP8 `lm_head`, `MTP=3`) | 59.5 (561.7ms) | 60.2 | 61.2 | 67.6 (3490.5ms) | 121.2 | 189.8 |
| Stage H2 (`top_k=6`, `prob+block`, `MTP=4`) | 61.0 (577.4ms) | 63.8 | 66.2 | **88.0** (3404.3ms) | 135.6 | 216.3 |
| Stage H3a (`top_k=6, lenient-delta=0.6`, `MTP=4`) | **65.1** (558.7ms) | **70.8** | 73.3 | 81.3 (3397.4ms) | **146.3** | **219.5** |
| Stage H3b (`top_k=6, min_p=0.25, ld=1.1`, `MTP=5`) | 62.5 (578.9ms) | 68.5 | **74.0** | 84.9 (3314.9ms) | **146.3** | 215.3 |

Cumulative speedup Baseline → **Stage I1** (Lossless) / **Stage H3a/b** (Turbo):
`2.55x–2.75x` single-user prose · `2.71x–2.98x` code · `2.53x–2.85x` 4k · `1.90x–2.29x` `c=4` · `2.11x–2.41x` `c=8`.

---

## Credits & License
- Licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Adapted & built on top of [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (`0012`), and [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark).
