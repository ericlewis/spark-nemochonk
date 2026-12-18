# spark-nemochonk

Reproducible NVIDIA DGX Spark (`aarch64` GB10, SM 12.1) inference stack for `mistralai/NemoChonk-Flash-422B-A24B-Preview` across **4× or 8× 200GbE RoCEv2** nodes (`TP4` / switched-fabric `TP8`).

## Quick Start

1. **Build the Docker image** (`nemochonk-vllm:fast-v8`) on all participating nodes (starting from Mistral's `nemochonk-vllm:preview` base image, or incrementally from `fast-v7` via `Dockerfile.delta-v8`):
   ```bash
   docker build -t nemochonk-vllm:fast-v8 .
   ```
2. **Configure your cluster** on rank 0 (the head node):
   - For **4 Sparks (`TP4`)**:
     ```bash
     cp scripts/nodes.conf.example scripts/nodes.conf
     chmod +x scripts/launch_tp4.sh scripts/stop_tp4.sh
     ```
   - For **8 Sparks (`TP8` over switched 200GbE RoCEv2)**:
     ```bash
     cp scripts/nodes.conf.tp8.example scripts/nodes.conf.tp8
     chmod +x scripts/launch_tp8.sh scripts/stop_tp8.sh
     ```
3. **Launch (choose preset below):**
   - **8-Spark Lossless Production (`Stage L4` — `fast-v8` + Breakable CG, `257` NVFP4 linears + `shard_routed_up` (`K=192`) + `overlap-shared` + `mtp-draft-bits 3`, zero MoE pruning, `MTP=3`, `49/50` GSM8K-50 in `34.74s`, `17/17` functional, `82.78` `c1 t=0` / `87.1` prose_low / `92.6` prose_high / `89.8` code / `98.0` 4k / `157.53–158.0` `c=4` / `235.5` `c=8`, `31.68 GiB/rank`, `4.16M` KV tokens):**
     ```bash
     ./scripts/launch_tp8.sh --sm121-bf16 --sm121-wideres --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --draft-method probabilistic --reject-method block --overlap-shared --mtp-draft-bits 3
     ```
   - **8-Spark 100+ tok/s Turbo Mode (`Stage M3` — Breakable CG, `--moe-topk 6 --moe-min-p 0.25 --moe-min-k 3 --lenient-delta 1.1 --mtp-depth 5`, `49/50` GSM8K-50 in `33.07s`, `17/17` functional, `3/3` quality, `86.69` `c1 t=0` / `86.9` prose_low / `101.1` prose_high / `104.2` code / `108.6` 4k / `206.4` `c=4` / `279.1` `c=8`):**
     ```bash
     ./scripts/launch_tp8.sh --sm121-bf16 --sm121-wideres --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --overlap-shared --moe-topk 6 --moe-min-p 0.25 --moe-min-k 3 --lenient-delta 1.1 --mtp-depth 5
     ```
   - **8-Spark Batch-Throughput Fast Mode (`Stage M2` — Breakable CG, `--moe-topk 6 --lenient-delta 0.6 --mtp-depth 4`, `49/50` GSM8K-50 in `34.47s`, `17/17` functional, `80.37` `c1 t=0.3` / `91.0` code / `178.81–199.5` `c=4` / `279.3` `c=8`):**
     ```bash
     ./scripts/launch_tp8.sh --sm121-bf16 --sm121-wideres --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --overlap-shared --moe-topk 6 --lenient-delta 0.6 --mtp-depth 4
     ```
   - **8-Spark Long-Context Alternative (`Stage K1-SparkNet` — `fast-v7`, `3620ms` `c1_4k` TTFT / `106.0` `c1_4k` decode, `76.32` `c1 t=0`, `49/50` GSM8K-50 in `35.80s`, `17/17` functional):**
     ```bash
     ./scripts/launch_tp8.sh --image nemochonk-vllm:fast-v7 --sm121-bf16 --sm121-wideres --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --draft-method probabilistic --reject-method block --overlap-shared --mtp-draft-bits 3
     ```
   - **4-Spark Lossless (`Stage J4a-clean` — `fast-v7`, `NVFP4 all`, zero MoE pruning, `MTP=3`, `49/50` GSM8K-50 in `40.55s`, `17/17` functional, `57.60` `c1` / `116.89` `c=4` / `199.3` `c=8`):**
     ```bash
     ./scripts/launch_tp4.sh --sm121-bf16 --sm121-wideres --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --draft-method probabilistic --reject-method block --no-breakable-cg --compile-mode 3 --overlap-shared --mtp-draft-bits 3
     ```
     *(Pass `--max-model-len 1048576 --gpu-memory-utilization 0.79` for 1M context.)*
   - **4-Spark Turbo (`Stage H3a` — `49/50` GSM8K-50, `17/17` functional, `65.1/73.3` `c1`, `146.3` `c=4`, `219.5` `c=8`):**
     ```bash
     ./scripts/launch_tp4.sh --trunk-4bit nvfp4 --lmhead-4bit nvfp4 --shard-routed-up --sm121-bf16 --sm121-wideres --moe-topk 6 --mtp-depth 4 --draft-method probabilistic --reject-method block --lenient-delta 0.6 --no-breakable-cg --compile-mode 3
     ```
4. **Verify quality & speed:**
   ```bash
   python3 scripts/quality.py --out results/quality.json
   python3 scripts/eval_suite.py --out results/eval.json
   python3 scripts/bench.py results/bench.json
   ./scripts/stop_tp8.sh   # or ./scripts/stop_tp4.sh
   ```

### Switched-Fabric 8-Node SparkNet Notes
- Over switched 200GbE RoCEv2 (`192.168.100.0/24` + `192.168.101.0/24`), `SPARKNET_ROCE_TOPOLOGY=direct` measured **`30.4–30.9 us/AR`** across all 8 ranks (`184× AR + AG` + `500× CUDA Graph AR`, `0` errors).
- `launch_tp8.sh` sets **`SPARKNET_ROCE_TIMEOUT_MS=60000`** (`60s` instead of `10s`) so cold Triton/DeepGEMM JIT skew across 8 ranks during startup warmup cannot trigger a premature SparkNet GPU trap. Enabling SparkNet 1-shot RoCE over `--no-sparknet` (NCCL ring at TP8) delivers **2.18x** single-user decode speed (`37.88 → 82.78 tok/s` in `Stage L4`).
- Note on `--use-local-argmax`: vLLM's speculator explicitly disallows `use_local_argmax_reduction` with `draft_sample_method="probabilistic"` (requires `"greedy"`), and in `fast-v8` `--draft-method greedy --use-local-argmax` currently hits `AttributeError: 'ParallelLMHead' object has no attribute 'vocab_start_index'` in `mtp.py:449` (candidate fix for `fast-v9`).

---

## Side-by-Side Comparison vs `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`

`eval_suite.py` probes use `reasoning_effort="low"`, `max_tokens=400`, streaming SSE. `bench.py` runs use Mistral's recommended `temperature=1.0, top_p=1.0, min_p=0.005` (`comp=256`; `c1_4k` has `7,342` prompt tokens). External reference numbers are from [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark) (`--gpu-memory-utilization 0.79`, 1M context); local runs used `--gpu-memory-utilization 0.78` (`TP4`) / `0.65` (`TP8`), `256k` context.

| Metric | `tonyd2wild` Default (4×, MTP 3) | `tonyd2wild` Opt (4×, MTP 4) | **Stage J4a-clean (4× `fast-v7` Lossless)** | **Stage K1-SparkNet (8× `fast-v7` Lossless)** | **Stage L4 (LIVE 8× `fast-v8` BCG Lossless)** | **Stage M2 (8× `fast-v8` BCG `top_k=6, ld=0.6`)** | **Stage M3 (8× `fast-v8` BCG Turbo `100+`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | 49/50 (44s) | 49/50 (43s) | **49/50 (40.55s)** | **49/50 (35.80s)** | **49/50 (34.74s)** | **49/50 (34.47s)** | **49/50 (33.07s)** |
| **Functional checks** | 17/17 | 17/17 | **17/17** | **17/17** | **17/17** | **17/17** | **17/17** |
| **Smoke / `quality.py`** | 5/5 | 4/5 | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** *(re-run)* | **3/3 PASS** |
| **`c1 temp=0` decode (400 tok)** | 55.3 tok/s | 57.7 tok/s | **57.60 tok/s** | 76.32 tok/s | **82.78 tok/s** | 79.26 tok/s | **86.69 tok/s** |
| **`c1 temp=0.3` decode (400 tok)** | 57.3 tok/s | 59.5 tok/s | 57.47 tok/s | 71.33 tok/s | **78.16 tok/s** | **80.37 tok/s** | 72.54 tok/s |
| **`c1` e2e 400-tok (`t=0 / t=0.3`)** | 42.0 | 40.7 | **53.34 / 53.13** | **69.83 / 65.36** | **74.43 / 70.57** | 71.50 / **73.25** | **77.43** / 66.38 |
| **`c1` TTFT (`t=0 / t=0.3`)** | **0.49 s** | **0.50 s** | 0.57 / 0.59 s | **0.50 / 0.53 s** | 0.56 / 0.56 s | 0.56 / **0.50 s** | 0.56 / 0.52 s |
| **`c4 temp=0.3` per-user / combined** | 38.6 / 71.5 | 38.7 / 69.8 | 30.48 / **116.89** | **40.02 / 148.75** | 42.20 / 157.53 | **48.83 / 178.81** | 46.23 / 169.82 |
| **`bench.py` `c1_prose` (`low/high`, `t=1.0`)** | — | — | 60.3 / 64.5 | 76.4 / 89.0 | **87.1** / 92.6 | 86.9 / 82.3 | 86.9 / **101.1** |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | — | — | 63.6 / 78.4 | 80.0 / 106.0 | 89.8 / 98.0 | 91.0 / 89.4 | **104.2 / 108.6** |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | — | — | 122.3 / 199.3 | 148.7 / 230.7 | 158.0 / 235.5 | 199.5 / **279.3** | **206.4** / 279.1 |
| **Weights per rank** | 60.92 GiB | 60.92 GiB | ~57.1 GiB | 31.88 GiB | 31.68 GiB | **31.52 GiB** | **31.52 GiB** |
| **KV pool (tokens)** | 3,392,153 *(1M)* | 3,384,592 *(1M)* | ~3.08M *(256k)* | **4,172,458** *(256k)* | 4,163,419 *(256k, 15.88x)* | 4,113,259 *(256k)* | 4,032,937 *(256k)* |
| **Free RAM (`MemAvailable` min–max)** | 9.13 / 10.66 GiB | 9.41 / 10.91 GiB | 8.6–12 GiB | 14–23 GiB | **15–24 GiB** | **15–24 GiB** | 15–23 GiB |
| **Δ vs `tonyd2wild` Default (`c1 temp=0` decode)** | baseline *(55.3)* | +4.3% | **+4.2%** | **+38.0%** | **+49.7%** *(82.78 tok/s)* | +43.3% *(+40.3% at t=0.3)* | **+56.8%** *(86.69 tok/s)* |
| **Δ vs `tonyd2wild` Default (`c1` e2e 400-tok)** | baseline *(42.0)* | -3.1% | **+27.0%** | **+66.3%** | **+77.2%** *(74.43 tok/s)* | +70.2% *(t=0.3: 73.25)* | **+84.4%** *(77.43 tok/s)* |
| **Δ vs `tonyd2wild` Default (`c4` combined)** | baseline *(71.5)* | -2.4% | **+63.5%** | **+108.0%** | **+120.3%** *(157.53 tok/s)* | **+150.1%** *(178.81; bench: 199.5)* | **+137.5%** *(169.82; bench: 206.4)* |
| **Δ vs `tonyd2wild` Default (weights / rank)** | baseline *(60.92)* | 0 GiB | **−3.8 GiB** | **−29.04 GiB** | **−29.24 GiB** | **−29.40 GiB** | **−29.40 GiB** |

> **At a glance vs `tonyd2wild` Default (`MTP 3`):**
> - **Same 4-Spark footprint (`J4a-clean`):** **+4.2%** faster `c1` decode (**+27.0%** `c1` e2e), **+63.5%** faster `c4` combined (**199.3 tok/s** at `c8`), **−3.8 GiB/rank** weights, identical **49/50 GSM8K-50** (`40.55s`) + **17/17 functional**.
> - **Live 8-Spark `Stage L4` (`fast-v8` Lossless BCG):** **+49.7%** faster `c1 temp=0` decode (**82.78 tok/s**, **87.1–98.0 tok/s** across `bench.py` `c1`), **+77.2%** faster `c1` e2e (**74.43 tok/s**), **+120.3%** faster `c4` combined (**157.53–158.0 tok/s**, **235.5 tok/s** at `c8`), **−29.24 GiB/rank** weights (**4.16M** KV tokens, **15–24 GiB** free/Spark), with **49/50 GSM8K-50** (`34.74s`) + **17/17 functional**.
> - **8-Spark `Stage M2` (`fast-v8` BCG `top_k=6, ld=0.6, MTP=4`):** **+150.1%** faster `c4` combined (**178.81** `t=0.3` / **199.5** `bench.py`), **279.3 tok/s** at `c8`, **49/50 GSM8K-50** (`34.47s`) + **17/17 functional**.
> - **8-Spark `Stage M3` (`fast-v8` BCG Turbo `top_k=6, min_p=0.25, min_k=3, ld=1.1, MTP=5`):** **+56.8%** faster `c1 temp=0` decode (**86.69 tok/s**, breaking **`101.1 / 104.2 / 108.6 tok/s`** on `bench.py` `c1`), **+84.4%** faster `c1` e2e (**77.43 tok/s**), **206.4 tok/s** at `c4` / **279.1 tok/s** at `c8`, **49/50 GSM8K-50** (`33.07s`) + **17/17 functional**.

---

## Quality Eval Suite (`scripts/eval_suite.py`)

`eval_suite.py` verifies:
- **GSM8K-50** (`reasoning_effort="low"`, `temperature=0.0`): All Stage H, I, J, K, L, and M configs scored **`49/50`** (only problem #12, `gold=13` vs `pred=12`, identical to the MXFP8 baseline).
- **17 functional checks (`17/17`):** `basic_factual`, `streaming_sse`, `reasoning_low`, `reasoning_high`, `max_tokens_cap`, `stop_sequence`, `json_object_mode`, `json_schema_mode`, `tool_call_auto`, `tool_call_forced`, `tool_call_none`, `tool_call_multi_turn`, `tool_call_parallel`, `code_lru_5of5`, `code_merge_intervals`, `multi_step_math`, and `long_ctx_needle`.

---

## Architecture, CUDA Kernels & Patch Stack

### `csrc/` (`spark_sm121_ops`, SM 12.0/12.1 CUDA extension)
- `spark_sm121_ops.cu` / `spark_sm121_ops/__init__.py` / `setup.py`:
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
- `0008-ml5-online-4bit-humming.patch`: Online NVFP4 (`Nvfp4WeightOnlyOnlineLinearMethod`) / MXFP4 (`Mxfp4OnlineLinearMethod`) across trunk/MTP/`routed_expert_down_proj`/`lm_head` linears via `HummingNvFp4LinearKernel`, with `SparkSm121Fp8OnlineLinearMethod` fallback for `--fp8-lmhead`.
- `0009-ml5-shard-routed-up-proj-fuse-ar.patch`: Shard `MistralLatentMoE.routed_expert_up_proj` across TP ranks and fuse its partial sum with `shared_experts` into one AllReduce.
- `0010-ml5-moe-topk-and-dynamic-pruning.patch`: Runtime `--moe-topk` override and dynamic probability-cutoff pruning (`--moe-min-p`, `--moe-min-k`) in `FusedMoE`.
- `0011-spec-lenient-rejection-delta.patch`: Runtime `--lenient-delta` margin in `rejection_sampler_utils.py`.
- `0012-ml5-fast-moe-act-fused-mtp-cg-and-warmup-peak.patch`: Exact BF16 `clamped_relu2` Triton kernel (`VLLM_ML5_FAST_MOE_ACT=1`), fused multi-step MTP CUDA graph updates (`sparse_mqa.py`), and `prompt_logprob.py` `CHUNK_SIZE=128` warmup memory trim.
- `0013-ml5-hybrid-nvfp4-b12x-prefill.patch`: Opt-in `--b12x-prefill-m` B12x W4A4 prefill dispatch (kept `0` by default; Stage J4a showed dynamic per-tensor scaling regresses `long_ctx_needle`, `16/17`).
- `0014-ml5-overlap-ar-and-fp8-gate-indexer.patch`: Shared-expert / routed-MoE all-reduce overlap (`--overlap-shared`) and opt-in FP8 indexer/gate (`--fp8-indexer`, `--fp8-gate`).
- `0015-ml5-mtp-fast-argmax-and-draft-lmhead.patch`: 3-bit (`uint3 g128`) and 2-bit (`uint2 g64`) online Humming quantization for the MTP draft `lm_head` (`--mtp-draft-bits 3|2`) + local argmax hook (`--use-local-argmax`).
- `0016-ml5-tp8-k64-nvfp4-and-shard-routed-up.patch`: Relax `aligned_4bit` (`mxfp4_routed_experts.py`) and `MistralLatentMoE._shard_routed_up` (`moe.py`) from `% 128 == 0` to `% 64 == 0`, unlocking NVFP4 on all 40 GDP `self_attn.o_proj` layers (`217 → 257` NVFP4 linears) plus `shard_routed_up` (`1536/8 = 192`) and `overlap_shared` on 8-Spark TP8.

---

## Full Benchmark Progression (`bench.py`, `temp=1.0`, TP4 & TP8)

| Stage | `c1_prose_low` (TTFT) | `c1_prose_high` | `c1_code` | `c1_4k` (TTFT) | `c4_short` | `c8_short` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`preview`, 4×) | 23.7 (693.5ms) | 25.9 | 24.8 | 30.9 (5410.4ms) | 63.8 | 90.9 |
| Stage A (`fast-v1`, 4×, SparkNet + `OMP=1`) | 26.3 (656.9ms) | 29.2 | 27.9 | 36.4 (4317.8ms) | 74.7 | 124.3 |
| Stage D4b (Marlin FP8 W8A16 + compile, `MTP=2`, 4×) | 42.1 (584.3ms) | 44.5 | 41.0 | 47.4 (4178.4ms) | 110.9 | 162.2 |
| Stage F2-Hybrid (`--w8a16 --sm121-bf16 --sm121-wideres`, 4×) | 45.0 (605.0ms) | 46.5 | 45.2 | 53.2 (4220.2ms) | 105.1 | 167.1 |
| Stage G2 (`fast-v5`, NVFP4 all, `MTP=2`, 4×) | 59.4 (570.8ms) | 61.1 | 56.5 | 71.2 (3707.6ms) | 120.8 | 192.5 |
| Stage I1 (`fast-v6`, Lossless NVFP4 all, `prob+block`, `MTP=3`, 4×) | 60.4 (571.8ms) | 61.9 | 67.2 | 78.3 (3419.0ms) | 121.1 | 191.6 |
| Stage H3a (`fast-v6`, `top_k=6, ld=0.6`, `MTP=4`, 4×) | 65.1 (558.7ms) | 70.8 | 73.3 | 81.3 (3397.4ms) | 146.3 | 219.5 |
| Stage J4a-clean (`fast-v7` 4× Lossless: `overlap-shared`, `db=3`) | 60.3 (565.9ms) | 64.5 | 63.6 | 78.4 (4215.0ms) | 122.3 | 199.3 |
| Stage J4b (`fast-v7` 4×: `overlap-shared`, `db=2`, `fp8gi`) | 57.3 (566.8ms) | 66.1 | 66.2 | 76.3 (4478.4ms) | 124.2 | 188.8 |
| Stage K1-NCCL (`fast-v7` 8× `--no-sparknet`, Lossless) | 39.7 (606.3ms) | 40.2 | 40.5 | 52.1 (3675.9ms) | 88.5 | 138.3 |
| Stage K1-SparkNet (8× `fast-v7` + SparkNet Lossless) | 76.4 (558.2ms) | 89.0 | 80.0 | **106.0** (3620.6ms) | 148.7 | 230.7 |
| Stage K2-SparkNet (8× `fast-v7` + SparkNet `top_k=6, ld=0.6`) | 80.2 (571.8ms) | **98.6** | 79.8 | **107.0** (3164.4ms) | 174.8 | **251.5** |
| Stage L1 (`fast-v8` 8× `compile=3`, `257` NVFP4, `shard_routed_up`, `db=2`) | 74.6 (559.5ms) | 85.7 | 87.1 | 89.4 (5006.6ms) | 148.2 | 226.5 |
| Stage L2 (`fast-v8` 8× `compile=3`, Lossless `MTP=4`) | 64.8 (554.3ms) | 68.0 | 72.9 | 83.3 (5022.4ms) | 153.1 | 217.4 |
| Stage L3 (`fast-v8` 8× `compile=3`, `top_k=6, ld=0.6`, `MTP=4`) | 84.9 (550.4ms) | 88.5 | 88.3 | 94.6 (4065.0ms) | **187.8** | 250.6 |
| **Stage L4 (LIVE — 8× `fast-v8` BCG Lossless: `257` NVFP4, `shard_routed_up`, `db=3`)** | **87.1** (519.2ms) | 92.6 | 89.8 | 98.0 (4893.8ms) | 158.0 | 235.5 |
| Stage M1 (`fast-v8` 8× BCG Lossless: `greedy draft, db=2, fp8-indexer, fp8-gate`) | 80.1 (538.2ms) | 79.9 | 85.1 | 103.3 (5077.8ms) | 149.0 | 218.6 |
| Stage M2 (`fast-v8` 8× BCG Fast: `L4 base + top_k=6, ld=0.6, MTP=4`) | 86.9 (552.5ms) | 82.3 | 91.0 | 89.4 (4556.5ms) | 199.5 | **279.3** |
| **Stage M3 (`fast-v8` 8× BCG Turbo: `L4 base + top_k=6, min_p=0.25, min_k=3, ld=1.1, MTP=5`)** | 86.9 (562.6ms) | **101.1** | **104.2** | **108.6** (4567.6ms) | **206.4** | 279.1 |

Cumulative speedup Baseline (4× `preview`) → **Stage L4** (Lossless) / **Stage M2 & M3** (`top_k=6`):
`3.68x` prose-low · `3.58x–3.90x` prose-high · `3.62x–4.20x` code · `3.17x–3.51x` 4k · `2.48x–3.24x` `c=4` · `2.59x–3.07x` `c=8`.

---

## Credits & License
- Licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Adapted & built on top of [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (`0012`), and [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark).
