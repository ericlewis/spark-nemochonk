# spark-nemochonk

**Fast, reproducible inference for `mistralai/NemoChonk-Flash-422B-A24B-Preview` on 2×, 4×, or 8× NVIDIA DGX Sparks (`aarch64` GB10, SM 12.1) over 200GbE RoCEv2.**

- **8× Sparks (`--preset champion`, `1M` ctx):** **`128.8–149.2 tok/s`** single-user · **`304.9 tok/s`** `c=4` (`79.7`/user!) · **`423.0 tok/s`** `c=8` (`57.6`/user; peak `R5c`: `457.6`) · **`0.146s`** TTFT · **`5.83M` KV tokens (`5.56×`)** + **persistent local-NVMe Tier-2 KV (`15.1×` faster cross-restart reload, `37.3 GB/s` agg!)** + **`9.7×` branching prefix cache** + **`8.0×` `/v1/messages` inline-system preservation** *(`fast-v17` @ permanent `2418 MHz`)*
- **2× Sparks (`--preset champion`, `262k` ctx):** **`53.8–60.3 tok/s`** single-user · **`126.9 tok/s`** `c=4` (`33.3`/user) · **`205.3 tok/s`** `c=8` (`27.2`/user) · **`665k` KV tokens (`2.54×`)** · **`15.8s` cold 7.3k TTFT** — *zero offline calibration*
- **Same quality bar everywhere:** **`49/50` GSM8K-50** (`effort=low`) · **`17/17` functional checks** (1st try) · **`3/3` quality gate**
- **Upstream contribution:** [`vllm-project/vllm#75713`](https://github.com/vllm-project/vllm/pull/75713) (`MistralLarge5: implement compute_logits_local for batch-sharded sampling`)

---

## Performance at a Glance

| Metric | Stock `4×` BF16 | `tonyd2wild` `4×` Default (MTP 3) | **Our `2×` Champion (`Q2`)** | **Our `4×` (`J4a`)** | **Our `8×` MXFP4 (`O2`)** | **Our `8×` Champion (`R8b`, `fast-v17`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Launch command** | — | — | **`tp2 --preset champion`** | `tp4 --preset lossless` | `tp8 --preset lossless` | **`tp8 --preset champion`** |
| **Context / KV pool** | `1M` / `2.97M` | `1M` / `3.39M` (`3.24×`) | **`262k` / `665k` (`2.54×`)** | `256k` / `~3.08M` | `1M` / `3.74M` (`3.57×`) | **`1M` / `5.83M` (`5.56×`) + NVMe Tier-2** |
| **Weights / rank** | `63.95 GiB` | `60.92 GiB` | **`88.03 GiB`** | `~57.1 GiB` | `33.84 GiB` | **`25.79 GiB`** |
| **GSM8K-50 (`effort=low`)** | `49/50` (`53s`) | `49/50` (`44s`) | **`49/50` (`43.4s`)** | **`49/50`** (`40.6s`) | **`49/50`** (`31.8s`) | **`49/50` (`25.3s`)** |
| **Functional / quality** | `17/17` / `5/5` | `17/17` / `5/5` | **`17/17` / `3/3`** | **`17/17`** / `3/3` | **`17/17`** / `3/3` | **`17/17` / `3/3` (LRU `6.84s`!)** |
| **`c1` decode (`t=0.3`)** | `36.2 tok/s` | `57.3 tok/s` | **`49.8 tok/s`** | `57.5 tok/s` | `77.2 tok/s` | **`126.8 tok/s`** |
| **`c1` decode (`t=1.0` prose/code)** | — | — | **`53.8–60.3 tok/s`** | `60.3–78.4` | `83.0–104.3` | **`128.8–149.2 tok/s`** |
| **`c1` e2e (`400 tok`, `t=0 / t=0.3`)** | `24.8` | `42.0` | **`48.0 / 48.7`** | `53.3 / 53.1` | `84.4 / 75.0` | **`115.8 / 121.4 tok/s`** |
| **`c1` TTFT** | `0.57 s` | `0.49 s` | **`0.192 s`** | `0.57 s` | `0.15 s` | **`0.146–0.148 s`** |
| **`c4` combined (`t=0.3` / `t=1.0`)** | `48.2` | `71.5` | **`109.5 / 126.9`** | `116.9 / 122.3` | `170.9 / 182.5` | **`272.4 / 304.9 tok/s`** |
| **`c8` combined (`t=1.0`)** | — | — | **`205.3 tok/s` (`27.2`/user)** | `199.3` | `275.0` | **`423.0 tok/s` (`57.6`/user)** *(peak `R5c`: `457.6`)* |
| **vs `tonyd2wild` `4×` Default** | `0.63×` `c1` | baseline | **`1.77×` `c4`** on 2 nodes | **`1.63×` `c4`** on 4 nodes | **`1.35×` `c1` / `2.39×` `c4`** | **`2.21×` `c1` / `3.81–4.26×` `c4` / `3.4×` TTFT** |
| **vs Stock `4×` BF16** | baseline | `1.58×` `c1` | **`1.38×` `c1` / `2.63×` `c4`** on 2 nodes | **`2.43×` `c4`** on 4 nodes | **`2.13×` `c1` / `3.55×` `c4`** | **`3.50×` `c1` / `5.65–6.33×` `c4` / `3.9×` TTFT** |

Full historical progression (`Stage A` → `Stage R8b`), per-stage tables, and 3-bit MoE memory math live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Quick Start

### Prerequisites
- 2, 4, or 8 DGX Sparks (`aarch64` GB10, 128 GB unified RAM each) connected over 200GbE RoCEv2 with passwordless SSH from rank 0.
- Mistral's `nemochonk-vllm:preview` base image and `mistralai/NemoChonk-Flash-422B-A24B-Preview` downloaded in your Hugging Face cache.

### 1. Build the image (on every node)
```bash
docker build -t nemochonk-vllm:fast-v17 .
```
*(Already on an earlier `fast-v*` image? See [`docker/deltas/`](docker/deltas/) for fast incremental delta Dockerfiles.)*

### 2. Configure your cluster (on rank 0)
```bash
# 8 Sparks (switched 200GbE RoCEv2)
cp scripts/nodes.conf.tp8.example scripts/nodes.conf.tp8 && $EDITOR scripts/nodes.conf.tp8

# OR 4 Sparks:  cp scripts/nodes.conf.example scripts/nodes.conf
# OR 2 Sparks:  cp scripts/nodes.conf.tp2.example scripts/nodes.conf.tp2
```

### 3. Launch with one command
```bash
# 8-Spark champion (Stage R8b — 149 c1 / 305 c4 / 423 c8, 1M ctx, 5.83M KV + persistent NVMe Tier-2!)
./scripts/launch_tp8.sh --preset champion

# 8-Spark native MXFP4 lossless (no 3-bit requant, zero MoE pruning, 3.74M KV)
./scripts/launch_tp8.sh --preset lossless

# 4-Spark lossless (NVFP4 trunk/lm_head, zero MoE pruning)
./scripts/launch_tp4.sh --preset lossless

# 2-Spark champion (Stage Q2 — 53.8–60.3 c1 / 126.9 c4 / 205.3 c8, 665k KV at 262k ctx, zero offline cal)
./scripts/launch_tp2.sh --preset champion

# 2-Spark lossless online 3-bit (Stage Q1 — full top_k=10, exact delta=0.0, 495k KV at 262k ctx)
./scripts/launch_tp2.sh --preset lossless
```

### 4. Verify & stop
```bash
python3 scripts/quality.py --out results/quality.json
python3 scripts/eval_suite.py --out results/eval.json
python3 scripts/bench.py results/bench.json

./scripts/stop_tp8.sh   # or stop_tp4.sh / stop_tp2.sh
```

---

## Presets & Common Flags

Run `./scripts/launch_tp8.sh --help` (or `launch_tp4.sh` / `launch_tp2.sh --help`) on any clone for full usage.

| Script | Preset | Routed MoE | Spec Decode | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `launch_tp8.sh` | `champion` *(alias: `r4`)* | `int3_g64_h64`, `pad_n=128`, decode-only routed-MoE side stream | `3/4/3` dynamic, `btopk`, `5.83M` KV (`--gmu 0.72`) + NVMe Tier-2 | **Recommended daily driver** (`149.2 c1`, `304.9 c4`, `423.0 c8`, `15.1×` NVMe reload) |
| `launch_tp8.sh` | `smart` | MXFP4 (or `--moe-3bit`), `top_k=8` | `3/4/3` dynamic, gated lenient `0.6` | Balanced dynamic spec without extra pruning |
| `launch_tp8.sh` | `lossless` | Native MXFP4, `top_k=10` | `MTP=3`, exact `delta=0.0` | Maximum fidelity on 8 Sparks |
| `launch_tp8.sh` | `fast` / `turbo` | Native MXFP4, `top_k=6` | `MTP=4` / `MTP=5`, lenient `0.6` / `1.1` | Higher speed without 3-bit MoE |
| `launch_tp4.sh` | `lossless` / `fast` / `turbo` | Native MXFP4 | `MTP=3` / `4` / `5` | 4-Spark clusters (`--max-model-len 1048576 --gmu 0.79` for `1M`) |
| `launch_tp2.sh` | `champion` *(alias: `q2`)* | `int3_g64_h64`, `top_k=6`, `min_p=0.15`, `min_k=3`, `pad_n=128` | `3/4/3` dynamic, gated lenient `0.8`, `bsd` | **2-Spark record** (`205.3 c8`, `665k` KV at `262k`, `--gmu 0.85`) |
| `launch_tp2.sh` | `lossless` / `smart` / `fast` / `turbo` | `uint3_g64_h64` *(online)* | `MTP=3` / `3/4/3` / `4` / `5` | 2-Spark exact / alternate presets (`262k` ctx, default `--gmu 0.82`) |

Common overrides: `--image <tag>`, `--max-model-len <N>`, `--gmu <float>`, `--moe-3bit <fmt>`, `--no-sparknet`, `--strict-plain-chat-grammar`, `--model-dir <path>`.

### Switched-Fabric 8-Node SparkNet Notes
- Over switched 200GbE RoCEv2 (`192.168.100.0/24` + `192.168.101.0/24`), `SPARKNET_ROCE_TOPOLOGY=direct` measured **`30.4–30.9 us/AR`** across all 8 ranks (`0` errors).
- `launch_tp8.sh` sets **`SPARKNET_ROCE_TIMEOUT_MS=60000`** so cold JIT skew across 8 ranks cannot trigger a premature SparkNet trap. SparkNet 1-shot RoCE delivers **2.18×** single-user decode over NCCL ring at TP8 (`37.88 → 82.78 tok/s` in `Stage L4`).
- Plain-chat grammar skipping (`VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1`) preserves full Mistral grammars for tools and `response_format` while cutting `c=1` TTFT from `0.56s → 0.15s`.

---

## How It Works

1. **Online Quantization (zero offline calibration):**
   - Dense trunk, `lm_head`, and `routed_expert_down_proj` quantized online to **NVFP4** (`HummingNvFp4LinearKernel`); MTP draft `lm_head` to 3-bit (`uint3 g128`).
   - Routed MoE experts requantized layerwise in chunks of 32 (`VLLM_ML5_REQUANT_CHUNK=32`) into **Humming 3-bit** (`int3_g64_h64` / `uint3_g64_h64`), cutting transient peak RAM `~42 → ~2.5 GiB` (unlocking 2-Spark TP2) and dropping TP8 weights to **`25.79 GiB/rank`**.
   - Opt-in `--humming-pad-n 128` eliminates `896→1024` `w13` padding (`−1.37 GiB/rank`).
2. **Custom SM 12.1 CUDA & RoCE Stack:**
   - **SparkNet 1-shot RoCE collectives** with event-driven futex proxy wakeup and prefill busy-poll mode.
   - **`csrc/spark_sm121_ops.cu`:** Warp-cooperative FP8/BF16 GEMVs, vectorized `wide_read_rms_norm` (`4.90×`), and **SM 12.1 Programmatic Dependent Launch (PDL)** overlapping RMSNorm loads with AllReduce completion.
3. **Speculative Decoding, Sampling & Prefill:**
   - **Batch-sharded target verification + draft sampling** (`--batch-sharded-sampling`, `--batch-sharded-draft`) slashing `c=8` vocab-sampling traffic by `8×`.
   - **Smart gated lenient rejection** (`--lenient-gated`): exact `delta=0.0` on greedy, tool-call, and JSON requests; lenient margin only on unconstrained `temp>0` prose.
   - **Hybrid NVFP4 decode + `B12xMxfp8` prefill** (`--mxfp8-prefill-m 128`).
   - **Full Triton pre-warmup** (`_ml5_sparse_mqa_warmup` + `_ml5_batch_shard_warmup`, Patch `0021`) giving **`0` batch-shard cold JIT warnings**.

<details>
<summary><b>Full Patch & Kernel Inventory (`csrc/`, `patches/sparknet/`, `patches/vllm/0001–0021`)</b></summary>

### `csrc/` (`spark_sm121_ops`, SM 12.0/12.1 CUDA extension)
- `spark_sm121::fp8_linear`: Warp-cooperative SM 12.1 FP8 W8A16 GEMV for small `M` + `torch._scaled_mm` fallback.
- `spark_sm121::bf16_linear_fp32` / `bf16_linear_bf16`: Split-K BF16 GEMVs saturating GB10's 48 SMs.
- `spark_sm121::wide_read_rms_norm`: `uint4` single-CTA kernel (`4.90×`, bit-exact) with SM 12.1 PDL.

### `patches/sparknet/` (`dgx-spark-networking@0.6.0`)
- `0001-roce-proxy-event-driven-futex-wakeup.patch` — Event-driven futex proxy parking + `wake_proxies()`.
- `0002-roce-proxy-poll-busy-mode-for-large-prefill.patch` — Prefill busy-poll threshold (`SPARKNET_ROCE_PREFILL_POLL_BUSY=1`).

### `patches/vllm/`
- `0001-sparknet-oneshot-collectives.patch` — TileLang 1-shot RoCE collectives + CUDA graph capture hook.
- `0002-ml5-online-fp8-trunk.patch` — Online PTPC FP8 trunk + LM head gating.
- `0003-custom-op-fill-defaults-one-read.patch` — `_fill_defaults_one_read` in `vllm/env_override.py`.
- `0004-ml5-fp8-lmhead-fp32-logits.patch` — Quantized `lm_head` with `head_dtype=float32`.
- `0005-ml5-online-fp8-w8a16.patch` — Marlin W8A16 online FP8 path.
- `0006-ml5-sm121-fp8-gemv.patch` — `SparkSm121Fp8OnlineLinearMethod`.
- `0007-ml5-sm121-bf16-and-wideres.patch` — `VLLM_ML5_SM121_BF16_GEMV=1` + `VLLM_ML5_SM121_WIDERES=1`.
- `0008-ml5-online-4bit-humming.patch` — Online NVFP4/MXFP4 trunk/MTP/`routed_expert_down_proj`/`lm_head` linears via Humming.
- `0009-ml5-shard-routed-up-proj-fuse-ar.patch` — Shard `routed_expert_up_proj` and fuse AR with `shared_experts`.
- `0010-ml5-moe-topk-and-dynamic-pruning.patch` — Runtime `--moe-topk`, `--moe-min-p`, `--moe-min-k`.
- `0011-spec-lenient-rejection-delta.patch` — Runtime `--lenient-delta` margin.
- `0012-ml5-fast-moe-act-fused-mtp-cg-and-warmup-peak.patch` — BF16 `clamped_relu2` Triton kernel, fused MTP CG updates, `prompt_logprob` warmup trim.
- `0013-ml5-hybrid-nvfp4-b12x-prefill.patch` — Opt-in `--b12x-prefill-m` B12x W4A4 prefill dispatch.
- `0014-ml5-overlap-ar-and-fp8-gate-indexer.patch` — `--overlap-shared`, `--fp8-indexer`, `--fp8-gate`.
- `0015-ml5-mtp-fast-argmax-and-draft-lmhead.patch` — 3/2-bit online Humming MTP draft `lm_head` + `--use-local-argmax`.
- `0016-ml5-tp8-k64-nvfp4-and-shard-routed-up.patch` — `% 64 == 0` alignment unlocking `257` NVFP4 linears + `shard_routed_up` on TP8.
- `0017-ml5-parser-cache-fast-plain-chat-and-local-argmax.patch` — Cached `_build_drop_info` (`0.56s → 0.15s` TTFT), plain-chat grammar skip, `local_argmax` fix.
- `0018-ml5-hybrid-mxfp8-prefill-batch-shard-and-warmup.patch` — Hybrid `B12xMxfp8` prefill, `compute_logits_local` batch-sharded sampling, sparse-MQA warmup.
- `0019-ml5-gated-lenient-and-humming-3bit-moe.patch` — `--lenient-gated` + online Humming 3-bit MoE (`VLLM_ML5_MOE_3BIT`).
- `0020-ml5-layerwise-3bit-moe-load.patch` — Layerwise meta-device + chunked (`32`) 3-bit MoE requant, `--humming-pad-n`, `--mtp-moe-bits`, `--batch-sharded-draft`.
- `0021-ml5-batch-shard-triton-warmup.patch` — Pre-warms `_pack_sampler_output_kernel` & `_unpack_gathered_output_kernel` across all `BLOCK_SIZE` (`1..16`) & stride buckets (`0` cold batch-shard JIT warnings).
- `0022-fla-layernorm-guard-no-contig-and-pdl.patch` — Backport of `vllm#76495`: removes redundant `@input_guard` `.contiguous()` copies at `M >= 2` and enables SM 12.1 PDL in FLA `layernorm_guard.py` across all 40 GDP layers.
- `0023-ml5-gdp-fused-decode-and-b12x-prefill.patch` — Opt-in fused Triton GDP decode (`VLLM_ML5_GDP_FUSED_DECODE=1`, FP32 registers across Householder + MTP window), opt-in `b12x` CuTe-DSL GDP prefill (`VLLM_ML5_GDP_B12X_PREFILL=1`), and `b12x_swizzle_block_scale` compat for `b12x@84fa0d61`.
- `patches/b12x/` — `0001` composite-plan guard + `0002` FlashInfer PR `#11043` SM 12x UE8M0 PTX fix applied to `local-inference-lab/flashinfer@4c58f170` (`fast-v16`).
- `0024-ml5-sm121-bounded-radix-topk.patch` — Backport of `vllm#72427`: dispatches GB10/SM121 40 KiB SMEM `bounded_radix_topk` (zero workspace memset, 1 CTA/row) in `csrc/spark_sm121_bounded_radix_topk.cu`.
- `0025-ml5-humming-routed-moe-overlap.patch` — Inspired by `vllm#77274`: opt-in parallel side-stream overlap for `HummingIndexedExperts` routed MoE beside GDP/attention and shared experts (`VLLM_ML5_HUMMING_ROUTED_OVERLAP=1`), with private per-layer workspaces and fused `shard_routed_up` AllReduce.
- `0026-ml5-decode-only-routed-overlap.patch` — Gates eager side-stream routed-MoE overlap to `M <= 32` (`VLLM_ML5_HUMMING_ROUTED_OVERLAP_MAX_TOKENS`) to avoid prefill SM contention.
- `0027-ml5-anthropic-preserve-inline-system-cache.patch` — Emits inline `role="system"` reminders on `/v1/messages` in-place as `[System Reminder]` user blocks (`VLLM_ML5_PRESERVE_INLINE_SYSTEM_CACHE=1`), preventing full prefix-cache invalidation (`8.03×` turn-2 speedup).
- `0028-ml5-posix-nvme-fs-kv-offload.patch` — Adds `PosixFSOffloadingWorker` (`cudaMemcpy` + `pread`/`pwrite` with reusable thread-local buffers) and `fs_local_per_rank` to `FSOffloadingSpec` for persistent local-NVMe Tier-2 KV cache across restarts on DGX Spark without cuFile/GDS (`97.6%` external hit rate, **`15.1×` faster post-restart reload**, `37.3 GB/s` aggregate).

</details>

---

## Credits & License
- Licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Adapted & built on top of [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (`0012`), and [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark), [`getrefined/nemochonk-flash-4x-dgx-spark`](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark), [`local-inference-lab/flashinfer@84fa0d61`](https://github.com/local-inference-lab/flashinfer/commit/84fa0d61), `mistral/Mistral5-NemoChonk-Preview#15`, and `vllm-project/vllm#76495`.
