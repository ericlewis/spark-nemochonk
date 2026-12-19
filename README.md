# spark-nemochonk

Reproducible NVIDIA DGX Spark (`aarch64` GB10, SM 12.1) inference stack for `mistralai/NemoChonk-Flash-422B-A24B-Preview` across **2×, 4×, or 8× 200GbE RoCEv2** nodes (`TP2` / `TP4` / switched-fabric `TP8`).

> **Upstream PR:** [`vllm-project/vllm#75713`](https://github.com/vllm-project/vllm/pull/75713) — `[Model] MistralLarge5: implement compute_logits_local for batch-sharded sampling`.

## Quick Start

1. **Build the Docker image** (`nemochonk-vllm:fast-v13`) on all participating nodes (starting from Mistral's `nemochonk-vllm:preview` base image, or incrementally from `fast-v12` via `Dockerfile.delta-v13`):
   ```bash
   docker build -t nemochonk-vllm:fast-v13 .
   ```
2. **Configure your cluster** on rank 0 (the head node):
   - For **2 Sparks (`TP2` — online 3-bit `uint3_g64_h64`, zero offline calibration!)**:
     ```bash
     cp scripts/nodes.conf.tp2.example scripts/nodes.conf.tp2
     chmod +x scripts/launch_tp2.sh scripts/stop_tp2.sh
     ```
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
   - **8-Spark 1M-Context Production Champion (`Stage R4` — `fast-v13` All-In `int3_g64_h64`, `top_k=6`, `min_p=0.15`, `min_k=3`, gated lenient `0.8`, `fp8-gate`, `fp8-indexer`, `mdb=3`, `3/4/3` dynamic spec, `--humming-pad-n 128`, `--batch-sharded-draft`, keeping `int3_g64_h64` on MTP layer 52; `49/50` GSM8K-50 in `26.12s`, `17/17` 1st-try functional, `3/3` quality, `0` batch-shard JIT warnings, `111.03` `c1 t=0.3` / `117.4` prose_low / `127.4` prose_high / `123.9` code / `124.5` 4k / `236.22–261.8` `c=4` / **`402.7` `c=8`**, `25.79 GiB/rank`, `4.69M` KV / `4.47x` at 1M):**
     ```bash
     ./scripts/launch_tp8.sh --preset smart \
       --moe-3bit int3_g64_h64 \
       --moe-topk 6 --moe-min-p 0.15 --moe-min-k 3 \
       --lenient-delta 0.8 --lenient-gated \
       --fp8-gate --fp8-indexer \
       --humming-pad-n 128 \
       --batch-sharded-draft
     ```
   - **2-Spark 262k-Context (`Stage Q1` — `fast-v12` layerwise chunked `uint3_g64_h64`, `49/50` GSM8K-50 in `56.37s`, `17/17` 1st-try functional, `3/3` quality, `37.99` `c1 t=0` / `79.16–94.1` `c=4` / `137.5` `c=8`, `89.79 GiB/rank`, `495,794` KV tokens / `1.89x` at `262k`):**
     ```bash
     ./scripts/launch_tp2.sh --preset lossless   # pass --gmu 0.82 for extra OS headroom
     ```
   - **8-Spark Full-Routing `top_k=10` 3-Bit (`Stage P2` — `fast-v11`/`v12`, exact `lenient_delta=0.0`, `MTP=3`, `49/50` GSM8K-50 in `29.70s`, `17/17` 1st-try functional):**
     ```bash
     ./scripts/launch_tp8.sh --preset lossless --moe-3bit uint3_g64_h64
     ```
   - **8-Spark Peak Batch-Throughput Mode (`Stage P3` — `fast-v11 --preset smart --moe-3bit uint3_g64_h64`: `--dynamic-spec` `5/4/3`, smart gated lenient `0.6`, `top_k=8`, `49/50` GSM8K-50 in `28.23s`, `17/17` 1st-try functional, `225.1` `c=4` / `323.2` `c=8` records, `4.00M` KV tokens / `3.82x` at 1M):**
     ```bash
     ./scripts/launch_tp8.sh --preset smart --moe-3bit uint3_g64_h64
     ```
   - **8-Spark Native-MXFP4 Lossless Mode (`Stage O2` — `fast-v10`/`v11`, zero MoE pruning, exact MXFP4 experts, `49/50` GSM8K-50 in `31.76s`, `17/17` functional, `87.07` `c1 t=0` / `170.85–182.5` `c=4` / `275.0` `c=8`, `33.84 GiB/rank`, `3.74M` KV tokens / `3.57x` at 1M):**
     ```bash
     ./scripts/launch_tp8.sh --preset lossless
     ```
   - **8-Spark Low-Temp / Local-Argmax Lossless Variant (`Stage N1b` — `49/50` GSM8K-50 in `28.87s`, `17/17` functional, `83.73` `c1 t=0`, `165.79` `c4 t=0.3`, `4.03M` KV tokens / `3.84x` at 1M):**
     ```bash
     ./scripts/launch_tp8.sh --preset lossless --draft-method greedy --reject-method block --use-local-argmax
     ```
   - **8-Spark Batch-Throughput Fast Mode (`Stage N2` — `fast-v9` 1M ctx, `--moe-topk 6 --lenient-delta 0.6 --mtp-depth 4`, `49/50` GSM8K-50 in `29.57s`, `17/17` functional, `183.35–199.9` `c=4` / `278.0` `c=8`, `90.7–112.0` `bench c1`):**
     ```bash
     ./scripts/launch_tp8.sh --preset fast
     ```
   - **8-Spark 100+ tok/s Turbo Mode (`Stage N3` — `fast-v9` 1M ctx, `--moe-topk 6 --moe-min-p 0.25 --moe-min-k 3 --lenient-delta 1.1 --mtp-depth 5`, `49/50` GSM8K-50 in `29.07s`, `16/17` initial / `17/17` on re-run, `86.51` `c1 t=0` / `83.67` e2e / `101.3` prose_high / `115.7` 4k / `185.6` `c=4` / `271.1` `c=8`):**
     ```bash
     ./scripts/launch_tp8.sh --preset turbo
     ```
     *(Pass `--max-model-len <N>`, `--gmu <float>`, or `--strict-plain-chat-grammar` to override defaults.)*
   - **4-Spark Lossless (`Stage J4a-clean` — `NVFP4 all`, zero MoE pruning, `MTP=3`, `49/50` GSM8K-50 in `40.55s`, `17/17` functional, `57.60` `c1` / `116.89` `c=4` / `199.3` `c=8`):**
     ```bash
     ./scripts/launch_tp4.sh --preset lossless
     ```
     *(Pass `--max-model-len 1048576 --gmu 0.79` for 1M context.)*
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
- Note on `--use-local-argmax` & `fast-v9` (`0017` patch): vLLM's speculator requires `draft_sample_method="greedy"` for `use_local_argmax_reduction`. Patch `0017` fixes `ParallelLMHead.shard_indices.org_vocab_start_index` in `mtp.py:449,455` (unlocking `O(2*tp_size)` draft argmax reduction in `Stage N1b`), caches `_build_drop_info` in `streaming_parser_engine.py` (cutting `MistralParser` init `69.85 → 0.07 ms` and `c=1` TTFT `0.56s → 0.15s`), and skips the redundant plain-chat Lark grammar (`VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1`, while retaining full Mistral grammar for tools & `response_format`).

---

## `fast-v13` (`Patch 0021` + `Stage R4`) & `fast-v12` (`Stage Q1` TP2, `Stage R1–R3b` TP8) — Layerwise Chunked 3-Bit Requant + Zero-JIT Batch-Shard Warmup

`nemochonk-vllm:fast-v13` adds Patch `0021` (`patches/vllm/0021-ml5-batch-shard-triton-warmup.patch`), which pre-warms `_pack_sampler_output_kernel` and `_unpack_gathered_output_kernel` inside `kernel_warmup()` across all spec-decode `BLOCK_SIZE` (`1..16`), `num_nans` (`None`/present), and `sampled_token_ids` stride specialization buckets (`==1`, general, `%16==0`). Startup warmup takes `<2 s` and **eliminates 100% of first-request batch-shard Triton JIT latency spikes** (`0` `_pack_sampler_output_kernel`/`_unpack_gathered_output_kernel` warnings on `Stage R4`).

`nemochonk-vllm:fast-v12` adds Patch `0020` (`patches/vllm/0020-ml5-layerwise-3bit-moe-load.patch`), enabling **2-Spark TP2** (`NemoChonk-Flash-422B` on just 2× 128 GB DGX Sparks with zero offline calibration!) and saving an extra **`−3.05 GiB/rank`** on TP8 (`27.16 GiB/rank` in `R2`, `25.63 GiB/rank` in `R3b`, **`4.50–4.71M` KV tokens** at 1M ctx):

- **Layerwise meta-device `Mxfp4MoEMethod` + `info.loaded_weights.clear()`:** Converts one MoE layer at a time during shard load instead of pre-allocating all 36 MXFP4 layers (`100.4 GiB/rank` TP2).
- **Chunked `requant_tensors` (chunk=32 experts, `VLLM_ML5_REQUANT_CHUNK=32`):** Cuts the single-shot 512-expert `~42 GiB` transient FP32/Hadamard peak to `~2.5 GiB` (`16.0s/shard` steady TP2 load!).
- **Opt-in Tier-2 stackers:** `--humming-pad-n 128` (`VLLM_ML5_HUMMING_PAD_N`), `--mtp-moe-bits uint2_g64_h64` (`VLLM_ML5_MTP_MOE_BITS`, layer 52 only), and `--batch-sharded-draft` (`VLLM_ML5_BATCH_SHARDED_DRAFT`, CUDA-graph-safe `all_to_all_vocab_shards` draft sampling).
- **Fixed `--preset smart`:** Defaults to `MTP_DRAFT_BITS=3; MTP_DEPTH=4; DYNAMIC_SPEC="[[1, 1, 3], [2, 4, 4], [5, 32, 3]]"`.

| Metric (`fast-v12/v13`, `1M` ctx TP8 / `262k` TP2) | **Stage Q1 (`2×` TP2 `uint3`)** | **Stage R1 (`8×` `uint3` `3/4/3`)** | **Stage R2 (`8×` `int3` `3/4/3`)** | **Stage R3a (`8×` `top_k=10`+T2)** | **Stage R3b (`8×` `R2`+T2)** | **Stage R4 (`8×` LIVE `fast-v13`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | **49/50 (56.37s)** | **49/50 (28.21s)** | **49/50 (30.80s)** | **49/50 (28.28s)** | **49/50 (25.86s)** | **49/50 (26.12s)** |
| **Functional checks** | **17/17** *(1st try)* | **17/17** *(1st try)* | **17/17** *(1st try)* | **17/17** *(1st try)* | **17/17** *(1st try)* | **17/17** *(1st try)* |
| **Quality gate (`quality.py`)** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **`c1 temp=0` decode / e2e (400 tok)** | 37.99 / 36.99 | 92.49 / 89.36 | **99.53 / 96.13** | 84.66 / 81.94 | 88.04 / 85.16 | 90.39 / 87.06 |
| **`c1 temp=0.3` decode / e2e** | 38.70 / 37.55 | 91.30 / 88.35 | 104.90 / 101.17 | 72.54 / 70.48 | 90.90 / 88.03 | **111.03 / 106.68** |
| **`c4 temp=0.3` per-user / combined** | 20.81 / 79.16 | 51.41 / 196.28 | 58.91 / 226.26 | 50.98 / 186.80 | 58.84 / 220.74 | **62.44 / 236.22** |
| **`bench.py` `c1_prose` (`low / high`, `t=1.0`)** | 38.4 / 44.0 | 99.5 / 106.7 | 116.5 / 118.9 | 85.8 / 81.0 | 95.4 / 99.9 | **117.4 / 127.4** |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | 41.6 / 52.5 | 97.2 / 119.2 | 119.7 / **134.4** | 96.8 / 104.9 | 119.8 / 104.0 | **123.9** / 124.5 |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | 94.1 / 137.5 | 214.3 / 315.7 | 243.9 / 364.7 | 189.9 / 328.1 | 229.6 / 340.5 | **261.8 / 402.7** |
| **`c1_4k` (`7.3k` tok) TTFT** | 51367.7 ms *(no MXFP8 prefill)* | 4921.9 ms | **4063.5 ms** | 4502.0 ms | 4342.1 ms | 4369.5 ms |
| **KV pool / Weights per rank** | 495,794 (`1.89x`) / 89.79 GiB | 4.43M (`4.23x`) / 27.75 GiB | 4.50M (`4.29x`) / 27.16 GiB | **4.71M (`4.49x`)** / 26.17 GiB | 4.70M (`4.48x`) / **25.63 GiB** | 4.69M (`4.47x`) / 25.79 GiB |
| **Free RAM (`MemAvailable` min–max)** | 3.7–4.4 GiB *(use `--gmu 0.82`)* | 15–23 GiB | 15–24 GiB | 15–24 GiB | 15–22 GiB | **15–24 GiB** |

> **Why `Stage R4` (`fast-v13`) is the live champion:** `Stage Q1` beats stock 4-Spark BF16 (`36.8 tok/s`) and `tonyd2wild` 4-Spark `c4` (`71.5 tok/s`) on **just 2 Sparks**. On 8 Sparks, stacking `--humming-pad-n 128 --batch-sharded-draft` onto `Stage R2` **without** `uint2_g64_h64` on MTP layer 52 kept `R2`'s draft acceptance rate while cutting `896→1024` `w13` padding (`−1.37 GiB/rank`, `+190k` KV tokens → **`4.69M` / `4.47x`** at 1M) and slashing `c=8` draft sampling RoCE/Gumbel overhead by `8×`. **`Stage R4` broke `400+ tok/s` at `c=8` (`402.7 tok/s`, `+10.4%`)**, set new records on **`c1 t=0.3` (`111.03`)**, **`c4 t=0.3` (`62.44 / 236.22`)**, **`c1_prose_low` (`117.4`)**, **`c1_prose_high` (`127.4`)**, **`c1_code` (`123.9`)**, and **`c4_short` (`261.8`)**, hit **`49/50` GSM8K-50 (`26.12s`)** + **`17/17` 1st-try functional**, and logged **`0` batch-shard `jit_monitor` warnings**.

---

## `fast-v11` (`Stage P`) — Online 3-Bit Humming MoE (`uint3_g64_h64`) & Smart Gated Lenient Rejection

`nemochonk-vllm:fast-v11` builds on `fast-v10` with Patch `0019` (`patches/vllm/0019-ml5-gated-lenient-and-humming-3bit-moe.patch`):

- **Online 3-Bit Humming Routed MoE (`--moe-3bit uint3_g64_h64`, `VLLM_ML5_MOE_3BIT`):** Requantizes all 36+1 routed MoE layers on-the-fly during load (`+24s` total load time, zero offline calibration job!) into Humming `uint3` group-64 with Hadamard-64 rotation (`HummingIndexedExperts [w=uint3, a=none]`). Supports `uint3_g64_h64`, `uint3_g64`, `uint3_g128_h64`, `uint3_g32_h64`, and `int3_g64_h64`. Cuts TP8 rank weights **`33.84 → 30.80 GiB` (`−3.04 GiB/rank`)**, expands the 1M-context KV pool **`3.74M → 4.14M` (`+400,732` tokens, `3.95x`)**, and passes **`17/17` 1st-try functional** and **`49/50` GSM8K-50** across every Stage P run.
- **Smart Per-Request Gated Lenient Rejection (`--lenient-gated`, `VLLM_SPEC_LENIENT_GATED=1`):** Passes `constrained_req_mask` (from `grammar_output.structured_output_request_ids`) into `rejection_sampler_utils.py`, forcing exact `eff_delta=0.0` on greedy (`temp==0`), tool-call, and structured JSON requests while enabling `lenient_delta=0.6` only on unconstrained `temp>0` prose.
- **`--preset smart` (TP8):** Combines `--dynamic-spec "[[1, 1, 5], [2, 4, 4], [5, 32, 3]]"`, `--lenient-gated --lenient-delta 0.6`, and conservative `--moe-topk 8`.

| Metric (8× DGX Spark, `1M` ctx, `GMU=0.65`) | `tonyd2wild` Default (4×, MTP 3) | **Stage O2 (`fast-v10` MXFP4 Lossless)** | **Stage P1 (`fast-v11` Smart MXFP4)** | **Stage P2 (`fast-v11` 3-Bit Lossless)** | **Stage P3 (`fast-v11` Smart + 3-Bit)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | 49/50 (44s) | 49/50 (31.76s) | 49/50 (29.69s) | **49/50 (29.70s)** | **49/50 (28.23s)** |
| **Functional checks** | 17/17 | **17/17** | **17/17** *(1st try)* | **17/17** *(1st try)* | **17/17** *(1st try)* |
| **Quality gate (`quality.py`)** | 5/5 smoke | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **`c1 temp=0` decode / e2e (400 tok)** | 55.3 / 42.0 | **87.07 / 84.39** | 71.12 / 69.28 | 79.84 / 77.52 | 72.94 / 71.01 |
| **`c1 temp=0.3` decode / e2e** | 57.3 / — | 77.24 / 75.01 | 73.87 / 71.53 | **88.98 / 86.19** | 71.60 / 69.78 |
| **`c4 temp=0.3` per-user / combined** | 38.6 / 71.5 | 44.76 / 170.85 | 47.32 / 179.70 | 47.12 / 180.60 | **52.19 / 192.92** |
| **`bench.py` `c1_prose` (`low / high`, `t=1.0`)** | — | 83.0 / 88.9 | 82.1 / 88.6 | **94.4 / 99.4** | 84.1 / 91.0 |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | — | 89.8 / 104.3 | 87.1 / 95.1 | **93.5 / 112.5** | **101.4 / 113.1** |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | — | 182.5 / 275.0 | 206.6 / 294.8 | 199.1 / 291.0 | **225.1 / 323.2** |
| **`c1_4k` (`7.3k` tok) TTFT** | — | 4723.3 ms | 4929.9 ms | 5037.0 ms *(warm 4438–4557)* | **4675.5 ms** *(warm 4272–4407)* |
| **KV pool (`1M` ctx) / Weights per rank** | 3.39M / 60.92 GiB | 3.74M / 33.84 GiB | 3.63M / 33.78 GiB | **4.14M (3.95x) / 30.80 GiB** | **4.00M (3.82x) / 30.74 GiB** |
| **Free RAM (`MemAvailable`)** | 9.13 / 10.66 GiB | 16–24 GiB | 16–24 GiB | **15–24 GiB** | **16–24 GiB** |

> **Dynamic-spec diagnostic (`P1`/`P3`):** Dropping to `MTP=3` at `c>=5` crushed static `MTP=4`/`5` at `c=8` (`294.8` MXFP4, **`323.2 tok/s` 3-bit MoE**). Using `MTP=5` at `c=1` under strict `eff_delta=0.0` (`LENIENT_GATED=1`) slowed `c1 t=0` (`71.1–72.9` vs `79.8–87.1` at `MTP=3`) because it paid two extra sequential MTP drafts without lenient acceptance; next refinement is `--dynamic-spec "[[1,1,3],[2,4,4],[5,32,3]]"`.

### Online Humming 3-Bit MoE Storage & 2-Spark Math (`417.1B` Routed Params)

| Format | Effective `bpw` | Total MoE | Per Spark (TP2) | Per Spark (TP8) |
| :--- | :---: | :---: | :---: | :---: |
| `mxfp4` (native) | 4.250 | 206.4 GiB | 103.2 GiB | 25.80 GiB |
| `uint3_g32` | 3.594 | 174.5 GiB | 87.3 GiB | 21.81 GiB |
| **`uint3_g64` (`P2`/`P3`)** | **3.297** | **160.1 GiB** | **80.0 GiB** *(+~9 GiB NVFP4 trunk ≈ **89 GiB/Spark**)* | **20.01 GiB** |
| `int3_g64` | 3.250 | 157.8 GiB | 78.9 GiB | 19.73 GiB |
| `uint3_g128` | 3.148 | 152.9 GiB | 76.4 GiB | 19.11 GiB |
| `int3_g128` | 3.125 | 151.7 GiB | 75.9 GiB | 18.97 GiB |
| `uint2_g64` | 2.281 | 110.8 GiB | 55.4 GiB | 13.85 GiB |

`uint3_g64_h64` fits **2× 128 GB DGX Sparks** with **~30+ GiB/Spark** left for OS + KV cache and zero offline EXL3 calibration job.

---

## `fast-v10` (`Stage O`) — SM 12.1 PDL, Hybrid `B12xMxfp8` Prefill, Batch-Sharded Sampling & Sparse-MQA Warmup

`nemochonk-vllm:fast-v10` builds on `fast-v9` with Patch `0018` (`patches/vllm/0018-ml5-hybrid-mxfp8-prefill-batch-shard-and-warmup.patch`) and SM 12.1 Programmatic Dependent Launch (`cudaLaunchKernelEx` + `cudaGridDependencySynchronize`) in `csrc/spark_sm121_ops.cu`:

- **SM 12.1 PDL in `wide_read_rms_norm` (`VLLM_ML5_SM121_PDL=1` default, `--no-pdl` to disable):** Preloads `streams`, `weight1`, and `weight2` *before* `cudaGridDependencySynchronize()` on `WRITE==true` calls so the epilogue overlaps SparkNet 1-shot All-Reduce completion.
- **Hybrid NVFP4 Decode + Block-32 `B12xMxfp8` Prefill (`--mxfp8-prefill-m 128`):** Keeps Humming NVFP4 W4A16 for all decode steps (`M < 128`) and routes `M >= 128` prefills through block-32 MXFP8 tensor cores (`+1.49 GiB/rank`, `3.74M` KV tokens / `3.57x` at 1M ctx, `17/17` `long_ctx_needle`, warm `7.3k`-token TTFT down to **`4,024–4,310 ms`** vs `4,756 ms` in `N1c`).
- **Native Batch-Sharded Sampling (`--batch-sharded-sampling`):** Implements `compute_logits_local` on `MistralLarge5ForCausalLM` and `MistralLarge5ForConditionalGeneration`, unlocking vLLM's TP-sharded draft/target verification (`+14.4%` raw drafted step throughput at `c=8`: `293.7 → 336.0 drafted/s`, `+6.4%` at `c=4`: `226.2 → 240.6 drafted/s`, `100%` lossless).
- **Sparse-MQA Triton Split-Kernel Pre-Warm:** Eliminates the `_sparse_mqa_bf16_split_kernel` runtime JIT latency spike on the first long-context prompt.

All three TP8 presets (`--preset lossless|fast|turbo`) now default to `MXFP8_PREFILL_M=128`, `BATCH_SHARDED=1`, and `SM121_PDL=1` (kept opt-in on `launch_tp4.sh` to preserve 4-Spark KV headroom).

| Metric (8× DGX Spark, `1M` ctx, `GMU=0.65`) | `tonyd2wild` Default (4×, MTP 3) | **Stage N1c (`fast-v9` Lossless)** | **Stage O1 (`fast-v10` PDL+MXFP8pre)** | **Stage O2 (`fast-v10` Lossless CHAMPION)** | **Stage O3 (`fast-v10` Fast)** | **Stage O4 (`fast-v10` Turbo)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | 49/50 (44s) | 49/50 (30.30s) | 49/50 (34.10s) | **49/50 (31.76s)** | **49/50 (28.25s)** | **49/50 (30.41s)** |
| **Functional checks** | 17/17 | **17/17** | **17/17** | **17/17** | 16/17 *(17/17 re-run)* | 16/17 *(17/17 re-run)* |
| **Quality gate (`quality.py`)** | 5/5 smoke | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **`c1 temp=0` decode / e2e (400 tok)** | 55.3 / 42.0 | 83.75 / 81.39 | 81.62 / 79.38 | **87.07 / 84.39** | **87.65 / 84.74** | **93.50 / 90.06** |
| **`c1 temp=0.3` decode / e2e** | 57.3 / — | 81.52 / 79.27 | **83.90 / 81.35** | 77.24 / 75.01 | 82.70 / 80.14 | **83.74 / 81.00** |
| **`c4 temp=0.3` per-user / combined** | 38.6 / 71.5 | 42.28 / 158.84 | 42.88 / 166.31 | **44.76 / 170.85** | **51.39 / 196.91** | 48.77 / 185.60 |
| **`bench.py` `c1_prose` (`low / high`, `t=1.0`)** | — | 87.2 / 88.2 | 90.1 / 93.4 | 83.0 / 88.9 | 91.2 / 98.5 | 90.9 / **108.4** |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | — | 86.7 / 99.4 | 91.7 / 101.9 | 89.8 / 104.3 | **105.5** / 108.3 | 82.0 / **110.5** |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | — | 177.2 / 263.8 | 177.3 / 252.8 | 182.5 / 275.0 | **215.1 / 281.9** | 199.4 / 277.6 |
| **`c1_4k` (`7.3k` tok) TTFT** | — | 4755.7 ms | 4913.8 ms *(warm 4310–4435)* | 4723.3 ms *(warm 4024–5014)* | 4552.4 ms | **4251.2 ms** |
| **KV pool (`1M` ctx) / Weights per rank** | 3.39M / 60.92 GiB | 4.00M / 32.43 GiB | 3.80M / 33.92 GiB | **3.74M / 33.84 GiB** | 3.67M / 33.77 GiB | 3.60M / 33.78 GiB |
| **Free RAM (`MemAvailable`)** | 9.13 / 10.66 GiB | 15–24 GiB | 15–24 GiB | **16–24 GiB** | 15–23 GiB | **16–24 GiB** |

> **At a glance (`Stage O` vs `tonyd2wild` Default 4×, MTP 3):**
> - **`Stage O2` (`fast-v10` 1M-ctx Lossless Champion):** **+57.5%** `c1 temp=0` decode (**87.07 tok/s**), **+100.9%** `c1` e2e (**84.39 tok/s**), **+138.9%** `c4` combined (**170.85** `t=0.3` / **182.5** `bench.py`, **275.0 tok/s** at `c8`), **104.3 tok/s** `c1_4k` lossless, **+10.4% larger 1M KV pool** (**3.74M / 3.57×**), **−27.1 GiB/rank** weights (**16–24 GiB** free/Spark), **49/50 GSM8K-50 (`31.76s`)** + **17/17 functional**.
> - **`Stage O3` (`fast-v10` Fast):** New all-time records on **GSM8K-50 (`28.25s`)**, **`c1_code` (`105.5 tok/s`)**, **`c4_short` (`215.1 tok/s`)**, **`c4 t=0.3` (`196.91 tok/s`)**, and **`c8_short` (`281.9 tok/s`)**.
> - **`Stage O4` (`fast-v10` Turbo):** **+69.1%** `c1 temp=0` decode (**93.50 tok/s** / **90.06** e2e), **108.4 tok/s** `c1_prose_high`, **110.5 tok/s** `c1_4k` (`4251.2 ms` mean TTFT).

## Side-by-Side Comparison vs `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`

`eval_suite.py` probes use `reasoning_effort="low"`, `max_tokens=400`, streaming SSE. `bench.py` runs use Mistral's recommended `temperature=1.0, top_p=1.0, min_p=0.005` (`comp=256`; `c1_4k` has `7,342` prompt tokens). External reference numbers are from [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark) (`--gpu-memory-utilization 0.79`, 1M context); local runs used `--gpu-memory-utilization 0.78` (`TP4`, `256k`) / `0.65` (`TP8`, `256k` in `K–M`, **`1M` (`1,048,576`) in `fast-v9` Stage `N`**).

| Metric | `tonyd2wild` Default (4×, MTP 3) | `tonyd2wild` Opt (4×, MTP 4) | **Stage J4a-clean (4× `fast-v7` Lossless)** | **Stage L4 (8× `fast-v8` 256k Lossless)** | **Stage N1c (LIVE 8× `fast-v9` 1M Lossless)** | **Stage N1b (8× `fast-v9` 1M `local_argmax`)** | **Stage N2 (8× `fast-v9` 1M Fast)** | **Stage N3 (8× `fast-v9` 1M Turbo)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K-50 (`effort=low`)** | 49/50 (44s) | 49/50 (43s) | 49/50 (40.55s) | 49/50 (34.74s) | 49/50 (30.30s) | **49/50 (28.87s)** | 49/50 (29.57s) | 49/50 (29.07s) |
| **Functional checks** | 17/17 | 17/17 | **17/17** | **17/17** | **17/17** | **17/17** | **17/17** | 16/17 *(17/17 re-run)* |
| **Smoke / `quality.py`** | 5/5 | 4/5 | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **`c1 temp=0` decode (400 tok)** | 55.3 tok/s | 57.7 tok/s | 57.60 tok/s | 82.78 tok/s | **83.75 tok/s** | 83.73 tok/s | 82.69 tok/s | **86.51 tok/s** |
| **`c1 temp=0.3` decode (400 tok)** | 57.3 tok/s | 59.5 tok/s | 57.47 tok/s | 78.16 tok/s | **81.52 tok/s** | 80.45 tok/s | 79.87 tok/s | 73.89 tok/s |
| **`c1` e2e 400-tok (`t=0 / t=0.3`)** | 42.0 | 40.7 | 53.34 / 53.13 | 74.43 / 70.57 | **81.39 / 79.27** | 81.24 / 78.28 | 80.25 / 77.54 | **83.67** / 71.95 |
| **`c1` TTFT (`t=0 / t=0.3`)** | 0.49 s | 0.50 s | 0.57 / 0.59 s | 0.56 / 0.56 s | **0.150 / 0.152 s** | **0.158 / 0.150 s** | 0.159 / 0.164 s | 0.168 / 0.160 s |
| **`c4 temp=0.3` per-user / combined** | 38.6 / 71.5 | 38.7 / 69.8 | 30.48 / 116.89 | 42.20 / 157.53 | 42.28 / 158.84 | 42.78 / 165.79 | **49.12 / 183.35** | 48.82 / 182.51 |
| **`c4 temp=0.3` TTFT** | 1.38 s | 1.35 s | — | 1.77 s | **0.436 s** | 0.506 s | **0.440 s** | 0.464 s |
| **`bench.py` `c1_prose` (`low/high`, `t=1.0`)** | — | — | 60.3 / 64.5 | 87.1 / 92.6 | 87.2 / 88.2 | 73.9 / 84.4 | **90.7** / 94.3 | 88.7 / **101.3** |
| **`bench.py` `c1_code` / `c1_4k` (`t=1.0`)** | — | — | 63.6 / 78.4 | 89.8 / 98.0 | 86.7 / 99.4 | 75.7 / 95.2 | 92.3 / 112.0 | **93.5 / 115.7** |
| **`bench.py` `c4_short` / `c8_short` (`t=1.0`)** | — | — | 122.3 / 199.3 | 158.0 / 235.5 | 177.2 / 263.8 | 167.4 / 256.9 | **199.9 / 278.0** | 185.6 / 271.1 |
| **Weights per rank** | 60.92 GiB | 60.92 GiB | ~57.1 GiB | **31.68 GiB** | 32.43 GiB | 32.34 GiB | 32.39 GiB | 32.42 GiB |
| **KV pool (tokens)** | 3,392,153 *(1M, 3.24x)* | 3,384,592 *(1M, 3.23x)* | ~3.08M *(256k)* | 4,163,419 *(256k)* | **4,001,453** *(1M, 3.82x)* | **4,026,164** *(1M, 3.84x)* | 3,981,789 *(1M, 3.80x)* | 3,889,407 *(1M, 3.71x)* |
| **Free RAM (`MemAvailable` min–max)** | 9.13 / 10.66 GiB | 9.41 / 10.91 GiB | 8.6–12 GiB | 15–24 GiB | 15–24 GiB | **16–24 GiB** | 15–24 GiB | 15–24 GiB |
| **Δ vs `tonyd2wild` Default (`c1 temp=0` decode)** | baseline *(55.3)* | +4.3% | **+4.2%** | +49.7% | **+51.4%** *(83.75)* | +51.4% *(83.73)* | +49.5% *(82.69)* | **+56.4%** *(86.51)* |
| **Δ vs `tonyd2wild` Default (`c1` e2e 400-tok)** | baseline *(42.0)* | -3.1% | **+27.0%** | +77.2% | **+93.8%** *(81.39)* | +93.4% *(81.24)* | +91.1% *(80.25)* | **+99.2%** *(83.67)* |
| **Δ vs `tonyd2wild` Default (`c1` / `c4` TTFT)** | baseline *(0.49 / 1.38s)* | +2% / -2% | — | +14% / +28% | **-69% / -68%** *(0.15 / 0.44s)* | **-68% / -63%** *(0.16 / 0.51s)* | **-68% / -68%** *(0.16 / 0.44s)* | **-66% / -66%** |
| **Δ vs `tonyd2wild` Default (`c4` combined)** | baseline *(71.5)* | -2.4% | **+63.5%** | +120.3% | **+122.2%** *(158.84; bench: 177.2)* | **+131.9%** *(165.79)* | **+156.4%** *(183.35; bench: 199.9)* | **+155.3%** *(182.51; bench: 185.6)* |
| **Δ vs `tonyd2wild` Default (1M KV / weights)** | baseline *(3.39M / 60.92)* | -0.01M / 0 | — | — | **+18.0% KV / −28.5 GiB** | **+18.7% KV / −28.6 GiB** | **+17.4% KV / −28.5 GiB** | **+14.7% KV / −28.5 GiB** |

> **At a glance vs `tonyd2wild` Default (`MTP 3`, 1M ctx):**
> - **Same 4-Spark footprint (`J4a-clean`):** **+4.2%** faster `c1` decode (**+27.0%** `c1` e2e), **+63.5%** faster `c4` combined (**199.3 tok/s** at `c8`), **−3.8 GiB/rank** weights, identical **49/50 GSM8K-50** (`40.55s`) + **17/17 functional**.
> - **Live 8-Spark `Stage N1c` (`fast-v9` 1M-ctx Lossless):** **Beats `tonyd2wild` on every metric** — **+51.4%** faster `c1 temp=0` decode (**83.75 tok/s**), **+93.8%** faster `c1` e2e (**81.39 tok/s**), **3.3× faster `c1` TTFT (`0.150s` vs `0.49s`)** & **3.2× faster `c4` TTFT (`0.436s` vs `1.38s`)**, **+122.2%** faster `c4` combined (**158.84** `t=0.3` / **177.2** `bench.py`, **263.8 tok/s** at `c8`), **+18.0% larger 1M KV pool** (**4.00M / 3.82×** vs **3.39M / 3.24×**), **−28.5 GiB/rank** weights (**15–24 GiB** free/Spark), with **49/50 GSM8K-50** (`30.30s` vs `44s`) + **17/17 functional**.
> - **8-Spark `Stage N1b` (`fast-v9` 1M-ctx `local_argmax`):** Fastest verified **49/50 GSM8K-50 (`28.87s`)**, **17/17 functional**, **+131.9%** `c4` combined at `t=0.3` (**165.79 tok/s**).
> - **8-Spark `Stage N2` / `N3` (`fast-v9` 1M-ctx Fast/Turbo):** **+156.4%** faster `c4` combined (**183.35** `t=0.3` / **199.9** `bench.py`, **278.0 tok/s** at `c8`) and **+99.2%** faster `c1` e2e (**83.67 tok/s**, peaking at **101.3 / 115.7 tok/s** on `bench.py` `c1`).

---

## Quality Eval Suite (`scripts/eval_suite.py`)

`eval_suite.py` verifies:
- **GSM8K-50** (`reasoning_effort="low"`, `temperature=0.0`): All Stage H, I, J, K, L, M, and N configs scored **`49/50`** (only problem #12, `gold=13` vs `pred=12`, identical to the MXFP8 baseline).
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
- `0017-ml5-parser-cache-fast-plain-chat-and-local-argmax.patch`: Cache `_build_drop_info` in `streaming_parser_engine.py` (`MistralParser` init `69.85 → 0.07 ms`, cutting `c=1` TTFT `0.56s → 0.15s`), skip redundant plain-chat Lark grammar when `VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1` (preserving tools & `response_format`), and fix `ParallelLMHead.shard_indices.org_vocab_start_index` in `mtp.py:449,455` for `--use-local-argmax`.
- `0018-ml5-hybrid-mxfp8-prefill-batch-shard-and-warmup.patch`: Hybrid NVFP4 decode (`M<128`) + block-32 `B12xMxfp8` prefill (`M>=128`), `compute_logits_local` on `MistralLarge5ForCausalLM` & `MistralLarge5ForConditionalGeneration` for `--enable-batch-sharded-sampling`, and `_ml5_sparse_mqa_warmup` eliminating `_sparse_mqa_bf16_split_kernel` runtime JIT spikes.
- `0019-ml5-gated-lenient-and-humming-3bit-moe.patch`: Smart per-request gated lenient rejection (`VLLM_SPEC_LENIENT_GATED=1` forces exact `0.0` on greedy/tools/JSON) and online Humming 3-bit routed MoE requantization (`VLLM_ML5_MOE_3BIT`, e.g. `uint3_g64_h64`).
- `0020-ml5-layerwise-3bit-moe-load.patch`: Layerwise meta-device `Mxfp4MoEMethod` loading + `info.loaded_weights.clear()` + chunked `requant_tensors` (chunk=32, cutting ~42 GiB transient peak to ~2.5 GiB for 2-Spark TP2 and saving `-3.05 GiB/rank` on TP8), plus opt-in `--humming-pad-n`, `--mtp-moe-bits`, and `--batch-sharded-draft`.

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
| **Stage L4 ( 8× `fast-v8` BCG Lossless: `257` NVFP4, `shard_routed_up`, `db=3`)** | **87.1** (519.2ms) | 92.6 | 89.8 | 98.0 (4893.8ms) | 158.0 | 235.5 |
| Stage M1 (`fast-v8` 8× BCG Lossless: `greedy draft, db=2, fp8-indexer, fp8-gate`) | 80.1 (538.2ms) | 79.9 | 85.1 | 103.3 (5077.8ms) | 149.0 | 218.6 |
| Stage M2 (`fast-v8` 8× BCG Fast: `L4 base + top_k=6, ld=0.6, MTP=4`) | 86.9 (552.5ms) | 82.3 | 91.0 | 89.4 (4556.5ms) | 199.5 | **279.3** |
| Stage M3 (`fast-v8` 8× BCG Turbo: `L4 base + top_k=6, min_p=0.25, min_k=3, ld=1.1, MTP=5`) | 86.9 (562.6ms) | 101.1 | **104.2** | 108.6 (4567.6ms) | **206.4** | 279.1 |
| Stage N1 (`fast-v9` 8× 1M Lossless default `greedy+strict`, cached parser, skip plain-chat) | 74.5 (153.3ms) | 79.2 | 71.3 | 94.9 (4230.7ms) | 148.5 (319.6ms) | 234.4 (649.7ms) |
| **Stage N1c (LIVE — `fast-v9` 8× 1M Lossless `--preset lossless`: `prob+block, mdb=3`)** | 87.2 (**149.2ms**) | 88.2 | 86.7 | 99.4 (4755.7ms) | 177.2 (344.1ms) | 263.8 (563.5ms) |
| Stage N1b (`fast-v9` 8× 1M Lossless `greedy+block+local_argmax, mdb=3`) | 73.9 (158.3ms) | 84.4 | 75.7 | 95.2 (4206.2ms) | 167.4 (377.2ms) | 256.9 (564.0ms) |
| Stage N2 (`fast-v9` 8× 1M Fast `--preset fast`: `top_k=6, ld=0.6, MTP=4`) | **90.7** (156.7ms) | 94.3 | 92.3 | 112.0 (4242.7ms) | 199.9 (397.8ms) | 278.0 (**562.4ms**) |
| **Stage N3 (`fast-v9` 8× 1M Turbo `--preset turbo`: `top_k=6, min_p=0.25, min_k=3, ld=1.1, MTP=5`)** | 88.7 (164.3ms) | **101.3** | 93.5 | **115.7** (**3910.3ms**) | 185.6 (380.7ms) | 271.1 (619.3ms) |
| Stage O1 (`fast-v10` 8× 1M Lossless, PDL + `mxfp8-prefill-m=128`) | 90.1 (158.8ms) | 93.4 | 91.7 | 101.9 (4913.8ms) | 177.3 (338.6ms) | 252.8 (644.1ms) |
| Stage O2 (`fast-v10` 8× 1M Lossless + `batch-sharded-sampling`) | 83.0 (161.2ms) | 88.9 | 89.8 | 104.3 (4723.3ms) | 182.5 (419.2ms) | 275.0 (597.7ms) |
| Stage O3 (`fast-v10` 8× 1M Fast `--preset fast`) | 91.2 (153.1ms) | 98.5 | **105.5** | 108.3 (4552.4ms) | 215.1 (326.6ms) | 281.9 (630.2ms) |
| Stage O4 (`fast-v10` 8× 1M Turbo `--preset turbo`) | 90.9 (176.3ms) | **108.4** | 82.0 | 110.5 (4251.2ms) | 199.4 (325.4ms) | 277.6 (542.9ms) |
| Stage P1 (`fast-v11` 8× 1M Smart MXFP4 `--preset smart`) | 82.1 (164.6ms) | 88.6 | 87.1 | 95.1 (4929.9ms) | 206.6 (388.5ms) | 294.8 (610.5ms) |
| **Stage P2 (`fast-v11` 8× 1M Lossless + `uint3_g64_h64` 3-bit MoE)** | **94.4** (158.4ms) | 99.4 | 93.5 | 112.5 (5037.0ms) | 199.1 (446.8ms) | 291.0 (621.1ms) |
| **Stage P3 (`fast-v11` 8× 1M Smart + `uint3_g64_h64` 3-bit MoE)** | 84.1 (156.1ms) | 91.0 | 101.4 | **113.1** (4675.5ms) | **225.1** (358.2ms) | **323.2** (594.2ms) |
| **Stage Q1 (`fast-v12` 2× TP2 `262k` `uint3_g64_h64`, zero offline cal)** | 38.4 (294.4ms) | 44.0 | 41.6 | 52.5 (51367.7ms) | 94.1 (493.4ms) | 137.5 (782.7ms) |
| Stage R1 (`fast-v12` 8× 1M Balanced `uint3_g64_h64`, `mdb=3`, `3/4/3`) | 99.5 (149.4ms) | 106.7 | 97.2 | 119.2 (4921.9ms) | 214.3 (325.0ms) | 315.7 (680.3ms) |
| **Stage R2 (`fast-v12` 8× 1M All-In `int3_g64_h64`, `3/4/3` — LIVE)** | **116.5** (153.2ms) | **118.9** | 119.7 | **134.4** (**4063.5ms**) | **243.9** (353.8ms) | **364.7** (622.1ms) |
| Stage R3a (`fast-v12` 8× 1M `top_k=10` + Tier 2 `uint2` MTP/`pad_n=128`/`bsd`) | 85.8 (157.5ms) | 81.0 | 96.8 | 104.9 (4502.0ms) | 189.9 (393.9ms) | 328.1 (617.2ms) |
| Stage R3b (`fast-v12` 8× 1M `R2` + Tier 2 `uint2` MTP/`pad_n=128`/`bsd`) | 95.4 (156.9ms) | 99.9 | **119.8** | 104.0 (4342.1ms) | 229.6 (342.5ms) | 340.5 (608.2ms) |

Cumulative speedup Baseline (4× `preview`) → **Stage N1c** (1M Lossless) / **Stage N2, N3 & M2, M3** (`top_k=6`):
`3.68x–3.83x` prose-low (`4.65x` TTFT) · `3.41x–3.91x` prose-high · `3.50x–4.20x` code · `3.22x–3.74x` 4k · `2.78x–3.24x` `c=4` · `2.90x–3.07x` `c=8`.

---

## Credits & License
- Licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Adapted & built on top of [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (`0012`), and [`tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark).
