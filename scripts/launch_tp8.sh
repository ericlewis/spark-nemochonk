#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_usage() {
  cat <<'EOF'
Usage: ./scripts/launch_tp8.sh [--preset <name>] [options]

Presets:
  champion (alias: r4)  Live Stage R8b 1M-ctx champion (fast-v17): int3_g64_h64,
                        b12x@4c58f170, bounded top-k, decode-only routed-MoE overlap,
                        --gmu 0.72 (5.83M KV/5.56x), branching GDN checkpoints,
                        /v1/messages inline-sys preservation, local NVMe KV persistence
                        (49/50 GSM8K, 17/17 func, 149.2 c1, 304.9 c4, 423.0 c8, 15.1x NVMe reload)
  smart                 Balanced dynamic-spec preset (3/4/3, top_k=8, gated lenient 0.6)
  lossless              Native MXFP4 experts, zero pruning, exact delta=0.0, MTP=3
  fast                  MXFP4 experts, top_k=6, lenient_delta=0.6, MTP=4
  turbo                 MXFP4 experts, top_k=6, min_p=0.25, min_k=3, lenient_delta=1.1, MTP=5

Common options:
  -h, --help                Show this help and exit
  --image <tag>             Docker image (default: nemochonk-vllm:fast-v17)
  --max-model-len <N>       Context length (default: 1048576)
  --gmu, --gpu-memory-utilization <f>  GPU memory utilization (champion: 0.72; default: 0.65)
  --moe-3bit <fmt>          Online Humming 3-bit MoE (e.g. int3_g64_h64, uint3_g64_h64)
  --humming-pad-n <N>       Humming MoE N-padding alignment (default: 256; champion: 128)
  --batch-sharded-draft     Enable batch-sharded probabilistic MTP draft sampling
  --sm121-bounded-topk      Enable SM121 40 KiB bounded radix top-k (vllm#72427)
  --humming-routed-overlap  Enable Humming 3-bit routed MoE side-stream overlap (Patch 0025)
  --humming-overlap-max-tokens <N>  Max eager tokens for side-stream overlap (default: 32)
  --mamba-shared-prefix     Checkpoint GDN state at shared-prefix forks (9.7x branch speedup)
  --preserve-inline-system-cache  Keep /v1/messages inline system reminders in-place (Patch 0027)
  --kv-nvme-cache           Persist KV blocks on local NVMe across restarts (Patch 0028)
  --no-sparknet             Disable SparkNet 1-shot RoCE collectives (use NCCL)
  --strict-plain-chat-grammar  Keep Lark grammar enabled for plain chat requests
  --model-dir <path>        Override snapshot path inside container
EOF
}

for _arg in "$@"; do
  if [[ "$_arg" == "-h" || "$_arg" == "--help" ]]; then
    show_usage
    exit 0
  fi
done

NODES_CONF="${NODES_CONF:-${SCRIPT_DIR}/nodes.conf.tp8}"
if [[ ! -f "$NODES_CONF" ]]; then
  echo "Missing cluster config: ${NODES_CONF}" >&2
  echo "Copy ${SCRIPT_DIR}/nodes.conf.tp8.example to ${SCRIPT_DIR}/nodes.conf.tp8 and edit for your nodes." >&2
  exit 2
fi
# shellcheck source=nodes.conf.tp8.example
source "$NODES_CONF"

IMAGE="${IMAGE:-nemochonk-vllm:fast-v17}"
MODEL_DIR="${MODEL_DIR:-/root/.cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/bc99044e7a0f40f04f349437a65aa4d4677124fc}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache/spark-nemochonk}"
ROCE_HCA="${ROCE_HCA:-rocep1s0f1,roceP2p1s0f1}"
ROCE_SUBNETS="${ROCE_SUBNETS:-{\"rocep1s0f1\":\"192.168.100.0/24\",\"roceP2p1s0f1\":\"192.168.101.0/24\"}}"
NCCL_IFNAME="${NCCL_IFNAME:-enp1s0f1np1}"

MASTER_PORT="29501"
MAX_MODEL_LEN=1048576
GPU_MEM_UTIL="0.65"
FP8_TRUNK=0
FP8_LMHEAD=0
USE_SPARKNET=1
BREAKABLE_CG=1
MTP_DEPTH=3
OPT_LEVEL=""
MOE_BACKEND=""
LINEAR_BACKEND=""
IDLE_SPIN_MS=25
FP8_W8A16=0
COMPILE_MODE=""
MARLIN_ATOMIC=0
ENABLE_PROFILE=0
SM121_GEMV=0
SM121_BF16=0
SM121_WIDERES=0
TRUNK_4BIT=""
LMHEAD_4BIT=""
SHARD_ROUTED_UP=0
HUMMING_MOE_GEMM=""
DRAFT_METHOD=""
REJECT_METHOD=""
FLY_WINDOW=""
FLY_THRESHOLD=""
MOE_TOPK=0
MOE_MIN_P="0.0"
MOE_MIN_K=2
LENIENT_DELTA="0.0"
DYNAMIC_SPEC=""
B12X_PREFILL_M=0
MXFP8_PREFILL_M=0
BATCH_SHARDED=0
SM121_PDL=1
LENIENT_GATED=0
MOE_3BIT=""
HUMMING_PAD_N=256
MTP_MOE_BITS=""
BATCH_SHARDED_DRAFT=0
GDP_FUSED_DECODE=0
GDP_B12X_PREFILL=0
SM121_BOUNDED_TOPK=0
HUMMING_ROUTED_OVERLAP=0
HUMMING_OVERLAP_MAX_TOKENS=32
MAMBA_SHARED_PREFIX=0
PRESERVE_INLINE_SYSTEM_CACHE=0
KV_NVME_CACHE=0
OVERLAP_SHARED=0
FP8_INDEXER=0
FP8_GATE=0
MTP_DRAFT_BITS=0
USE_LOCAL_ARGMAX=0
SKIP_PLAIN_CHAT_GRAMMAR=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fp8-trunk) FP8_TRUNK=1; shift ;;
    --fp8-lmhead) FP8_LMHEAD=1; shift ;;
    --no-sparknet) USE_SPARKNET=0; shift ;;
    --no-breakable-cg) BREAKABLE_CG=0; shift ;;
    --mtp-depth) MTP_DEPTH="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL="$2"; shift 2 ;;
    --opt-level) OPT_LEVEL="$2"; shift 2 ;;
    --moe-backend) MOE_BACKEND="$2"; shift 2 ;;
    --linear-backend) LINEAR_BACKEND="$2"; shift 2 ;;
    --idle-spin-ms) IDLE_SPIN_MS="$2"; shift 2 ;;
    --w8a16) FP8_W8A16=1; shift ;;
    --compile-mode) COMPILE_MODE="$2"; shift 2 ;;
    --marlin-atomic) MARLIN_ATOMIC=1; shift ;;
    --profile) ENABLE_PROFILE=1; shift ;;
    --sm121-gemv) SM121_GEMV=1; shift ;;
    --sm121-bf16) SM121_BF16=1; shift ;;
    --sm121-wideres) SM121_WIDERES=1; shift ;;
    --sm121-all) SM121_GEMV=1; SM121_BF16=1; SM121_WIDERES=1; shift ;;
    --trunk-4bit) TRUNK_4BIT="$2"; shift 2 ;;
    --lmhead-4bit) LMHEAD_4BIT="$2"; shift 2 ;;
    --shard-routed-up) SHARD_ROUTED_UP=1; shift ;;
    --humming-moe-gemm) HUMMING_MOE_GEMM="$2"; shift 2 ;;
    --draft-method) DRAFT_METHOD="$2"; shift 2 ;;
    --reject-method) REJECT_METHOD="$2"; shift 2 ;;
    --fly-window) FLY_WINDOW="$2"; shift 2 ;;
    --fly-threshold) FLY_THRESHOLD="$2"; shift 2 ;;
    --moe-topk) MOE_TOPK="$2"; shift 2 ;;
    --moe-min-p) MOE_MIN_P="$2"; shift 2 ;;
    --moe-min-k) MOE_MIN_K="$2"; shift 2 ;;
    --lenient-delta) LENIENT_DELTA="$2"; shift 2 ;;
    --dynamic-spec) DYNAMIC_SPEC="$2"; shift 2 ;;
    --b12x-prefill-m) B12X_PREFILL_M="$2"; shift 2 ;;
    --mxfp8-prefill-m) MXFP8_PREFILL_M="$2"; shift 2 ;;
    --batch-sharded-sampling) BATCH_SHARDED=1; shift ;;
    --no-pdl) SM121_PDL=0; shift ;;
    --lenient-gated) LENIENT_GATED=1; shift ;;
    --moe-3bit) MOE_3BIT="$2"; shift 2 ;;
    --humming-pad-n) HUMMING_PAD_N="$2"; shift 2 ;;
    --mtp-moe-bits) MTP_MOE_BITS="$2"; shift 2 ;;
    --batch-sharded-draft) BATCH_SHARDED_DRAFT=1; shift ;;
    --gdp-fused-decode) GDP_FUSED_DECODE=1; shift ;;
    --gdp-b12x-prefill) GDP_B12X_PREFILL=1; shift ;;
    --sm121-bounded-topk) SM121_BOUNDED_TOPK=1; shift ;;
    --humming-routed-overlap) HUMMING_ROUTED_OVERLAP=1; shift ;;
    --humming-overlap-max-tokens) HUMMING_OVERLAP_MAX_TOKENS="$2"; shift 2 ;;
    --mamba-shared-prefix) MAMBA_SHARED_PREFIX=1; shift ;;
    --preserve-inline-system-cache) PRESERVE_INLINE_SYSTEM_CACHE=1; shift ;;
    --kv-nvme-cache) KV_NVME_CACHE=1; shift ;;
    --overlap-shared) OVERLAP_SHARED=1; shift ;;
    --fp8-indexer) FP8_INDEXER=1; shift ;;
    --fp8-gate) FP8_GATE=1; shift ;;
    --mtp-draft-bits) MTP_DRAFT_BITS="$2"; shift 2 ;;
    --use-local-argmax) USE_LOCAL_ARGMAX=1; shift ;;
    --strict-plain-chat-grammar) SKIP_PLAIN_CHAT_GRAMMAR=0; shift ;;
    --gmu) GPU_MEM_UTIL="$2"; shift 2 ;;
    --preset)
      case "$2" in
        champion|r4)
          SM121_BF16=1; SM121_WIDERES=1; TRUNK_4BIT="nvfp4"; LMHEAD_4BIT="nvfp4"; LINEAR_BACKEND="humming"
          SHARD_ROUTED_UP=1; OVERLAP_SHARED=1; BREAKABLE_CG=1; COMPILE_MODE=""
          MOE_3BIT="int3_g64_h64"; HUMMING_PAD_N=128
          FP8_GATE=1; FP8_INDEXER=1
          MTP_DRAFT_BITS=3; MTP_DEPTH=4; DRAFT_METHOD="probabilistic"; REJECT_METHOD="block"
          DYNAMIC_SPEC="[[1, 1, 3], [2, 4, 4], [5, 32, 3]]"
          MOE_TOPK=6; MOE_MIN_P="0.15"; MOE_MIN_K=3; LENIENT_DELTA="0.8"; LENIENT_GATED=1
          MXFP8_PREFILL_M=128; BATCH_SHARDED=1; BATCH_SHARDED_DRAFT=1
          GDP_FUSED_DECODE=1; GDP_B12X_PREFILL=0; SM121_BOUNDED_TOPK=1; HUMMING_ROUTED_OVERLAP=1
          MAMBA_SHARED_PREFIX=1; PRESERVE_INLINE_SYSTEM_CACHE=1; KV_NVME_CACHE=1; GPU_MEM_UTIL="0.72"
          ;;
        lossless)
          SM121_BF16=1; SM121_WIDERES=1; TRUNK_4BIT="nvfp4"; LMHEAD_4BIT="nvfp4"; LINEAR_BACKEND="humming"
          SHARD_ROUTED_UP=1; OVERLAP_SHARED=1; BREAKABLE_CG=1; COMPILE_MODE=""
          MTP_DRAFT_BITS=3; MTP_DEPTH=3; DRAFT_METHOD="probabilistic"; REJECT_METHOD="block"
          MOE_TOPK=0; MOE_MIN_P="0.0"; MOE_MIN_K=2; LENIENT_DELTA="0.0"
          MXFP8_PREFILL_M=128; BATCH_SHARDED=1
          GDP_FUSED_DECODE=1; GDP_B12X_PREFILL=0; SM121_BOUNDED_TOPK=1; HUMMING_ROUTED_OVERLAP=0
          ;;
        fast)
          SM121_BF16=1; SM121_WIDERES=1; TRUNK_4BIT="nvfp4"; LMHEAD_4BIT="nvfp4"; LINEAR_BACKEND="humming"
          SHARD_ROUTED_UP=1; OVERLAP_SHARED=1; BREAKABLE_CG=1; COMPILE_MODE=""
          MTP_DRAFT_BITS=0; MTP_DEPTH=4; DRAFT_METHOD="probabilistic"; REJECT_METHOD="block"
          MOE_TOPK=6; MOE_MIN_P="0.0"; MOE_MIN_K=2; LENIENT_DELTA="0.6"
          MXFP8_PREFILL_M=128; BATCH_SHARDED=1
          ;;
        turbo)
          SM121_BF16=1; SM121_WIDERES=1; TRUNK_4BIT="nvfp4"; LMHEAD_4BIT="nvfp4"; LINEAR_BACKEND="humming"
          SHARD_ROUTED_UP=1; OVERLAP_SHARED=1; BREAKABLE_CG=1; COMPILE_MODE=""
          MTP_DRAFT_BITS=0; MTP_DEPTH=5; DRAFT_METHOD="probabilistic"; REJECT_METHOD="block"
          MOE_TOPK=6; MOE_MIN_P="0.25"; MOE_MIN_K=3; LENIENT_DELTA="1.1"
          MXFP8_PREFILL_M=128; BATCH_SHARDED=1
          ;;
        smart)
          SM121_BF16=1; SM121_WIDERES=1; TRUNK_4BIT="nvfp4"; LMHEAD_4BIT="nvfp4"; LINEAR_BACKEND="humming"
          SHARD_ROUTED_UP=1; OVERLAP_SHARED=1; BREAKABLE_CG=1; COMPILE_MODE=""
          MTP_DRAFT_BITS=3; MTP_DEPTH=4; DRAFT_METHOD="probabilistic"; REJECT_METHOD="block"
          DYNAMIC_SPEC="[[1, 1, 3], [2, 4, 4], [5, 32, 3]]"
          MOE_TOPK=8; MOE_MIN_P="0.0"; MOE_MIN_K=2; LENIENT_DELTA="0.6"; LENIENT_GATED=1
          MXFP8_PREFILL_M=128; BATCH_SHARDED=1
          ;;
        *) echo "Unknown preset: $2" >&2; exit 2 ;;
      esac
      shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Derive MASTER_ADDR from rank 0 entry in NODES
IFS=: read -r _r0 _h0 MASTER_ADDR _role0 _tgt0 <<< "${NODES[0]}"

run_on_node() {
  local target="$1"
  local cmd="$2"
  if [[ "$target" == "local" ]]; then
    bash -c "$cmd"
  else
    ssh -n -o BatchMode=yes "$target" "$cmd"
  fi
}

if [[ ( -n "$TRUNK_4BIT" || -n "$LMHEAD_4BIT" ) && -z "$LINEAR_BACKEND" ]]; then
  LINEAR_BACKEND="humming"
fi
if [[ "$FP8_W8A16" -eq 1 && -z "$LINEAR_BACKEND" ]]; then
  LINEAR_BACKEND="marlin"
fi
CACHE_TAG="g${SM121_GEMV}_b${SM121_BF16}_w${SM121_WIDERES}_m${FP8_W8A16}_a${MARLIN_ATOMIC}_t${FP8_TRUNK}_h${FP8_LMHEAD}_t4${TRUNK_4BIT:-0}_h4${LMHEAD_4BIT:-0}_su${SHARD_ROUTED_UP}_lb${LINEAR_BACKEND:-0}_hm${HUMMING_MOE_GEMM:-0}_tk${MOE_TOPK:-0}_mp${MOE_MIN_P:-0}_mk${MOE_MIN_K:-2}_bp${B12X_PREFILL_M}_os${OVERLAP_SHARED}_fi${FP8_INDEXER}_fg${FP8_GATE}_mdb${MTP_DRAFT_BITS}_mp8${MXFP8_PREFILL_M}_bs${BATCH_SHARDED}_pdl${SM121_PDL}_lg${LENIENT_GATED}_m3${MOE_3BIT:-0}_pn${HUMMING_PAD_N}_mm${MTP_MOE_BITS:-0}_bsd${BATCH_SHARDED_DRAFT}_gfd${GDP_FUSED_DECODE}_gbp${GDP_B12X_PREFILL}_btk${SM121_BOUNDED_TOPK}_hro${HUMMING_ROUTED_OVERLAP}_omt${HUMMING_OVERLAP_MAX_TOKENS}_msp${MAMBA_SHARED_PREFIX}_pis${PRESERVE_INLINE_SYSTEM_CACHE}_kvn${KV_NVME_CACHE}"

echo "Stopping any prior nemochonk-vllm containers (cache tag: ${CACHE_TAG})..."
for entry in "${NODES[@]}"; do
  IFS=: read -r rank host ip role target hf_dir <<< "$entry"
  node_hf_dir="${hf_dir:-${HF_CACHE_DIR}}"
  target="${target:-${SSH_USER:-$USER}@${ip}}"
  run_on_node "$target" "docker rm -f nemochonk-vllm >/dev/null 2>&1 || true; mkdir -p ${CACHE_DIR}/sparknet ${CACHE_DIR}/prof ${CACHE_DIR}/kv_nvme ${CACHE_DIR}/vllm_${CACHE_TAG} && rm -f ${CACHE_DIR}/prof/*" &
done
wait

for entry in "${NODES[@]}"; do
  IFS=: read -r rank host ip role target hf_dir <<< "$entry"
  node_hf_dir="${hf_dir:-${HF_CACHE_DIR}}"
  target="${target:-${SSH_USER:-$USER}@${ip}}"
  EXTRA_ENV=(
    -e "VLLM_ML5_ONLINE_FP8_TRUNK=${FP8_TRUNK}"
    -e "VLLM_ML5_ONLINE_FP8_LMHEAD=${FP8_LMHEAD}"
    -e "VLLM_ML5_ONLINE_FP8_W8A16=${FP8_W8A16}"
    -e "VLLM_MARLIN_USE_ATOMIC_ADD=${MARLIN_ATOMIC}"
    -e "VLLM_ML5_SM121_GEMV=${SM121_GEMV}"
    -e "VLLM_ML5_SM121_BF16_GEMV=${SM121_BF16}"
    -e "VLLM_ML5_SM121_WIDERES=${SM121_WIDERES}"
    -e "VLLM_ML5_ONLINE_4BIT_TRUNK=${TRUNK_4BIT}"
    -e "VLLM_ML5_ONLINE_4BIT_LMHEAD=${LMHEAD_4BIT}"
    -e "VLLM_ML5_SHARD_ROUTED_UP=${SHARD_ROUTED_UP}"
    -e "VLLM_ML5_MOE_TOPK=${MOE_TOPK}"
    -e "VLLM_ML5_MOE_MIN_P=${MOE_MIN_P}"
    -e "VLLM_ML5_MOE_MIN_K=${MOE_MIN_K}"
    -e "VLLM_SPEC_LENIENT_DELTA=${LENIENT_DELTA}"
    -e "VLLM_ML5_NVFP4_B12X_PREFILL_M=${B12X_PREFILL_M}"
    -e "VLLM_ML5_NVFP4_MXFP8_PREFILL_M=${MXFP8_PREFILL_M}"
    -e "VLLM_ML5_SM121_PDL=${SM121_PDL}"
    -e "VLLM_SPEC_LENIENT_GATED=${LENIENT_GATED}"
    -e "VLLM_ML5_MOE_3BIT=${MOE_3BIT}"
    -e "VLLM_ML5_HUMMING_PAD_N=${HUMMING_PAD_N}"
    -e "VLLM_ML5_MTP_MOE_BITS=${MTP_MOE_BITS}"
    -e "VLLM_ML5_BATCH_SHARDED_DRAFT=${BATCH_SHARDED_DRAFT}"
    -e "VLLM_ML5_GDP_FUSED_DECODE=${GDP_FUSED_DECODE}"
    -e "VLLM_ML5_GDP_B12X_PREFILL=${GDP_B12X_PREFILL}"
    -e "VLLM_ML5_SM121_BOUNDED_TOPK=${SM121_BOUNDED_TOPK}"
    -e "VLLM_ML5_HUMMING_ROUTED_OVERLAP=${HUMMING_ROUTED_OVERLAP}"
    -e "VLLM_ML5_HUMMING_ROUTED_OVERLAP_MAX_TOKENS=${HUMMING_OVERLAP_MAX_TOKENS}"
    -e "VLLM_ML5_PRESERVE_INLINE_SYSTEM_CACHE=${PRESERVE_INLINE_SYSTEM_CACHE}"
    -e "PYTHONHASHSEED=0"
    -e "VLLM_ML5_OVERLAP_SHARED_EXPERTS=${OVERLAP_SHARED}"
    -e "VLLM_ML5_FP8_INDEXER=${FP8_INDEXER}"
    -e "VLLM_ML5_FP8_GATE=${FP8_GATE}"
    -e "VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=${MTP_DRAFT_BITS}"
    -e "VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=${SKIP_PLAIN_CHAT_GRAMMAR}"
    -e "VLLM_CACHE_ROOT=/cache/vllm_${CACHE_TAG}"
  )
  if [[ -n "$HUMMING_MOE_GEMM" ]]; then
    EXTRA_ENV+=(-e "VLLM_HUMMING_MOE_GEMM_TYPE=${HUMMING_MOE_GEMM}")
  fi
  if [[ "$BREAKABLE_CG" -eq 0 ]]; then
    EXTRA_ENV+=(-e VLLM_USE_BREAKABLE_CUDAGRAPH=0)
  fi
  EXTRA_ARGS=()
  if [[ "$MAMBA_SHARED_PREFIX" -eq 1 ]]; then
    EXTRA_ARGS+=(--enable-mamba-shared-prefix-checkpoint)
  fi
  if [[ "$KV_NVME_CACHE" -eq 1 ]]; then
    EXTRA_ARGS+=(--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"FSOffloadingSpec","fs_backend":"posix","fs_local_per_rank":true,"root_dir":"/cache/kv_nvme"}}')
  fi
  if [[ "$role" == "head" ]]; then
    EXTRA_ARGS+=(--host 0.0.0.0 --port 8000)
  else
    EXTRA_ARGS+=(--headless)
  fi
  if [[ "$MTP_DEPTH" -gt 0 ]]; then
    SPEC_CFG="{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_DEPTH}"
    if [[ -n "$DRAFT_METHOD" ]]; then
      SPEC_CFG+=", \"draft_sample_method\": \"${DRAFT_METHOD}\""
    fi
    if [[ -n "$REJECT_METHOD" ]]; then
      SPEC_CFG+=", \"rejection_sample_method\": \"${REJECT_METHOD}\""
    fi
    if [[ -n "$FLY_WINDOW" ]]; then
      SPEC_CFG+=", \"fly_window_size\": ${FLY_WINDOW}"
    fi
    if [[ -n "$FLY_THRESHOLD" ]]; then
      SPEC_CFG+=", \"fly_entropy_threshold\": ${FLY_THRESHOLD}"
    fi
    if [[ -n "$DYNAMIC_SPEC" ]]; then
      SPEC_CFG+=", \"num_speculative_tokens_per_batch_size\": ${DYNAMIC_SPEC}"
    fi
    if [[ "$USE_LOCAL_ARGMAX" -eq 1 ]]; then
      SPEC_CFG+=", \"use_local_argmax_reduction\": true"
    fi
    SPEC_CFG+="}"
    EXTRA_ARGS+=(--speculative-config "$SPEC_CFG")
  fi
  if [[ "$BATCH_SHARDED" -eq 1 ]]; then
    EXTRA_ARGS+=(--enable-batch-sharded-sampling)
  fi
  if [[ -n "$OPT_LEVEL" ]]; then
    EXTRA_ARGS+=(--optimization-level "$OPT_LEVEL")
  fi
  if [[ -n "$MOE_BACKEND" ]]; then
    EXTRA_ARGS+=(--moe-backend "$MOE_BACKEND")
  fi
  if [[ -n "$LINEAR_BACKEND" ]]; then
    EXTRA_ARGS+=(--linear-backend "$LINEAR_BACKEND")
  fi
  if [[ -n "$COMPILE_MODE" ]]; then
    EXTRA_ARGS+=(--compilation-config "{\"mode\": ${COMPILE_MODE}}")
  fi
  if [[ "$ENABLE_PROFILE" -eq 1 ]]; then
    EXTRA_ARGS+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"/cache/prof\", \"torch_profiler_with_stack\": false, \"torch_profiler_dump_cuda_time_total\": true}")
  fi
  if [[ "$USE_SPARKNET" -eq 1 ]]; then
    EXTRA_ENV+=(
      -e "SPARKNET_ROCE_HCA=${ROCE_HCA}"
      -e "SPARKNET_ROCE_SUBNETS=${ROCE_SUBNETS}"
      -e SPARKNET_ROCE_TRAFFIC_CLASS=106
      -e SPARKNET_ROCE_TOPOLOGY=direct
      -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=2097152
      -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=2097152
      -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304
      -e SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304
      -e SPARKNET_ROCE_HOST_WAKE=0
      -e "SPARKNET_ROCE_IDLE_SPIN_MS=${IDLE_SPIN_MS}"
      -e SPARKNET_ROCE_PROXY_CPU=big
      -e SPARKNET_ROCE_PREFILL_POLL_BUSY=1
      -e SPARKNET_ROCE_TIMEOUT_MS=60000
      -e SPARKNET_ROCE_CACHE_DIR=/cache/sparknet
    )
  else
    EXTRA_ARGS+=(--disable-custom-all-reduce)
  fi

  CMD=(
    docker run -d --name nemochonk-vllm
    --network host --ipc host --gpus all
    --device /dev/infiniband:/dev/infiniband:rwm
    --cap-add IPC_LOCK
    --ulimit core=0 --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 --ulimit nofile=1048576:1048576
    --security-opt seccomp=unconfined --security-opt label=disable
    -v "${node_hf_dir}:/root/.cache/huggingface:ro"
    -v "${CACHE_DIR}:/cache"
    -e "VLLM_HOST_IP=${ip}"
    -e VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900
    -e VLLM_ENGINE_READY_TIMEOUT_S=3600
    -e VLLM_NO_USAGE_STATS=1
    -e DO_NOT_TRACK=1
    -e HF_HUB_OFFLINE=1
    -e TRANSFORMERS_OFFLINE=1
    -e SAFETENSORS_FAST_GPU=1
    -e CUDA_DEVICE_MAX_CONNECTIONS=32
    -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6
    -e MALLOC_ARENA_MAX=2
    -e MALLOC_MMAP_THRESHOLD_=1048576
    -e OMP_NUM_THREADS=1
    -e TILELANG_CACHE_DIR=/cache/tilelang
    -e XDG_CACHE_HOME=/cache/xdg
    -e CUDA_CACHE_MAXSIZE=4294967296
    -e NCCL_NET=IB
    -e NCCL_NET_PLUGIN=none
    -e NCCL_IB_DISABLE=0
    -e "NCCL_IB_HCA==${ROCE_HCA}"
    -e "NCCL_SOCKET_IFNAME==${NCCL_IFNAME}"
    -e "GLOO_SOCKET_IFNAME=${NCCL_IFNAME}"
    -e "TP_SOCKET_IFNAME=${NCCL_IFNAME}"
    -e NCCL_IB_ROCE_VERSION_NUM=2
    -e NCCL_IB_TC=106
    -e NCCL_IB_MERGE_NICS=1
    -e NCCL_IB_SUBNET_AWARE_ROUTING=1
    -e NCCL_CROSS_NIC=1
    -e NCCL_CUMEM_ENABLE=0
    -e NCCL_P2P_DISABLE=1
    -e NCCL_SHM_DISABLE=1
    -e NCCL_IB_ADDR_FAMILY=AF_INET
    -e NCCL_COLLNET_ENABLE=0
    -e NCCL_NVLS_ENABLE=0
    -e NCCL_MNNVL_ENABLE=0
    -e NCCL_GIN_ENABLE=0
    -e NCCL_RMA_DISABLE=1
    -e NCCL_PAT_ENABLE=0
    -e NCCL_IGNORE_CPU_AFFINITY=1
    -e "NCCL_PROTO=^LL128"
    -e NCCL_BUFFSIZE=2097152
    -e NCCL_DEBUG=WARN
    -e NCCL_DEBUG_SUBSYS=INIT
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    "${EXTRA_ENV[@]}"
    --entrypoint vllm
    "$IMAGE"
    serve "$MODEL_DIR"
    --served-model-name mistralai/NemoChonk-Flash-422B-A24B-Preview
    --tokenizer-mode mistral
    --config-format mistral
    --load-format mistral
    --tensor-parallel-size 8
    --nnodes 8
    --node-rank "$rank"
    --master-addr "$MASTER_ADDR"
    --master-port "$MASTER_PORT"
    --distributed-executor-backend mp
    --reasoning-parser mistral
    --tool-call-parser mistral
    --enable-auto-tool-choice
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs 32
    --max-num-batched-tokens 8192
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    "${EXTRA_ARGS[@]}"
  )

  REMOTE_CMD=$(printf "%q " "${CMD[@]}")
  echo "Launching rank=$rank on $host ($ip, $role, sparknet=$USE_SPARKNET, fp8_trunk=$FP8_TRUNK, mtp=$MTP_DEPTH)..."
  run_on_node "$target" "$REMOTE_CMD" &
done
wait
echo "All 8 containers started."
