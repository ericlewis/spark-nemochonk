FROM nemochonk-vllm:preview

RUN pip install --no-cache-dir --no-deps tilelang==0.1.16 && \
    git clone https://github.com/christopherowen/dgx-spark-networking.git /tmp/sparknet && \
    cd /tmp/sparknet && \
    git checkout b01f350d061a6434c2186df73fa568ab4a9e4aa0 && \
    git config user.email "spark@local" && git config user.name "Spark"

COPY patches/sparknet/ /tmp/patches/sparknet/
RUN cd /tmp/sparknet && \
    git apply /tmp/patches/sparknet/0001-roce-proxy-event-driven-futex-wakeup.patch && \
    git apply /tmp/patches/sparknet/0002-roce-proxy-poll-busy-mode-for-large-prefill.patch && \
    pip install --no-cache-dir --no-deps --no-build-isolation . && \
    rm -rf /tmp/sparknet /tmp/patches/sparknet

COPY patches/vllm/ /tmp/patches/vllm/
RUN cd /workspace/vllm && \
    git apply /tmp/patches/vllm/0001-sparknet-oneshot-collectives.patch && \
    git apply /tmp/patches/vllm/0002-ml5-online-fp8-trunk.patch && \
    git apply /tmp/patches/vllm/0003-custom-op-fill-defaults-one-read.patch && \
    git apply /tmp/patches/vllm/0004-ml5-fp8-lmhead-fp32-logits.patch && \
    git apply /tmp/patches/vllm/0005-ml5-online-fp8-w8a16.patch && \
    git apply /tmp/patches/vllm/0006-ml5-sm121-fp8-gemv.patch && \
    git apply /tmp/patches/vllm/0007-ml5-sm121-bf16-and-wideres.patch && \
    git apply /tmp/patches/vllm/0008-ml5-online-4bit-humming.patch && \
    git apply /tmp/patches/vllm/0009-ml5-shard-routed-up-proj-fuse-ar.patch && \
    git apply /tmp/patches/vllm/0010-ml5-moe-topk-and-dynamic-pruning.patch && \
    git apply /tmp/patches/vllm/0011-spec-lenient-rejection-delta.patch && \
    git apply /tmp/patches/vllm/0012-ml5-fast-moe-act-fused-mtp-cg-and-warmup-peak.patch && \
    git apply /tmp/patches/vllm/0013-ml5-hybrid-nvfp4-b12x-prefill.patch && \
    git apply /tmp/patches/vllm/0014-ml5-overlap-ar-and-fp8-gate-indexer.patch && \
    git apply /tmp/patches/vllm/0015-ml5-mtp-fast-argmax-and-draft-lmhead.patch && \
    git apply /tmp/patches/vllm/0016-ml5-tp8-k64-nvfp4-and-shard-routed-up.patch && \
    git apply /tmp/patches/vllm/0017-ml5-parser-cache-fast-plain-chat-and-local-argmax.patch && \
    git apply /tmp/patches/vllm/0018-ml5-hybrid-mxfp8-prefill-batch-shard-and-warmup.patch && \
    git apply /tmp/patches/vllm/0019-ml5-gated-lenient-and-humming-3bit-moe.patch && \
    git apply /tmp/patches/vllm/0020-ml5-layerwise-3bit-moe-load.patch && \
    git apply /tmp/patches/vllm/0021-ml5-batch-shard-triton-warmup.patch && \
    git apply /tmp/patches/vllm/0022-fla-layernorm-guard-no-contig-and-pdl.patch && \
    git apply /tmp/patches/vllm/0023-ml5-gdp-fused-decode-and-b12x-prefill.patch && \
    rm -rf /tmp/patches

COPY csrc/ /tmp/csrc/
RUN cd /tmp/csrc && python3 setup.py install && rm -rf /tmp/csrc

# Upgrade vendored b12x to local-inference-lab/flashinfer@84fa0d61 (SM121 CuTe-DSL GDP prefill & MXFP8 tuning)
COPY patches/b12x/ /tmp/patches/b12x/
RUN set -eu; \
    S=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent.parent)'); \
    mkdir -p /tmp/fi && curl -fsSL https://github.com/local-inference-lab/flashinfer/archive/84fa0d61.tar.gz | tar -xz --strip-components=1 -C /tmp/fi; \
    rm -rf "$S/flashinfer/experimental/b12x" "$S/b12x"; \
    cp -a /tmp/fi/flashinfer/experimental/b12x "$S/flashinfer/experimental/b12x"; \
    rm -rf "$S/flashinfer/experimental/b12x/_compat"; \
    cp -a /tmp/fi/flashinfer/experimental/b12x/_compat/b12x "$S/b12x"; \
    cp -a /tmp/fi/_flashinfer_device_constants.py /tmp/fi/_flashinfer_filelock.py "$S/"; \
    cd "$S"; \
    for p in /tmp/patches/b12x/*.patch; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    python3 -m compileall -q "$S/b12x" "$S/flashinfer/experimental/b12x" >/dev/null; \
    rm -rf /tmp/fi /tmp/patches/b12x
