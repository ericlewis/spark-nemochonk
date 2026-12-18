import concurrent.futures
import json
import statistics
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "mistralai/NemoChonk-Flash-422B-A24B-Preview"

LOG_4K = "\n".join(
    f"2026-12-17T{i//3600:02d}:{(i%3600)//60:02d}:{i%60:02d}Z node=spark-{i%4} "
    f"rdma_qp={100+i} tx_mbps={180000 + (i*37)%15000} pfc_pause={(i%19)==0} "
    f"rtt_us={4.2 + (i%11)*0.3:.1f} queue_depth={1+(i%8)} msg=allreduce_step_{i}"
    for i in range(135)
)

def run_one(prompt: str, max_tokens: int = 256, reasoning_effort: str | None = "low"):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    t_start = time.perf_counter()
    t_first = None
    usage = None
    chunks = 0

    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content") or ""
                if txt and t_first is None:
                    t_first = time.perf_counter()
                if txt:
                    chunks += 1
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    reas_toks = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    ttft_s = t_first - t_start
    gen_s = max(t_end - t_first, 1e-6)
    wall_s = max(t_end - t_start, 1e-6)
    decode_tok_s = max(comp_toks - 1, 1) / gen_s
    wall_tok_s = comp_toks / wall_s
    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_ms": ttft_s * 1000.0,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reas_toks,
        "decode_tok_s": decode_tok_s,
        "wall_tok_s": wall_tok_s,
    }

def bench_case(name: str, conc: int, prompt_fn, repeats: int = 3, max_tokens: int = 256, reasoning_effort: str | None = "low"):
    runs = []
    for rep in range(repeats):
        if conc == 1:
            res = [run_one(prompt_fn(rep, 0), max_tokens=max_tokens, reasoning_effort=reasoning_effort)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(run_one, prompt_fn(rep, j), max_tokens, reasoning_effort) for j in range(conc)]
                res = [f.result() for f in futs]
        t_done = time.perf_counter()
        wall_s = t_done - min(r["t_start"] for r in res)
        first_any = min(r["t_first"] for r in res)
        decode_window = max(t_done - first_any, 1e-6)
        total_comp = sum(r["completion_tokens"] for r in res)
        total_prompt = sum(r["prompt_tokens"] for r in res)
        agg_wall_tok_s = total_comp / wall_s
        agg_decode_tok_s = max(total_comp - len(res), 1) / decode_window
        mean_ttft = statistics.mean(r["ttft_ms"] for r in res)
        mean_per_req_decode = statistics.mean(r["decode_tok_s"] for r in res)
        runs.append({
            "rep": rep + 1,
            "prompt_tokens_total": total_prompt,
            "completion_tokens_total": total_comp,
            "wall_s": round(wall_s, 3),
            "mean_ttft_ms": round(mean_ttft, 1),
            "agg_wall_tok_s": round(agg_wall_tok_s, 2),
            "agg_decode_tok_s": round(agg_decode_tok_s, 2),
            "mean_per_req_decode_tok_s": round(mean_per_req_decode, 2),
        })
    ttft = round(statistics.mean(r["mean_ttft_ms"] for r in runs), 1)
    m_wall = round(statistics.mean(r["agg_wall_tok_s"] for r in runs), 1)
    s_wall = round(statistics.stdev(r["agg_wall_tok_s"] for r in runs), 2) if len(runs) > 1 else 0.0
    m_dec = round(statistics.mean(r["agg_decode_tok_s"] for r in runs), 1)
    m_req = round(statistics.mean(r["mean_per_req_decode_tok_s"] for r in runs), 1)
    s_req = round(statistics.stdev(r["mean_per_req_decode_tok_s"] for r in runs), 2) if len(runs) > 1 else 0.0
    p_avg = round(statistics.mean(r["prompt_tokens_total"] / conc for r in runs), 1)
    c_avg = round(statistics.mean(r["completion_tokens_total"] / conc for r in runs), 1)
    s = {
        "name": name,
        "concurrency": conc,
        "reasoning_effort": reasoning_effort,
        "repeats": runs,
        "mean_ttft_ms": ttft,
        "mean_agg_wall_tok_s": m_wall,
        "stdev_agg_wall_tok_s": s_wall,
        "mean_agg_decode_tok_s": m_dec,
        "mean_per_req_decode_tok_s": m_req,
        "stdev_per_req_decode_tok_s": s_req,
        "prompt_tokens_avg": p_avg,
        "completion_tokens_avg": c_avg,
    }
    print(
        f"[{name}] c={conc} eff={reasoning_effort} | "
        f"TTFT={ttft:.1f}ms | decode={m_dec:.1f} tok/s (per-req {m_req:.1f}) | "
        f"wall={m_wall:.1f}+-{s_wall:.2f} tok/s | prompt={p_avg:.0f} comp={c_avg:.0f}",
        flush=True,
    )
    return s

print("=== WARMUP ===", flush=True)
w = run_one("Write a short paragraph on RDMA.", max_tokens=64, reasoning_effort="low")
print("warmup ok:", w["completion_tokens"], "toks in", round(w["t_end"] - w["t_start"], 2), "s", flush=True)

results = {
    "model": MODEL,
    "topology": "tp4-roce (4x DGX Spark GB10)",
    "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 256},
    "benchmarks": [],
}

cases = [
    ("c1_prose_low", 1, lambda r, j: f"[Run {r}-{j}] Write a detailed 900-word technical essay explaining RoCEv2 lossless fabric tuning, PFC, and ECN in multi-node GPU clusters. Do not stop early.", 3, 256, "low"),
    ("c1_prose_high", 1, lambda r, j: f"[Run {r}-{j}] Write a detailed 900-word technical essay comparing sparse MQA vs MLA vs gated delta-rule hybrid attention architectures. Do not stop early.", 3, 256, "high"),
    ("c1_code", 1, lambda r, j: f"[Run {r}-{j}] Implement a full thread-safe Python 3.12 async connection pool and adaptive circuit breaker using only stdlib, at least 250 lines with complete docstrings. No truncation.", 3, 256, "low"),
    ("c1_4k", 1, lambda r, j: f"[Run {r}-{j}] Telemetry stream:\n{LOG_4K}\n\nProvide an exhaustive multi-section engineering analysis of tail latency, PFC pause correlation, and remediation steps (at least 700 words).", 3, 256, "low"),
    ("c4_short", 4, lambda r, j: f"[Batch {r} slot {j}] Write a thorough 800-word architecture walkthrough of topic #{r*10+j}: distributed tensor parallelism over 200GbE RDMA.", 3, 256, "low"),
    ("c8_short", 8, lambda r, j: f"[Batch8 {r} slot {j}] Write a thorough 800-word engineering deep dive on topic #{r*20+j}: quantized MoE kernel scheduling on SM121 GPUs.", 3, 256, "low"),
]

for args in cases:
    results["benchmarks"].append(bench_case(*args))

import os, sys
default_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "bench.json")
out_path = sys.argv[1] if len(sys.argv) > 1 else default_out
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved {out_path}", flush=True)
