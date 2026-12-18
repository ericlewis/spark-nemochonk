import argparse
import concurrent.futures
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000/v1/chat/completions"
DEFAULT_MODEL = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
DEFAULT_GSM8K_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gsm8k_50.json")
GSM8K_API = "https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=50"


def post_json(url: str, payload: dict, timeout: int = 240):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data, time.perf_counter() - t0, None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return None, time.perf_counter() - t0, f"HTTP {e.code}: {body[:500]}"
    except Exception as e:
        return None, time.perf_counter() - t0, str(e)


def post_stream(url: str, payload: dict, timeout: int = 240):
    t_start = time.perf_counter()
    t_first = None
    usage = None
    deltas = 0
    saw_done = False
    content_parts = []
    reasoning_parts = []

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(body)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                    txt = c or r
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        deltas += 1
        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        comp_tokens = (usage or {}).get("completion_tokens", deltas)
        prompt_tokens = (usage or {}).get("prompt_tokens", 0)
        ttft_s = t_first - t_start
        gen_s = max(t_end - t_first, 1e-6)
        wall_s = max(t_end - t_start, 1e-6)
        decode_tok_s = max(comp_tokens - 1, 1) / gen_s
        e2e_wall_tok_s = comp_tokens / wall_s
        return {
            "ok": True,
            "t_start": t_start,
            "t_first": t_first,
            "t_end": t_end,
            "ttft_s": ttft_s,
            "wall_s": wall_s,
            "gen_s": gen_s,
            "comp_tokens": comp_tokens,
            "prompt_tokens": prompt_tokens,
            "deltas": deltas,
            "saw_done": saw_done,
            "decode_tok_s": decode_tok_s,
            "e2e_wall_tok_s": e2e_wall_tok_s,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
        }, None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return None, f"HTTP {e.code}: {body[:500]}"
    except Exception as e:
        return None, str(e)


def extract_number(text: str):
    if not text:
        return None
    m = re.findall(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    m = re.findall(r"\\boxed\{[^}]*?(-?[\d,]+(?:\.\d+)?)\}", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    m = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    return None


def num_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except Exception:
        return False


def load_or_fetch_gsm8k(cache_path: str):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        if len(items) == 50:
            return items
    req = urllib.request.Request(GSM8K_API, headers={"User-Agent": "spark-eval/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = []
    for i, entry in enumerate(data["rows"]):
        row = entry["row"]
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", row["answer"])
        if not m:
            raise ValueError(f"Could not extract gold answer from row {i}: {row['answer']}")
        gold = m.group(1).replace(",", "")
        items.append({"idx": i, "question": row["question"], "gold": gold})
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    return items


def run_gsm8k(url: str, model: str, cache_path: str, concurrency: int):
    items = load_or_fetch_gsm8k(cache_path)

    def solve_one(item):
        prompt = (
            "Solve the following math problem step by step. "
            "Put ONLY the final numerical answer on the last line after #### (e.g. #### 42).\n\n"
            + item["question"]
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "reasoning_effort": "low",
            "max_tokens": 1024,
        }
        data, dt, err = post_json(url, payload, timeout=180)
        if err:
            return {"idx": item["idx"], "gold": item["gold"], "pred": None, "ok": False, "comp_tokens": 0, "tail": err}
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        comp_tokens = (data.get("usage") or {}).get("completion_tokens", 0)
        pred = extract_number(content)
        ok = num_equal(pred, item["gold"])
        return {
            "idx": item["idx"],
            "gold": item["gold"],
            "pred": pred,
            "ok": ok,
            "comp_tokens": comp_tokens,
            "tail": content[-300:],
        }

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(solve_one, items))
    elapsed_s = time.perf_counter() - t0
    results.sort(key=lambda r: r["idx"])
    correct = sum(1 for r in results if r["ok"])
    total_comp = sum(r["comp_tokens"] for r in results)
    misses = [
        {"idx": r["idx"], "gold": r["gold"], "pred": r["pred"], "tail": r["tail"]}
        for r in results
        if not r["ok"]
    ]
    print(f"[GSM8K-50] {correct}/50 correct in {elapsed_s:.2f}s (comp_tokens={total_comp})", flush=True)
    if misses:
        print(f"  misses idx={[m['idx'] for m in misses]}", flush=True)
    return {
        "correct": correct,
        "total": len(items),
        "elapsed_s": round(elapsed_s, 2),
        "completion_tokens": total_comp,
        "misses": misses,
    }


def run_functional_checks(url: str, model: str):
    checks = []

    def record(name, fn):
        t0 = time.perf_counter()
        try:
            passed, detail = fn()
        except Exception as e:
            passed, detail = False, f"exception: {e}"
        dt = time.perf_counter() - t0
        status = "PASS" if passed else f"FAIL ({detail})"
        print(f"  [func {len(checks)+1:02d}/17] {name:22s}: {status} ({dt:.2f}s)", flush=True)
        checks.append({
            "name": name,
            "passed": bool(passed),
            "elapsed_s": round(dt, 3),
            "detail": "" if passed else str(detail)[:400],
        })

    def req_chat(messages, **kwargs):
        payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 512}
        payload.update(kwargs)
        data, _, err = post_json(url, payload, timeout=180)
        if err:
            raise RuntimeError(err)
        ch = data["choices"][0]
        return data, ch, ch["message"]

    # 1. basic_factual
    def c01():
        _, _, msg = req_chat([{"role": "user", "content": "What is the capital of France? Answer in one word."}], reasoning_effort="low")
        c = (msg.get("content") or "").strip()
        return ("paris" in c.lower()), f"content={c!r}"

    # 2. streaming_sse
    def c02():
        res, err = post_stream(url, {
            "model": model,
            "messages": [{"role": "user", "content": "List the first 10 prime numbers separated by commas."}],
            "temperature": 0.0,
            "reasoning_effort": "low",
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        if err:
            return False, err
        ok = res["deltas"] >= 2 and res["saw_done"]
        return ok, f"deltas={res['deltas']} saw_done={res['saw_done']}"

    # 3. reasoning_low
    def c03():
        _, _, msg = req_chat([{"role": "user", "content": "Compute 23 * 19."}], reasoning_effort="low")
        c = msg.get("content") or ""
        return ("437" in c), f"content={c!r}"

    # 4. reasoning_high
    def c04():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Compute (17^5 mod 97). Give the final integer."}],
            reasoning_effort="high",
            max_tokens=1024,
        )
        c = msg.get("content") or ""
        r = msg.get("reasoning") or msg.get("reasoning_content") or ""
        return ("68" in c and len(r.strip()) > 0), f"len_r={len(r)} content={c[-200:]!r}"

    # 5. max_tokens_cap
    def c05():
        data, ch, _ = req_chat(
            [{"role": "user", "content": "Write a 500-word essay on ocean currents."}],
            reasoning_effort="low",
            max_tokens=20,
        )
        comp = (data.get("usage") or {}).get("completion_tokens", 999)
        fr = ch.get("finish_reason")
        return (comp <= 22 and fr == "length"), f"comp={comp} finish_reason={fr}"

    # 6. stop_sequence
    def c06():
        _, ch, msg = req_chat(
            [{"role": "user", "content": "Output the integers from 1 up to 10 separated by commas on a single line."}],
            reasoning_effort="low",
            stop=["6"],
        )
        c = msg.get("content") or ""
        ok = (ch.get("finish_reason") == "stop") and ("6" not in c) and ("5" in c) and ("1" in c)
        return ok, f"finish={ch.get('finish_reason')} stop_reason={ch.get('stop_reason')} content={c!r}"

    # 7. json_object_mode
    def c07():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Return a JSON object with keys 'name' (string 'Alice') and 'age' (integer 30)."}],
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
        c = msg.get("content") or ""
        obj = json.loads(c)
        return (obj.get("name") == "Alice" and obj.get("age") == 30), f"obj={obj!r}"

    # 8. json_schema_mode
    def c08():
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "number"},
                "raining": {"type": "boolean"},
            },
            "required": ["city", "temp_c", "raining"],
            "additionalProperties": False,
        }
        _, _, msg = req_chat(
            [{"role": "user", "content": "Generate a fictional weather report JSON for Seattle at 14.5 C and raining."}],
            reasoning_effort="low",
            response_format={"type": "json_schema", "json_schema": {"name": "weather_report", "strict": True, "schema": schema}},
        )
        c = msg.get("content") or ""
        obj = json.loads(c)
        ok = (
            set(obj.keys()) == {"city", "temp_c", "raining"}
            and isinstance(obj["city"], str)
            and isinstance(obj["temp_c"], (int, float))
            and not isinstance(obj["temp_c"], bool)
            and isinstance(obj["raining"], bool)
        )
        return ok, f"obj={obj!r}"

    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        },
    }
    search_tool = {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search technical documentation",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }

    # 9. tool_call_auto
    def c09():
        _, _, msg = req_chat(
            [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
            tools=[weather_tool],
            tool_choice="auto",
            reasoning_effort="low",
        )
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return False, f"no tool_calls content={msg.get('content')!r}"
        fn = tcs[0].get("function") or {}
        args = json.loads(fn.get("arguments") or "{}")
        ok = fn.get("name") == "get_weather" and "tokyo" in str(args.get("location", "")).lower() and str(args.get("unit", "")).lower() == "celsius"
        return ok, f"fn={fn!r}"

    # 10. tool_call_forced
    def c10():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Look up CUDA graph capture docs."}],
            tools=[weather_tool, search_tool],
            tool_choice={"type": "function", "function": {"name": "search_docs"}},
            reasoning_effort="low",
        )
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return False, f"no tool_calls content={msg.get('content')!r}"
        fn = tcs[0].get("function") or {}
        args = json.loads(fn.get("arguments") or "{}")
        ok = fn.get("name") == "search_docs" and isinstance(args.get("query"), str) and len(args["query"].strip()) > 0
        return ok, f"fn={fn!r}"

    # 11. tool_call_none
    def c11():
        _, _, msg = req_chat(
            [{"role": "user", "content": "What is 2+2?"}],
            tools=[weather_tool],
            tool_choice="none",
            reasoning_effort="low",
        )
        tcs = msg.get("tool_calls") or []
        c = msg.get("content") or ""
        return (len(tcs) == 0 and "4" in c), f"tcs={tcs!r} content={c!r}"

    # 12. tool_call_multi_turn
    def c12():
        msgs = [
            {"role": "user", "content": "Weather in Berlin?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call12345",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location": "Berlin", "unit": "celsius"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call12345",
                "name": "get_weather",
                "content": '{"temp_c": 22, "condition": "sunny"}',
            },
        ]
        _, _, msg = req_chat(msgs, tools=[weather_tool], tool_choice="auto", reasoning_effort="low")
        tcs = msg.get("tool_calls") or []
        c = msg.get("content") or ""
        ok = (len(tcs) == 0) and ("22" in c) and ("sunny" in c.lower())
        return ok, f"tcs={tcs!r} content={c!r}"

    # 13. tool_call_parallel
    def c13():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Call get_weather for both Tokyo and Paris in celsius."}],
            tools=[weather_tool],
            tool_choice="auto",
            reasoning_effort="low",
        )
        tcs = msg.get("tool_calls") or []
        locs = " ".join((tc.get("function") or {}).get("arguments", "") for tc in tcs).lower()
        ok = len(tcs) >= 2 and "tokyo" in locs and "paris" in locs
        return ok, f"tcs={tcs!r}"

    # 14. code_lru_5of5
    def c14():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Implement a clean O(1) Python class LRUCache(capacity: int) with get(key: int) -> int (returns -1 if missing) and put(key: int, value: int) -> None using only Python stdlib. Wrap ONLY the class code in a ```python fenced block."}],
            reasoning_effort="high",
            max_tokens=3072,
        )
        cont = msg.get("content") or ""
        m = re.search(r"```python\s*(.*?)```", cont, re.S)
        code = m.group(1) if m else cont
        ns = {}
        exec(code, ns, ns)
        LRUCache = ns["LRUCache"]
        passed = 0
        c = LRUCache(2)
        c.put(1, 1); c.put(2, 2)
        if c.get(1) == 1: passed += 1
        c.put(3, 3)
        if c.get(2) == -1: passed += 1
        c.put(4, 4)
        if c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4: passed += 1
        c.put(3, 30); c.put(5, 5)
        if c.get(3) == 30 and c.get(4) == -1: passed += 1
        c2 = LRUCache(1)
        c2.put(10, 10); c2.put(20, 20)
        if c2.get(10) == -1 and c2.get(20) == 20: passed += 1
        return (passed == 5), f"passed={passed}/5"

    # 15. code_merge_intervals
    def c15():
        _, _, msg = req_chat(
            [{"role": "user", "content": "Write a Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] that merges all overlapping intervals and returns them sorted by start. Wrap ONLY the function code in a ```python fenced block."}],
            reasoning_effort="low",
            max_tokens=1536,
        )
        cont = msg.get("content") or ""
        m = re.search(r"```python\s*(.*?)```", cont, re.S)
        code = m.group(1) if m else cont
        ns = {}
        exec(code, ns, ns)
        fn = ns["merge_intervals"]
        cases = [
            ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
            ([[1, 4], [4, 5]], [[1, 5]]),
            ([], []),
            ([[5, 7], [1, 2], [2, 6]], [[1, 7]]),
            ([[1, 10], [2, 3], [4, 5]], [[1, 10]]),
        ]
        for inp, exp in cases:
            got = fn([list(x) for x in inp])
            if got != exp:
                return False, f"inp={inp} got={got} exp={exp}"
        return True, ""

    # 16. multi_step_math
    def c16():
        _, _, msg = req_chat(
            [{"role": "user", "content": "A store sells apples for $2 and pears for $3. Sam buys 3 times as many apples as pears, spends $108 total, and packs them into boxes holding 6 fruits each. How many full boxes does he fill? End with the final integer."}],
            reasoning_effort="low",
            max_tokens=1024,
        )
        cont = msg.get("content") or ""
        pred = extract_number(cont)
        return num_equal(pred, "8"), f"pred={pred} content={cont[-200:]!r}"

    # 17. long_ctx_needle
    def c17():
        para = (
            "Telemetry frame check completed with nominal thermal margin across optical interconnects, "
            "RoCE queue pair buffers remain balanced under steady-state tensor-parallel reductions, "
            "and periodic storage scrubber sweeps reported zero checksum anomalies in rack diagnostics. "
        )
        chunks = [f"[Segment {i:03d}] " + para * 2 for i in range(55)]
        chunks.insert(len(chunks) // 2, "[CRITICAL RECORD] The vault verification code is COBALT-ORCHARD-4917.")
        doc = "\n".join(chunks)
        _, _, msg = req_chat(
            [{"role": "user", "content": f"Read the log below and reply with ONLY the exact vault verification code.\n\n{doc}"}],
            reasoning_effort="low",
            max_tokens=256,
        )
        c = msg.get("content") or ""
        return ("COBALT-ORCHARD-4917" in c), f"content={c!r}"

    suite = [
        ("basic_factual", c01),
        ("streaming_sse", c02),
        ("reasoning_low", c03),
        ("reasoning_high", c04),
        ("max_tokens_cap", c05),
        ("stop_sequence", c06),
        ("json_object_mode", c07),
        ("json_schema_mode", c08),
        ("tool_call_auto", c09),
        ("tool_call_forced", c10),
        ("tool_call_none", c11),
        ("tool_call_multi_turn", c12),
        ("tool_call_parallel", c13),
        ("code_lru_5of5", c14),
        ("code_merge_intervals", c15),
        ("multi_step_math", c16),
        ("long_ctx_needle", c17),
    ]
    for name, fn in suite:
        record(name, fn)

    passed_cnt = sum(1 for c in checks if c["passed"])
    print(f"[FUNCTIONAL] {passed_cnt}/{len(checks)} passed", flush=True)
    return {"passed": passed_cnt, "total": len(checks), "checks": checks}


def run_speed_probes(url: str, model: str):
    # Warmup (excluded)
    _, err = post_stream(url, {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in five words."}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    if err:
        raise RuntimeError(f"Warmup failed: {err}")

    prompt_c1 = (
        "Write a detailed, exhaustive technical explanation of how modern GPUs schedule warps, "
        "hide global memory latency, manage shared memory bank conflicts, and overlap tensor core "
        "execution with asynchronous global-to-shared copies. Use clear structured sections and at least 800 words."
    )
    prompts_c4 = [
        prompt_c1,
        "Write a detailed, exhaustive technical explanation of TCP congestion control vs RoCEv2 RDMA flow control, Priority Flow Control (PFC), ECN marking, head-of-line blocking, and deadlock avoidance in AI clusters. At least 800 words.",
        "Write a detailed, exhaustive technical explanation of B-trees vs LSM-trees, write amplification, compaction strategies, bloom filters, WAL recovery, and MVCC snapshot isolation in modern databases. At least 800 words.",
        "Write a detailed, exhaustive technical explanation of Linux CFS/EEVDF scheduling, NUMA balancing, hugepages, page cache writeback throttling, and io_uring submission/completion rings. At least 800 words.",
    ]

    def run_c1(temp: float, trials: int = 3):
        runs = []
        for i in range(trials):
            res, err = post_stream(url, {
                "model": model,
                "messages": [{"role": "user", "content": prompt_c1}],
                "temperature": temp,
                "reasoning_effort": "low",
                "max_tokens": 400,
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            if err:
                raise RuntimeError(f"c1 temp={temp} trial {i}: {err}")
            runs.append({
                "ttft_s": round(res["ttft_s"], 4),
                "decode_tok_s": round(res["decode_tok_s"], 2),
                "e2e_wall_tok_s": round(res["e2e_wall_tok_s"], 2),
                "comp_tokens": res["comp_tokens"],
            })
        out = {
            "mean_decode_tok_s": round(statistics.mean(r["decode_tok_s"] for r in runs), 2),
            "mean_e2e_wall_tok_s": round(statistics.mean(r["e2e_wall_tok_s"] for r in runs), 2),
            "mean_ttft_s": round(statistics.mean(r["ttft_s"] for r in runs), 3),
            "mean_comp_tokens": round(statistics.mean(r["comp_tokens"] for r in runs), 1),
            "trials": runs,
        }
        print(
            f"[SPEED c1 temp={temp}] decode={out['mean_decode_tok_s']} tok/s, "
            f"e2e_400={out['mean_e2e_wall_tok_s']} tok/s, ttft={out['mean_ttft_s']}s, tok={out['mean_comp_tokens']}",
            flush=True,
        )
        return out

    def run_c4(temp: float, trials: int = 2):
        runs = []
        for i in range(trials):
            def call(j):
                res, err = post_stream(url, {
                    "model": model,
                    "messages": [{"role": "user", "content": prompts_c4[j]}],
                    "temperature": temp,
                    "reasoning_effort": "low",
                    "max_tokens": 400,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })
                if err:
                    raise RuntimeError(err)
                return res

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(call, j) for j in range(4)]
                res_list = [f.result() for f in futs]

            t0 = min(r["t_start"] for r in res_list)
            t1 = max(r["t_end"] for r in res_list)
            t_first_any = min(r["t_first"] for r in res_list)
            total_comp = sum(r["comp_tokens"] for r in res_list)
            batch_wall_s = max(t1 - t0, 1e-6)
            decode_window_s = max(t1 - t_first_any, 1e-6)
            runs.append({
                "mean_per_user_decode_tok_s": round(statistics.mean(r["decode_tok_s"] for r in res_list), 2),
                "combined_decode_window_tok_s": round(max(total_comp - 4, 1) / decode_window_s, 2),
                "sum_per_user_decode_tok_s": round(sum(r["decode_tok_s"] for r in res_list), 2),
                "combined_e2e_wall_tok_s": round(total_comp / batch_wall_s, 2),
                "mean_ttft_s": round(statistics.mean(r["ttft_s"] for r in res_list), 3),
                "total_comp_tokens": total_comp,
            })
        out = {
            "mean_per_user_decode_tok_s": round(statistics.mean(r["mean_per_user_decode_tok_s"] for r in runs), 2),
            "mean_combined_decode_tok_s": round(statistics.mean(r["combined_decode_window_tok_s"] for r in runs), 2),
            "mean_sum_per_user_decode_tok_s": round(statistics.mean(r["sum_per_user_decode_tok_s"] for r in runs), 2),
            "mean_combined_e2e_wall_tok_s": round(statistics.mean(r["combined_e2e_wall_tok_s"] for r in runs), 2),
            "mean_ttft_s": round(statistics.mean(r["mean_ttft_s"] for r in runs), 3),
            "trials": runs,
        }
        print(
            f"[SPEED c4 temp={temp}] per_user={out['mean_per_user_decode_tok_s']} tok/s, "
            f"combined_window={out['mean_combined_decode_tok_s']} tok/s, "
            f"sum_per_user={out['mean_sum_per_user_decode_tok_s']} tok/s, "
            f"combined_e2e={out['mean_combined_e2e_wall_tok_s']} tok/s, ttft={out['mean_ttft_s']}s",
            flush=True,
        )
        return out

    return {
        "c1_temp0_400": run_c1(0.0, trials=3),
        "c1_temp03_400": run_c1(0.3, trials=3),
        "c4_temp03_400": run_c4(0.3, trials=2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gsm8k-cache", default=DEFAULT_GSM8K_CACHE)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--only", choices=["all", "gsm8k", "functional", "speed"], default="all")
    args = ap.parse_args()

    out = {"url": args.url, "model": args.model, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.only in ("all", "gsm8k"):
        out["gsm8k_50"] = run_gsm8k(args.url, args.model, args.gsm8k_cache, args.concurrency)
    if args.only in ("all", "functional"):
        out["functional_17"] = run_functional_checks(args.url, args.model)
    if args.only in ("all", "speed"):
        out["speed_probes"] = run_speed_probes(args.url, args.model)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved eval report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
