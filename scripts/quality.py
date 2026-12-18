import argparse, json, re, time, urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "mistralai/NemoChonk-Flash-422B-A24B-Preview"

def post(payload, timeout=180):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results = {}

    r1, dt1 = post({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Compute (17^5 mod 97) and explain each step briefly. Give the final integer at the end."}],
        "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high", "max_tokens": 1024,
    })
    m1 = r1["choices"][0]["message"]
    reas1 = m1.get("reasoning") or m1.get("reasoning_content") or ""
    cont1 = m1.get("content") or ""
    print("[Q1 math]", round(dt1, 2), "s usage=", r1.get("usage"))
    results["math_high"] = {
        "elapsed_s": round(dt1, 3), "usage": r1.get("usage"),
        "reasoning_len": len(reas1), "content": cont1, "has_expected_answer": "68" in cont1,
    }

    r2, dt2 = post({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Implement a clean O(1) Python class LRUCache(capacity: int) with get(key: int) -> int (returns -1 if missing) and put(key: int, value: int) -> None using only Python stdlib. Wrap ONLY the class code in a ```python fenced block."}],
        "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high", "max_tokens": 3072,
    })
    m2 = r2["choices"][0]["message"]
    reas2 = m2.get("reasoning") or m2.get("reasoning_content") or ""
    cont2 = m2.get("content") or ""
    m = re.search(r"```python\s*(.*?)```", cont2, re.S)
    code = m.group(1) if m else cont2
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
    print("[Q2 LRU code]", round(dt2, 2), "s passed=", passed, "/5 usage=", r2.get("usage"))
    results["coding_lru"] = {
        "elapsed_s": round(dt2, 3), "usage": r2.get("usage"),
        "reasoning_len": len(reas2), "tests_passed": passed, "tests_total": 5, "code": code,
    }

    r3, dt3 = post({
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["location"]}}}],
        "tool_choice": "auto", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": 512,
    })
    m3 = r3["choices"][0]["message"]
    tcs = m3.get("tool_calls") or []
    tc_ok = bool(tcs and tcs[0].get("function", {}).get("name") == "get_weather" and "Tokyo" in tcs[0]["function"]["arguments"])
    print("[Q3 tool_call]", round(dt3, 2), "s ok=", tc_ok, "tool_calls=", tcs)
    results["tool_calling"] = {"elapsed_s": round(dt3, 3), "usage": r3.get("usage"), "ok": tc_ok, "tool_calls": tcs}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    assert results["math_high"]["has_expected_answer"], "Math failed"
    assert results["coding_lru"]["tests_passed"] == 5, "LRU failed"
    assert results["tool_calling"]["ok"], "Tool calling failed"
    print("ALL QUALITY CHECKS PASSED!")

if __name__ == "__main__":
    main()
