"""Native llama.cpp /completion only. No remote endpoint, user data, or model downloads."""
from pathlib import Path
import http.client
import time
import json
import math
import hashlib

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "lock.json").read_text(encoding="utf-8"))
LENGTHS = (512, 4096)
OUTPUT = 128
REPEATS = 5
CTX = 8192


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes((dump(obj) + "\n").encode())
    tmp.replace(path)


def append(path, obj):
    with Path(path).open("a", encoding="utf-8", newline="\n") as f:
        f.write(dump(obj) + "\n")


def verify_file(path, spec, guard=lambda: None):
    if path.stat().st_size != spec["size"]:
        raise ValueError("wrong size for " + path.name)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            guard()
            h.update(block)
    if h.hexdigest() != spec["sha256"]:
        raise ValueError("SHA256 mismatch " + path.name)
    return h.hexdigest()


def request(port, route, body=None, timeout=15):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        con.request("GET" if body is None else "POST", route,
                    None if body is None else dump(body).encode(),
                    {"Content-Type": "application/json", "Accept-Encoding": "identity"})
        rsp = con.getresponse()
        if rsp.status != 200:
            raise RuntimeError(f"{route} HTTP {rsp.status}")
        return json.load(rsp)
    finally:
        con.close()


def prompts(port):
    # Synthetic repository fixtures. Keep the instruction and suffix intact at both sizes.
    def ids(s):
        obj = request(port, "/tokenize", {"content": s, "add_special": False, "parse_special": False})
        a = obj["tokens"]
        if not a or any(type(n) is not int or n < 0 for n in a):
            raise ValueError("bad tokenization")
        return a
    head = ids("Review this Python worker retry fixture. Each row is an independent job.\n")
    rows = ids("".join(f"test_retry(job={i}, delay={i%7}, retries={i%5})\n" for i in range(640)))
    end = ids("\nFix this bug: def delay(d): return d.get('delay') or 30\n"
              "Preserve zero. Return 30 on missing or None. Supply code and tests.\n")
    out = {n: head + rows[:n-len(head)-len(end)] + end for n in LENGTHS}
    if any(len(a) != n for n, a in out.items()):
        raise ValueError("wrong token count")
    return out


def stream_events(response, guard):
    lines = []
    total = 0
    for raw in response:
        guard()
        total += len(raw)
        if total > 8 << 20:
            raise ValueError("unexpected SSE payload size")
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            data = "\n".join(lines)
            lines = []
            if data == "[DONE]":
                return
            yield json.loads(data)
    if lines:
        yield json.loads("\n".join(lines))


def validate(row):
    """Reject incomplete/cached or incomparable trials, never count them as zero."""
    for key in ("prompt_n", "predicted_n", "cache_n"):
        if type(row.get(key)) is not int:
            raise ValueError("bad or missing " + key)
    if row["cache_n"] or row["prompt_n"] != row["length"]:
        raise ValueError("prompt length or cached prefix")
    if row["predicted_n"] != OUTPUT or row["truncated"] or row["stop_type"] != "limit":
        raise ValueError("early stop or truncation")
    for k in ("ttft_ms", "elapsed_ms", "prompt_ms", "predicted_ms", "prefill_tps", "decode_tps"):
        v = row.get(k)
        if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
            raise ValueError("invalid " + k)
    if row["ttft_ms"] > row["elapsed_ms"]:
        raise ValueError("invalid first content time")
    for name, key in [("prompt", "prefill_tps"), ("predicted", "decode_tps")]:
        # b13171 server_slot_stats::n_gen_steps excludes the token from prefill logits.
        steps = row[name+"_n"] - int(name=="predicted")
        if not math.isclose(row[key], 1000 * steps / row[name+"_ms"], rel_tol=.0001):
            raise ValueError("inconsistent " + key)


def trial(port, tokens, row, trace, guard=lambda: None, timeout=240):
    row.update(length=len(tokens), prompt_sha=digest(dump(tokens).encode()))
    body = {"prompt": tokens, "n_predict": OUTPUT, "ignore_eos": True, "seed": 42,
            "temperature": 0, "stream": True, "cache_prompt": False, "id_slot": 0}
    msg = dump(body).encode()
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    first = None
    final = None
    out = hashlib.sha256()
    guard()
    start = time.perf_counter_ns()
    try:
        con.request("POST", "/completion", msg, {"Content-Type":"application/json",
                    "Accept":"text/event-stream", "Accept-Encoding":"identity"})
        rsp = con.getresponse()
        if rsp.status != 200 or "text/event-stream" not in rsp.getheader("content-type", ""):
            raise ValueError(f"not an SSE completion, HTTP {rsp.status}")
        for e in stream_events(rsp, guard):
            t = (time.perf_counter_ns()-start) / 1e6
            if t > timeout * 1000:
                raise TimeoutError("request exceeded deadline")
            if "error" in e:
                raise ValueError("engine error in SSE")
            content = e.get("content", "")
            if not isinstance(content, str):
                raise ValueError("invalid content")
            if content and first is None:
                first = t
            out.update(content.encode())
            trace.append([round(t, 4), len(content.encode()), bool(e.get("stop"))])
            if e.get("stop") is True:
                final = e
                break
    finally:
        con.close()
    if final is None or first is None:
        raise ValueError("missing terminal event or generated content")
    times = final["timings"]
    row.update(ttft_ms=first, elapsed_ms=t, output_sha=out.hexdigest(),
               stop_type=final.get("stop_type"), truncated=final.get("truncated", True),
               chunks=len(trace), prompt_n=times["prompt_n"], cache_n=times.get("cache_n"),
               predicted_n=times["predicted_n"], prompt_ms=times["prompt_ms"],
               predicted_ms=times["predicted_ms"], prefill_tps=times["prompt_per_second"],
               decode_tps=times["predicted_per_second"])
    validate(row)
    if final.get("tokens_predicted", OUTPUT) != OUTPUT or final.get("tokens_evaluated", len(tokens)) != len(tokens):
        raise ValueError("terminal count mismatch")
