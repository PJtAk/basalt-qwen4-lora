"""Two turns on a fresh local Basalt server. See docs/models/qwen4-lora-prefix.md."""
import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from check_lora_http import CHAT, Client, check, digest, pack_hash


# Same two turns as the 8 GB lab's test 15; the second includes the actual first answer.
ITEMS = "\n".join(f"Item {i:04d} has status OK in segment {i % 11}." for i in range(300))
FIRST = ITEMS + "\nSummarize observations using three concise paragraphs."
NEXT = "Explain the significance and limits of these observations in at least 100 words."


def read_stream(response, started):
    """TTFT is first visible text, not the role chunk. Usage can arrive after the finish chunk."""
    usage = timings = finish = ttft = None
    content, entries = [], []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        check("error" not in event, event.get("error"))
        timings = event.get("timings") or timings
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            fragment = choice.get("delta", {}).get("content")
            if fragment:
                if ttft is None:
                    ttft = time.perf_counter() - started
                content.append(fragment)
            entries.extend((choice.get("logprobs") or {}).get("content", []))
            finish = choice.get("finish_reason") or finish
    else:
        raise AssertionError("stream closed before [DONE]")
    wall = time.perf_counter() - started
    check(ttft is not None and finish in ("length", "stop") and timings and usage, "incomplete response")
    check(timings["predicted_n"] == usage["completion_tokens"] >= len(entries) >= 8,
          "missing generated tokens or content logprobs")
    check(usage["prompt_tokens_details"]["cached_tokens"] == timings["cache_n"] >= 0
          and timings["prompt_n"] + timings["cache_n"] == usage["prompt_tokens"]
          and timings["prompt_n"] > 0, "inconsistent prompt accounting")
    check(math.isfinite(timings["prompt_ms"]) and timings["prompt_ms"] >= 0, "invalid prefill time")
    check(all(e["bytes"] and math.isfinite(e["logprob"]) and e["top_logprobs"] for e in entries),
          "invalid token or logprobs")
    answer = "".join(content)
    return answer, {
        "generation": response.getheader("X-LoRA-Generation"), "usage": usage, "timings": timings,
        "finish": finish, "ttft_s": round(ttft, 6), "wall_s": round(wall, 6),
        "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(), "tokens": [bytes(e["bytes"]).hex() for e in entries],
        "logprobs": [e["logprob"] for e in entries],
        "first_sha256": digest(entries[0]), "later_sha256": digest(entries[1:]),
    }


def two_turns(client, name):
    args = dict(client.body, stream=True, stream_options={"include_usage": True}, session_id="prefix-check")
    if name:
        args["lora"] = name
    messages = [{"role": "user", "content": FIRST}]
    rows = {}
    for turn in ("first", "next"):
        body = dict(args, messages=messages)
        fingerprint = digest(body)
        start = time.perf_counter()
        # Client.request also checks that the generation header is exactly the registered one (absent on base).
        with client.request(CHAT, body) as response:
            answer, row = read_stream(response, start)
            # [DONE] arrives before the handler releases its pin. Wait for HTTP/1.0 EOF before unload.
            response.read()
        rows[turn] = dict(row, request_sha256=fingerprint)
        if turn == "first":
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": NEXT}]
    return rows


def exercise(client, names):
    check(not client.registry(), "use a dedicated server with an empty registry")
    cases = {}
    with ExitStack() as stack:
        generations = set()
        for name in names:
            generation = client.control("load", name)
            stack.callback(client.control, "unload", name)
            check(generation > 0 and generation not in generations, "invalid or duplicate generation")
            generations.add(generation)
        # Keep names loaded to test identity boundaries, not just unload invalidation.
        for name in (None, *names):
            cases[name or "base"] = two_turns(client, name)
    if names:
        # Use the same name and prompt immediately after unloading a warm generation.
        name = names[-1]
        generation = client.control("load", name)
        try:
            check(generation > 0 and generation not in generations, "generation reused after reload")
            cases[f"{name}@reload"] = two_turns(client, name)
        finally:
            client.control("unload", name)
    check(not client.registry(), "adapter left registered")
    return cases


def compare(row, ref):
    """Only compare chosen logprobs while the token histories and the picked token match."""
    n = 0
    for a, b in zip(row["tokens"], ref["tokens"]):
        if a != b:
            break
        n += 1
    diffs = [abs(row["logprobs"][i] - ref["logprobs"][i]) for i in range(n)]
    return {"matching_prefix_n": n, "max_abs_logprob_diff_on_prefix": max(diffs, default=None),
            "equal_tokens": row["tokens"] == ref["tokens"] and row["answer_sha256"] == ref["answer_sha256"],
            "equal_first": row["first_sha256"] == ref["first_sha256"],
            "equal_later": row["later_sha256"] == ref["later_sha256"]}


def validate(result, ref=None):
    """Keep isolation, cache coverage and numeric findings distinct, even on a failed check."""
    problems = []
    if ref is not None:
        check(not ref["failures"] and ref["draft"] == "off", "use a passing direct reference")
        check(ref["model"] == result["model"] and ref["context"] == result["context"]
              and ref["pack_sha256"] == result["pack_sha256"] and list(ref["cases"]) == list(result["cases"]),
              "reference model, context, pack or adapter order differs")
    for label, rows in result["cases"].items():
        first = rows["first"]["usage"]["prompt_tokens"]
        if first < 2048 or rows["next"]["usage"]["prompt_tokens"] <= first:
            problems.append(f"{label}: short or truncated two-turn workload")
        for turn, row in rows.items():
            tag = f"{label}/{turn}"
            counts = row["timings"]
            hit = counts["cache_n"]
            if turn == "first" and hit:
                problems.append(f"{tag}: unexpected reuse on fresh identity ({hit})")
            if turn == "next":
                if result["expect"] == "cold" and hit:
                    problems.append(f"{tag}: control reused {hit} tokens")
                if result["expect"] == "warm" and (hit < first * 0.9 or counts["prompt_n"] > first * 0.1):
                    problems.append(f"{tag}: insufficient reuse ({hit} cached, {counts['prompt_n']} new)")
            proposals = counts.get("draft_n")
            if proposals is None or proposals < 0 or bool(proposals) != (result["draft"] == "on"):
                problems.append(f"{tag}: unexpected draft count {proposals}")
            if ref is None:
                continue
            old = ref["cases"][label][turn]
            if old["request_sha256"] != row["request_sha256"]:
                problems.append(f"{tag}: input changed; cannot compare outputs")
                continue
            matched = row["comparison"] = compare(row, old)
            if not matched["equal_tokens"] or row["finish"] != old["finish"]:
                problems.append(f"{tag}: greedy output or finish changed")
            if result["draft"] == "off" and not (matched["equal_first"] and matched["equal_later"]):
                problems.append(f"{tag}: logprob fingerprint drift; inspect comparison and placement")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", action="append", default=[], metavar="NAME",
                        help="also load this local adapter; repeat for more identities")
    parser.add_argument("--expect", choices=("cold", "warm"), required=True, help="expected second turn")
    parser.add_argument("--draft", choices=("off", "on"), default="off")
    parser.add_argument("--against", type=Path, help="compare against a direct JSON report")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--pack", type=Path, help="optionally hash the served pack once after all timings")
    parser.set_defaults(tokens=128, sample=False, prompt=None)
    args = parser.parse_args()
    if "base" in args.adapter or len(set(args.adapter)) != len(args.adapter):
        parser.error("use distinct adapter names; 'base' is reserved")
    ref = json.loads(args.against.read_bytes()) if args.against else None
    client = Client(args)
    status = client.api("status")
    check(status["concurrency"]["serving"] == 1, "use a single serving slot")
    result = {"expect": args.expect, "draft": args.draft, "model": client.body["model"],
              "context": status["cache_max_tokens"], "cases": exercise(client, args.adapter),
              "pack_sha256": pack_hash(args.pack) if args.pack else None}
    result["failures"] = validate(result, ref)
    print(json.dumps(result, allow_nan=False))
    for failure in result["failures"]:
        print(failure, file=sys.stderr)
    return int(bool(result["failures"]))


if __name__ == "__main__":
    sys.exit(main())
