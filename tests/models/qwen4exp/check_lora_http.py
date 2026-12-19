"""Probe a dedicated, local Basalt server. See docs/models/qwen4-lora-qa.md."""
import argparse
import hashlib
import http.client
import json
import math
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from lora_reference import GDN, PINNED, ROUTED, SHARED, pinned_adapter, write_fixture


CHAT = "chat/completions"
PROMPT = ("Continue the numbered sequence below.\n"
          + "".join(f"Item {i:04d}\n" for i in range(1, 257))
          + "Write every item from 0257 through 1000, one per line. No introduction.")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pack_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Client:
    def __init__(self, args):
        self.port = args.port
        self.generations = {}
        self.draft = args.draft
        self.headers = {"Content-Type": "application/json"}
        if args.key_file:
            self.headers["Authorization"] = "Bearer " + args.key_file.read_text(encoding="utf-8").strip()
        models = self.api("models")["data"]
        check(len(models) == 1, "use a dedicated single-model test server")
        prompt = args.prompt.read_text(encoding="utf-8") if args.prompt else PROMPT
        self.body = {"model": models[0]["id"], "messages": [{"role": "user", "content": prompt}],
                     "max_tokens": args.tokens, "temperature": 0, "enable_thinking": False,
                     "session_id": "lora-isolation-test"}
        if not args.sample:
            self.body.update(logprobs=True, top_logprobs=3)

    @contextmanager
    def request(self, route, body, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        try:
            data = json.dumps(body) if body is not None else None
            c.request("POST" if data else "GET", "/v1/" + route, data, self.headers)
            r = c.getresponse()
            if r.status != status:
                raise AssertionError(f"{route} expected {status}, got {r.status}: {r.read(512)!r}")
            if route in (CHAT, "completions") and status == 200:
                expected = self.generations[body["lora"]] if body.get("lora") else None
                check(r.getheader("X-LoRA-Generation") == expected, "wrong generation header")
            yield r
        finally:
            c.close()

    def api(self, route, body=None, status=200):
        with self.request(route, body, status) as response:
            return json.load(response)

    def registry(self):
        return {r["lora_name"]: r["generation"] for r in self.api("lora_adapters")["data"]}

    def control(self, action, name, status=200):
        out = self.api(action + "_lora_adapter", {"lora_name": name}, status)
        if status == 200:
            check(out["lora_name"] == name, f"wrong adapter in {action}")
            if action == "load":
                self.generations[name] = str(out["generation"])
            else:
                check(self.generations.pop(name) == str(out["generation"]), "wrong generation unloaded")
            return out["generation"]

    def stream(self, body, on_first):
        entries = []
        last = None
        with self.request(CHAT, dict(body, stream=True)) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                last = json.loads(payload)
                check("error" not in last, last.get("error"))
                choice = last["choices"][0]
                entries.extend(choice.get("logprobs", {}).get("content", []))
                if entries and on_first:
                    on_first()
                    on_first = None
            else:
                raise AssertionError("stream closed before [DONE]")
        check(last and on_first is None and last["choices"][0]["finish_reason"], "incomplete stream")
        return last, entries

    def run(self, on_first=None, **selection):
        body = {**self.body, **selection}
        if on_first:
            out, entries = self.stream(body, on_first)
        else:
            out = self.api(CHAT, body)
            entries = out["choices"][0]["logprobs"]["content"]
        timings = out["timings"]
        check(out["usage"]["prompt_tokens_details"]["cached_tokens"] == timings["cache_n"] == 0,
              "unexpected cross-request prompt reuse")
        check(timings["prompt_n"] > 0 and timings["predicted_n"] >= 8 and len(entries) >= 8,
              "insufficient prompt/decode coverage")
        if self.draft == "on":
            check(timings.get("draft_n", 0) > 0, "no draft proposals observed")
        if self.draft == "off":
            check(timings.get("draft_n") == 0, "missing or nonzero draft count")
        check(all(math.isfinite(e["logprob"]) and e["top_logprobs"] for e in entries), "bad logprobs")
        return {"tokens": digest([e["bytes"] for e in entries]), "first": digest(entries[0]),
                "later": digest(entries[1:]), "timings": timings}


def same(out, ref, stage):
    for field in ("tokens", "first", "later"):
        check(out[field] == ref[field], f"{stage}: {field} changed")


def exercise(c, root, sample=False):
    check(not c.registry(), "test server already has adapters")
    with ExitStack() as stack:
        def fixture(seed, **kw):
            path = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=root, prefix="qa_")))
            write_fixture(path, seed, **kw)
            return path

        def load(path):
            generation = c.control("load", path.name)
            stack.callback(c.control, "unload", path.name)
            return generation

        a = fixture(13)
        if sample:
            start = time.perf_counter()
            load(a)
            load_ms = 1000 * (time.perf_counter() - start)
            return {"load_ms": load_ms, "timings": c.api(CHAT, dict(c.body, lora=a.name))["timings"]}

        b = fixture(37)
        bad = fixture(13, layers=[0])
        base = c.run()
        c.control("load", bad.name, 400)
        check(not c.registry(), "invalid target registered")
        # A is explicitly unloaded and its name re-bound before exit.
        gen = c.control("load", a.name)
        try:
            other = load(b)
            check(gen != other and c.registry() == {a.name: gen, b.name: other}, "registration mismatch")
            c.control("load", a.name, 400)
            same(c.run(lora=None), base, "explicit null")
            raw = c.api("completions", {"model": c.body["model"], "lora": a.name,
                                       "prompt": "One, two,", "temperature": 0, "max_tokens": 8})
            check(raw["usage"]["completion_tokens"] > 0, "empty raw completion")
            left = c.run(lora=a.name)
            right = c.run(lora=b.name)
            for field in ("first", "later"):
                check(len({ref[field] for ref in (base, left, right)}) == 3, f"indistinct {field} distributions")
            same(c.run(lora=b.name), right, "same adapter twice")

            # Competing HTTP requests are allowed to queue, not to change a live binding.
            with ThreadPoolExecutor(max_workers=2) as pool:
                queued = []

                def during_stream():
                    c.control("unload", a.name, 409)
                    queued.extend([pool.submit(c.run), pool.submit(c.run, lora=b.name)])

                same(c.run(on_first=during_stream, lora=a.name), left, "pinned stream")
                same(queued[0].result(), base, "concurrent stock")
                same(queued[1].result(), right, "concurrent B")
        finally:
            c.control("unload", a.name)
        c.api(CHAT, dict(c.body, lora=a.name), 400)
        shutil.copyfile(b / "adapter_model.safetensors", a / "adapter_model.safetensors")
        check(load(a) != gen, "stale generation on alias reuse")
        same(c.run(lora=a.name), right, "alias A reloaded with B weights")
        same(c.run(), base, "adapter omitted after generation change")
    check(not c.registry(), "adapter left registered")
    same(c.run(), base, "stock after unload")
    return {"base": base, "a": left, "b": right}


def exercise_pinned(c, root, name):
    """Isolate each new projection so a functioning QSA o_proj cannot hide a missing delta."""
    adapter = pinned_adapter(root, name)
    check(not c.registry(), "test server already has adapters")
    cases = {"base": c.run()}
    with ExitStack() as stack:
        def load(label):
            generation = c.control("load", label)
            stack.callback(c.control, "unload", label)
            return generation

        generation = load(adapter.name)
        cases[name] = c.run(lora=name)
        isolated = [("gdn", 43, GDN), ("shared", 53, SHARED)]
        if name != "trial-14":
            isolated.append(("routed", 73, ROUTED))
        for label, seed, target in isolated:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=root, prefix="qa_")))
            write_fixture(folder, seed, target=target)
            check(load(folder.name) != generation, "generation reused")
            cases[label] = c.run(lora=folder.name)
            same(c.run(), cases["base"], f"base after {label}")
        same(c.run(lora=name), cases[name], "trained adapter after synthetic adapters")
    check(not c.registry(), "adapter left registered")
    same(c.run(), cases["base"], "base after unload")
    pinned_adapter(root, name)
    for field in ("first", "later"):
        check(len({ref[field] for ref in cases.values()}) == len(cases), f"indistinct {field} distributions")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="same trusted directory as --lora-root")
    parser.add_argument("--pack", type=Path, help="exact served .basalt file, hashed before and after the checks")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--draft", choices=("on", "off"), help="require or reject observed draft proposals")
    parser.add_argument("--against", type=Path, help="compare greedy token hashes against earlier JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stock-only", action="store_true", help="one reference request, no adapter API")
    mode.add_argument("--pinned", choices=PINNED, help="check a SHA-pinned adapter and isolated residual writers")
    mode.add_argument("--sample", choices=("base", "a"), help="one request, no logprobs or pack hashing")
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--prompt", type=Path, help="UTF-8 prompt instead of the deterministic sequence")
    args = parser.parse_args()
    if not args.stock_only and args.sample != "base" and not (args.root and args.root.is_dir()):
        parser.error("--root must be an existing dedicated test directory")
    if args.sample and (args.draft or args.against):
        parser.error("--sample omits parity checks; do not combine it with --draft or --against")
    if args.tokens < 8:
        parser.error("--tokens must be at least 8")
    if not args.sample and not args.pack:
        parser.error("--pack is required for parity checks")
    c = Client(args)
    if args.sample:
        out = {"timings": c.api(CHAT, c.body)["timings"]} if args.sample == "base" else exercise(c, args.root, True)
        check(out["timings"]["cache_n"] == 0, "not a cold prompt")
        print(json.dumps(out))
        return
    before = pack_hash(args.pack)
    try:
        if args.pinned:
            cases = exercise_pinned(c, args.root, args.pinned)
        else:
            cases = {"base": c.run()} if args.stock_only else exercise(c, args.root)
    finally:
        check(pack_hash(args.pack) == before, "pack SHA-256 changed")
    request_hash = digest({k: v for k, v in c.body.items() if k != "model"})
    if args.against:
        ref = json.loads(args.against.read_bytes())
        check(ref["request_sha256"] == request_hash and "base" in ref["cases"], "not the same reference input")
        check(ref["pack_sha256"] == before, "not the same pack")
        check(set(ref["cases"]) == {"base"} or ref["cases"].keys() == cases.keys(),
              "not the same set of adapters")
        for label, old in ref["cases"].items():
            check(cases[label]["tokens"] == old["tokens"], f"{label} greedy tokens differ from reference")
    print(json.dumps({"pack_sha256": before, "request_sha256": request_hash, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
