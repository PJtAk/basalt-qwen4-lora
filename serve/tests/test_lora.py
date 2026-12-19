"""Real HTTP server and ProcessEngine pipes, using a deterministic child instead of a GPU."""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.lora import REQUEST_KEY
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
LOAD = "/v1/load_lora_adapter"
UNLOAD = "/v1/unload_lora_adapter"
LIST = "/v1/lora_adapters"
RAW = "/v1/completions"
CHAT = "/v1/chat/completions"

CHILD = r"""
import sys, time
from pathlib import Path
root = Path(sys.argv[sys.argv.index("--lora-root") + 1])
print("INFO context=4096 lora=1 text_prompt=1", flush=True)
print("READY 4096 stop", flush=True)
entries = {0: "_"}
pipe = sys.stdin.buffer
while line := pipe.readline():
    words = line.decode().split()
    if words[0] == "QUIT":
        break
    if words[0] == "LORA":
        gen = int(words[2])
        if words[1] == "LOAD":
            assert len(words) == 4 and gen not in entries
            if words[3] == "invalid":
                print("LORA ERR invalid PEFT", flush=True)
                continue
            if words[3] == "wrongack":
                print("LORA OK 0", flush=True)
                continue
            entries[gen] = words[3][0]
        else:
            assert words[1] == "UNLOAD" and len(words) == 3
            del entries[gen]
        print("LORA OK", gen, flush=True)
    if words[0] in ("GENT", "GEN"):
        size = next(s for s in words[2:] if "=" not in s)
        if words[0] == "GENT":
            body = pipe.read(int(size))
            print("PT", len(body), words[1], flush=True)
            if body == b"hold":
                (root / "held").touch()
                end = time.monotonic() + 10
                while not (root / "release").exists() and time.monotonic() < end:
                    time.sleep(0.01)
        keys = [int(s[5:]) for s in words if s.startswith("lora=")]
        assert len(keys) <= 1
        print("T", ord(entries[keys[0] if keys else 0]), flush=True)
        print("DONE 1 4 0.1 0.2 length 0 0 0", flush=True)
"""


class LoRA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "LoRA adapters \u0416 \u65e5"
        for name in ("A", "B", "invalid", "wrongack"):
            d = self.root / name
            d.mkdir(parents=True)
            (d / "adapter_config.json").write_text("{}")
            (d / "adapter_model.safetensors").write_bytes(b"fixture")
        script = Path(tmp.name) / "child.py"
        script.write_text(CHILD)
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("fake", ["--lora-root", str(self.root)])
        self.addCleanup(self.engine.close)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path, body=None, expect=200, generation=None, cache_control=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=15)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            payload = response.read()
            self.assertEqual(response.status, expect, payload)
            if generation is not None:
                self.assertEqual(response.headers.get("X-LoRA-Generation"), str(generation))
            if cache_control is not None:
                self.assertEqual(response.headers.get("Cache-Control"), cache_control)
            if response.headers.get_content_type() == "text/event-stream":
                return payload
            return json.loads(payload)

    def test_select_text_chat_raw_ids_and_base(self):
        a = self.call(LOAD, {"lora_name": "A"})
        b = self.call(LOAD, {"lora_name": "B"})
        self.assertEqual(a, {"lora_name": "A", "generation": 1})
        self.assertEqual(self.call(LIST, cache_control="no-store")["data"], [a, b])
        chat = {"messages": [{"role": "user", "content": "hello"}], "enable_thinking": False,
                "lora": "A", "max_tokens": 1}
        self.assertEqual(self.call(CHAT, chat, generation=1)["choices"][0]["message"]["content"], "A")
        base_chat = {**chat, "lora": None}
        self.assertEqual(self.call(CHAT, base_chat)["choices"][0]["message"]["content"], "_")
        self.assertEqual(self.call(CHAT, {k: v for k, v in chat.items() if k != "lora"})
                         ["choices"][0]["message"]["content"], "_")
        for text_mode in (True, False):
            self.engine.info["text_prompt"] = int(text_mode)
            for name, result in (("A", "A"), ("B", "B"), (None, "_"), ("A", "A")):
                out = self.call(RAW, {"prompt": "same", "max_tokens": 1, "lora": name})
                self.assertEqual(out["choices"][0]["text"], result)
        self.assertEqual(self.call(RAW, {"prompt": "same", "max_tokens": 1})["choices"][0]["text"], "_")
        self.call(LOAD, {"lora_name": "A"}, 400)
        self.assertEqual(self.call(UNLOAD, {"lora_name": "A"}), a)
        self.call(RAW, {"prompt": "same", "lora": "A"}, 400)
        self.assertGreater(self.call(LOAD, {"lora_name": "A"})["generation"], b["generation"])

    def test_startup_registration_and_default_name(self):
        from serve.server import with_startup_lora
        self.svc.default_lora = "A"
        self.assertEqual(self.call(LIST), {"object": "list", "data": [], "default_lora": "A"})
        self.svc.load()
        called = []
        on_loaded = with_startup_lora(self.svc, "A", lambda: called.append(True))
        with self.svc.fifo:
            on_loaded()
            on_loaded()
        loaded = self.svc.lora.rows(self.engine)[0]
        self.assertEqual(loaded, {"lora_name": "A", "generation": 1})
        self.assertEqual(self.call(LIST)["data"], [loaded])
        self.assertEqual(called, [True, True])

    def test_refusals_do_not_register_or_fall_back(self):
        for name in ("", "..", "x/y", "x\\y", "/tmp", "a\nb", "x.", "A" * 65, "https://example.com", 12, "invalid"):
            self.call(LOAD, {"lora_name": name}, 400)
        self.call(LOAD, {"lora_name": "A", "lora_path": "/tmp"}, 400)
        self.assertEqual(self.call(LIST)["data"], [])
        self.call(RAW, {"prompt": "hi", "_lora": 1}, 400)
        self.call(RAW, {"prompt": "hi", "lora": "unknown", "stream": True}, 400)
        self.call(RAW, {"prompt": "hi", "lora": {"name": "A"}}, 400)
        self.call(LOAD, {"lora_name": "A"})
        for path in ("/v1/responses", "/v1/messages", "/api/v1/generate"):
            self.call(path, {"lora": "A", "prompt": "hi"}, 400)
        media = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        err = self.call(CHAT, {"lora": "A", "messages": [{"role": "user", "content": media}]}, 400)
        self.assertIn("text only", err["error"]["message"])
        self.assertEqual(self.svc.lora.users, {})
        del self.engine.info["lora"]
        self.call(RAW, {"prompt": "hi", "lora": "A"}, 400)
        self.call(LOAD, {"lora_name": "B"}, 400)

    def test_reload_uses_a_new_generation_on_both_prompt_paths(self):
        # A name may be reused. Only the pinned generation, never that name or the last
        # selection, can cross the engine pipe and select a cached prefix.
        req = {"prompt": "same history", "max_tokens": 1}
        pipe = self.engine.proc.stdin
        with mock.patch.object(pipe, "write", wraps=pipe.write) as writes:
            a = self.call(LOAD, {"lora_name": "A"})["generation"]
            self.call(RAW, dict(req, lora="A"), generation=a)
            self.call(RAW, dict(req, lora="A", stream=True), generation=a)
            with mock.patch.object(self.engine, "lora_command", side_effect=ValueError("refused")):
                self.call(UNLOAD, {"lora_name": "A"}, 400)
            self.call(RAW, dict(req, lora="A"), generation=a)
            self.call(UNLOAD, {"lora_name": "A"})
            self.call(RAW, req)
            b = self.call(LOAD, {"lora_name": "A"})["generation"]
            self.assertGreater(b, a)
            self.engine.info["text_prompt"] = 0
            self.call(RAW, dict(req, lora="A"), generation=b)
            self.call(RAW, req)
        heads = [call.args[0].splitlines()[0].split() for call in writes.call_args_list
                 if call.args[0].startswith(("GEN ", "GENT "))]
        self.assertEqual([words[0] for words in heads], ["GENT"] * 4 + ["GEN"] * 2)
        self.assertEqual([[w for w in words if w.startswith("lora=")] for words in heads],
                         [[f"lora={a}"]] * 3 + [[], [f"lora={b}"], []])
        self.assertFalse(self.svc.lora.users)

    def test_links_outside_root_are_not_followed(self):
        outside = self.root.parent / "outside"
        outside.write_bytes(b"not an adapter")
        f = self.root / "A" / "adapter_model.safetensors"
        f.unlink()
        try:
            f.symlink_to(outside)
            (self.root / "link").symlink_to(self.root.parent, target_is_directory=True)
        except OSError as e:
            self.skipTest(str(e))
        self.call(LOAD, {"lora_name": "A"}, 400)
        self.call(LOAD, {"lora_name": "link"}, 400)
        self.assertEqual(self.call(LIST)["data"], [])

    def test_control_cannot_mutate_an_active_or_queued_pin(self):
        self.call(LOAD, {"lora_name": "A"})
        self.call(LOAD, {"lora_name": "B"})
        with self.svc.lora.pin(self.engine, "A"):
            self.call(UNLOAD, {"lora_name": "A"}, 409)
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = pool.submit(self.call, RAW, {"prompt": "hold", "stream": True, "max_tokens": 1, "lora": "A"})
            try:
                end = time.monotonic() + 5
                while not (self.root / "held").exists() and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertTrue((self.root / "held").exists())
                waiting = pool.submit(self.call, RAW, {"prompt": "next", "lora": "B", "max_tokens": 1})
                self.call(UNLOAD, {"lora_name": "A"}, 409)
                self.call(UNLOAD, {"lora_name": "B"}, 409)
                self.assertEqual(len(self.call(LIST)["data"]), 2)
            finally:
                (self.root / "release").touch()
            stream = active.result(timeout=5)
            self.assertIn(b'"text": "A"', stream)
            self.assertIn(b"data: [DONE]", stream)
            self.assertEqual(waiting.result(timeout=5)["choices"][0]["text"], "B")
        self.call(UNLOAD, {"lora_name": "A"})

    def test_process_loss_invalidates_all_generations(self):
        self.call(LOAD, {"lora_name": "A"})
        with self.svc.lora.pin(self.engine, "A") as binding:
            self.engine.gen += 1
            with self.assertRaises(EngineDied):
                list(self.engine.generate([1], 1, {REQUEST_KEY: binding}, threading.Event()))
            self.assertEqual(self.call(LIST)["data"], [])
            self.call(RAW, {"prompt": "hi", "lora": "A"}, 400)

    def test_unconfirmed_mutation_retires_engine(self):
        self.call(LOAD, {"lora_name": "wrongack"}, 503)
        self.assertFalse(self.engine.alive())
        self.assertEqual(self.call(LIST)["data"], [])
