"""Run the prefix probe against the real HTTP service and a deterministic engine pipe."""
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from check_lora_prefix import read_stream, validate
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[3]
PROBE = Path(__file__).with_name("check_lora_prefix.py")
CHILD = r"""
import sys

print("INFO context=8192 lora=1 text_prompt=1", flush=True)
print("READY 8192 stop", flush=True)
names, last = {0: "_"}, None
pipe = sys.stdin.buffer
while line := pipe.readline():
    words = line.decode().split()
    if words[0] == "QUIT":
        break
    if words[0] == "LORA":
        gen = int(words[2])
        if words[1] == "LOAD":
            names[gen] = words[3][0]
        else:
            del names[gen]
        print("LORA OK", gen, flush=True)
    if words[0] == "GENT":
        size = int(next(w for w in words[2:] if "=" not in w))
        body = pipe.read(size)
        assert b"Item 0299" in body and "logprobs=3" in words
        identity = next((int(w[5:]) for w in words if w.startswith("lora=")), 0)
        token = ord(names[identity])
        follow = b"Explain the significance" in body
        prompt = 4717 if follow else 4559
        if follow:
            assert bytes([token]) * 8 in body
        hit = 4686 if follow and last == identity and "warm" in sys.argv else 0
        last = identity
        print("PT", prompt, words[1], flush=True)
        for i in range(128):
            print("P", token, -0.5, str(token)+":-0.5", "66:-0.8", "67:-1.6", flush=True)
            print("T", token, flush=True)
        drafts = "1 4" if "draft" in sys.argv else "0 0"
        print("DONE", 128, prompt, 10 if hit else 1000, 100, "length", drafts, hit, flush=True)
"""


class PrefixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("A", "B"):
            d = self.root / name
            d.mkdir()
            (d / "adapter_config.json").write_text("{}")
            (d / "adapter_model.safetensors").write_bytes(b"fixture")
        self.script = self.root / "engine.py"
        self.script.write_text(CHILD)

    @contextmanager
    def server(self, flags):
        popen = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: popen(
                [sys.executable, str(self.script), *flags, *cmd[1:]], **kw)):
            engine = ProcessEngine("fake", ["--lora-root", str(self.root)])
        try:
            service = Service(engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
            httpd = serve(service, port=0)
            try:
                yield str(httpd.server_address[1])
                self.assertEqual(service.lora.rows(engine), [])
            finally:
                httpd.shutdown()
                httpd.server_close()
        finally:
            engine.close()

    def run_probe(self, *flags, ref=None, expected=0):
        with self.server(flags) as port:
            cmd = [sys.executable, str(PROBE), "--port", port, "--adapter", "A", "--adapter", "B",
                   "--expect", "warm" if "warm" in flags else "cold", "--draft", "on" if "draft" in flags else "off"]
            if ref:
                src = self.root / "ref.json"
                src.write_text(json.dumps(ref))
                cmd.extend(["--against", str(src)])
            out = subprocess.run(cmd, capture_output=True, timeout=30)
            self.assertEqual(out.returncode, expected, out.stderr)
        return json.loads(out.stdout)

    def test_control_resume_and_draft(self):
        cold = self.run_probe()
        warm = self.run_probe("warm", ref=cold)
        draft = self.run_probe("warm", "draft", ref=warm)
        for doc in (cold, warm, draft):
            self.assertEqual(doc["failures"], [])
            self.assertEqual(list(doc["cases"]), ["base", "A", "B", "B@reload"])
            for i, rows in enumerate(doc["cases"].values()):
                self.assertEqual(rows["first"]["timings"]["cache_n"], 0)
                row = rows["next"]
                self.assertEqual(row["generation"], str(i) if i else None)
                self.assertEqual(row["timings"]["cache_n"], 0 if doc is cold else 4686)
                self.assertEqual(row["timings"]["prompt_n"], 4717 if doc is cold else 31)
                self.assertLessEqual(row["ttft_s"], row["wall_s"])
                self.assertEqual(len(row["tokens"]), 128)
                if doc is not cold:
                    self.assertEqual(row["comparison"]["matching_prefix_n"], 128)
                    self.assertEqual(row["comparison"]["max_abs_logprob_diff_on_prefix"], 0)

    def test_reject_cross_identity_and_underreuse(self):
        doc = self.run_probe("warm")
        doc["cases"]["A"]["first"]["timings"]["cache_n"] = 4000
        doc["cases"]["B@reload"]["first"]["timings"]["cache_n"] = 10
        doc["cases"]["base"]["next"]["timings"]["cache_n"] = 12
        self.assertEqual(len(validate(doc)), 3)

    def test_report_drift_without_claiming_reuse_failure(self):
        ref = self.run_probe()
        row = ref["cases"]["A"]["next"]
        row["logprobs"][0] = -0.25
        row["first_sha256"] = "different"
        doc = self.run_probe("warm", ref=ref, expected=1)
        self.assertEqual(len(doc["failures"]), 1)
        self.assertIn("logprob fingerprint drift", doc["failures"][0])
        self.assertEqual(doc["cases"]["A"]["next"]["comparison"]["max_abs_logprob_diff_on_prefix"], 0.25)

    def test_refuse_partial_stream(self):
        with self.assertRaisesRegex(AssertionError, "before .*DONE"):
            read_stream([b": keep-alive", b'data: {"choices":[]}'], 0)


if __name__ == "__main__":
    unittest.main()
