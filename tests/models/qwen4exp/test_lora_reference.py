"""Portable LoRA projection checks; no CUDA, model weights, torch or network required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from lora_reference import (ALL_SHAPES, GDN, QSA, ROUTED, SHAPES, SHARED, key, pinned_adapter,
                            project, routed_delta, write_fixture)


class LoraReference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_peft_shapes_and_projection(self):
        folder = self.root / "a"
        write_fixture(folder, 13)
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        weights = load_file(folder / "adapter_model.safetensors")
        self.assertEqual(len(weights), 80)
        for layer in QSA:
            for module, (n_in, n_out) in SHAPES.items():
                self.assertEqual(weights[key(layer, module, "A")].shape, (config["r"], n_in))
                self.assertEqual(weights[key(layer, module, "B")].shape, (n_out, config["r"]))

        rng = np.random.default_rng(42)
        for module, (n_in, n_out) in SHAPES.items():
            with self.subTest(module=module):
                a, b = [weights[key(3, module, side)] for side in "AB"]
                x = rng.normal(size=(17, n_in))
                y = rng.normal(size=(17, n_out))
                # Build a few real-width dense rows only, including both halves of q.
                rows = [0, n_out // 2 - 1, n_out // 2, n_out - 1]
                codes = rng.integers(-127, 128, (len(rows), n_in), dtype=np.int8)
                w = codes * rng.uniform(0.0001, 0.001, size=(len(rows), 1))
                y[:, rows] = x @ w.T
                original = y.copy()
                result = project(x, y, a, b, config["lora_alpha"])
                ref = (w + 2.0 * b[rows].astype(np.float64) @ a.astype(np.float64)) @ x.T
                np.testing.assert_allclose(result[:, rows], ref.T, rtol=1e-11, atol=1e-12)
                for chunk in (slice(7, 8), slice(1, 9), slice(7, 16)):
                    out = project(x[chunk], y[chunk], a, b, config["lora_alpha"])
                    np.testing.assert_allclose(result[chunk], out, rtol=1e-11, atol=1e-12)
                np.testing.assert_array_equal(y, original)

    def test_gdn_and_shared_writers(self):
        rng = np.random.default_rng(42)
        for module, layers in ((GDN, set(range(40)) - set(QSA)), (SHARED, set(range(40)))):
            folder = self.root / module
            write_fixture(folder, 43, target=module)
            weights = load_file(folder / "adapter_model.safetensors")
            self.assertEqual(set(weights), {key(i, module, side) for i in layers for side in "AB"})
            n_in, n_out = ALL_SHAPES[module]
            a, b = [weights[key(0, module, side)].astype(np.float64) for side in "AB"]
            x = rng.normal(size=(17, n_in))
            base = rng.normal(size=(17, n_out))
            residual = rng.normal(size=base.shape)
            # GDN adds before the residual. Shared down adds before the shared gate and routed sum.
            gate = np.ones((17, 1)) if module == GDN else np.linspace(0, 1, 17)[:, None]
            rows = [0, 3, 1024, 2047]
            w = rng.normal(0, 0.02, (len(rows), n_in))
            base[:, rows] = x @ w.T
            ref = residual[:, rows] + gate * (x @ (w + 2.0 * b[rows] @ a).T)
            for batch in (slice(None), slice(8, 9), slice(9, 17)):
                out = residual[batch] + gate[batch] * project(x[batch], base[batch], a, b, 16)
                np.testing.assert_allclose(out[:, rows], ref[batch], rtol=1e-11, atol=1e-12)

    def test_routed_interleaving_and_mix(self):
        folder = self.root / "routed"
        write_fixture(folder, 73, layers=[8], target=ROUTED)
        weights = load_file(folder / "adapter_model.safetensors")
        a, b = [weights[key(8, ROUTED, side)].astype(np.float64) for side in "AB"]
        ids = np.array([255, 7, 0, 3, 10, 81, 23, 9, 7, 1, 200, 8, 255, 0, 25, 16])
        x = np.random.default_rng(16).normal(size=(16, 512))
        mix = np.arange(1, 17).reshape(2, 8)
        mix = mix / mix.sum(axis=1, keepdims=True)
        delta = routed_delta(x, ids, a, b, 4)
        outputs = [0, 701, 2047]
        ref = []
        for e, h in zip(ids, x):
            # Two explicit dense outer products. A is expert-major; B uses every 256th column.
            dense = np.outer(b[outputs, e], a[2 * e]) + np.outer(b[outputs, 256 + e], a[2 * e + 1])
            ref.append(2 * dense @ h)
        np.testing.assert_allclose(delta[:, outputs], ref, atol=1e-12, rtol=1e-11)
        expected = np.einsum("tk,tko->to", mix, np.array(ref).reshape(2, 8, -1))
        got = (mix[:, :, None] * delta.reshape(2, 8, -1)).sum(axis=1)
        np.testing.assert_allclose(got[:, outputs], expected, atol=1e-12, rtol=1e-11)
        for bad in (-1, 256):
            with self.assertRaises(ValueError):
                routed_delta(x[:1], np.array([bad]), a, b, 4)

    def test_pinned_adapter_rejects_replacement(self):
        folder = self.root / "trial-14"
        write_fixture(folder, 17, target=GDN)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pinned_adapter(self.root, folder.name)
        with self.assertRaises(FileExistsError):
            write_fixture(folder, 11, target=SHARED)

    def test_switch_and_disable(self):
        x = np.ones((1, 2048))
        y = np.ones((1, 512))
        outputs = []
        for name, seed in (("a", 13), ("b", 37)):
            folder = self.root / name
            write_fixture(folder, seed, layers=[39])
            weights = load_file(folder / "adapter_model.safetensors")
            a, b = [weights[key(39, "k_proj", side)] for side in "AB"]
            outputs.append(project(x, y, a, b, 16))
            self.assertFalse(np.allclose(outputs[-1], y))
            np.testing.assert_array_equal(project(x, y, a, b, 0), y)
            with self.assertRaises(ValueError):
                project(x, y, a, b[:, :-1], 16)
        self.assertFalse(np.allclose(*outputs))
        np.testing.assert_array_equal(y, np.ones_like(y))


if __name__ == "__main__":
    unittest.main()
