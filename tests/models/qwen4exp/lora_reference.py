"""Small PEFT fixtures and an independent projection oracle, not a model runner."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors import deserialize
from safetensors.numpy import save_file


QSA = range(3, 40, 4)
# (input, output). q includes the gate rows.
SHAPES = {"q_proj": (2048, 8192), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (4096, 2048)}

GDN, SHARED = "linear_attn.out_proj", "mlp.shared_expert.down_proj"
ROUTED = "mlp.experts.down_proj"
ALL_SHAPES = {**SHAPES, GDN: (4096, 2048), SHARED: (512, 2048), ROUTED: (512, 2048)}
# Config, weights. Revisions and source links are in docs/models/qwen4-lora-qa.md.
PINNED = {
    "trial-14": ("6825c1961f24723d351b6efa6e962527dde498707aa5da613bc7ade565aa3d3c",
                 "639272967b5fc9363dd345968a571e2c4ed38211c7c8c672f8e58d0b44cfbd66"),
    "OpenUncensored": ("033f49d945456075c94afe5ab5b9464d36ce2af1bc5779304cd8869434bf27ea",
                       "06d3def6a8db4cb0024aa90af66f18c88dd719d203d9471ec7ea7a27cf035156"),
    "nchapman": ("0d356654d6878e5f4fb22d4213626f48d310f93141f5d8a88fca56a732b0bc2f",
                 "748e1554550149646b06f77caa98cbe7aa4a444456be8188485562ab9f54b62d"),
}


def pinned_adapter(root, name):
    """Read only the two expected local files, never a link or remote adapter code."""
    folder = root.resolve(strict=True) / name
    for filename, sha in zip(("adapter_config.json", "adapter_model.safetensors"), PINNED[name]):
        path = folder / filename
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError(f"expected regular file {path} (no links)")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"wrong SHA-256 for {path}")
    return folder


def key(layer, module, side):
    path = f"self_attn.{module}" if module in SHAPES else module
    if module == ROUTED:
        path = "mlp.experts"  # the PEFT ParamWrapper occupies the parent module
    return f"base_model.model.model.language_model.layers.{layer}.{path}.lora_{side}.weight"


def write_fixture(directory: Path, seed: int, layers=None, *, target=None):
    """Write all QSA targets or an isolated residual writer; never overwrite existing files."""
    directory.mkdir(exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(directory)
    shapes = SHAPES if target is None else {target: ALL_SHAPES[target]}
    if layers is None:
        layers = {None: QSA, SHARED: range(40), GDN: [i for i in range(40) if i not in QSA],
                  ROUTED: (8, 15, 33)}[target]
    r = 2 if target == ROUTED else 8
    config = {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "peft_type": "LORA",
              "r": r, "lora_alpha": 2 * r, "bias": "none",
              "target_modules": [name.split(".")[-1] for name in shapes]}
    if target == ROUTED:
        config.update(target_modules=[], target_parameters=[f"model.language_model.layers.{i}.{ROUTED}" for i in layers])
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    rng = np.random.default_rng(seed)
    tensors = {}
    for layer in layers:
        for module, (n_in, n_out) in shapes.items():
            width = r * 256 if target == ROUTED else r
            a = rng.normal(0, 1 / np.sqrt(n_in), (width, n_in))
            b = rng.normal(0, 0.02 / np.sqrt(r), (n_out, width))
            tensors[key(layer, module, "A")] = a.astype(np.float16)
            tensors[key(layer, module, "B")] = b.astype(np.float16)
    save_file(tensors, directory / "adapter_model.safetensors", metadata={"format": "pt"})


def project(x, base_output, a, b, alpha):
    """Double-precision PEFT reference for row batches; base_output is the existing projection."""
    x, y, a, b = [np.asarray(t, dtype=np.float64) for t in (x, base_output, a, b)]
    if not (x.ndim == y.ndim == a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1] > 0
            and x.shape == (len(y), a.shape[1]) and y.shape[1] == len(b)):
        raise ValueError("incompatible LoRA projection")
    return y + ((x @ a.T) @ b.T) * (alpha / a.shape[0])


def read_tensors(path):
    # The locked NumPy test environment has no native bfloat16 dtype.
    out = {}
    for key_name, tensor in deserialize(path.read_bytes()):
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[tensor["dtype"]]
        values = np.frombuffer(tensor["data"], dtype=dtype).reshape(tensor["shape"])
        if tensor["dtype"] == "BF16":
            values = (values.astype("<u4") << 16).view("<f4")
        out[key_name] = values
    return out


def routed_delta(x, ids, a, b, alpha):
    """PEFT 0.22 ParamWrapper: expert-major A but *interleaved* B, unweighted rows."""
    if a.shape[0] % 256 or b.shape[1] != a.shape[0] or np.any((ids < 0) | (ids >= 256)):
        raise ValueError("invalid routed factor or logical ID")
    rank = a.shape[0] // 256
    shrink = a.reshape(256, rank, a.shape[1])[ids]
    expand = b.reshape(b.shape[0], rank, 256)[:, :, ids]
    z = np.einsum("tri,ti->tr", shrink, x, dtype=np.float64)
    return np.einsum("ort,tr->to", expand, z, dtype=np.float64) * (alpha / rank)


def check_adapter(probe, folder, dst):
    run = subprocess.run([probe, folder, dst], stdout=subprocess.PIPE, text=True)
    if run.returncode:
        raise AssertionError(f"{folder.name}: probe exited {run.returncode}: {run.stdout}")
    config = json.loads((folder / "adapter_config.json").read_bytes())
    weights = read_tensors(folder / "adapter_model.safetensors")
    manifest = []
    stats = {}
    with dst.open("rb") as f:
        for layer in range(40):
            for module, (n_in, n_out) in ALL_SHAPES.items():
                if key(layer, module, "A") not in weights:
                    continue
                a, b = [weights.pop(key(layer, module, side)) for side in "AB"]
                manifest.append(f"{layer} {module} {config['r']}")
                if module == ROUTED:
                    row = np.arange(256)
                    x = (((np.arange(n_in) + 3 * row[:, None]) % 13) - 6).astype(np.float32) / 7
                    ref = 0.125 + routed_delta(x, (73 * row + 255) % 256, a, b, config["lora_alpha"])
                    dtype, atol, rtol = "<f4", 2e-6, 1e-5
                else:
                    x = ((np.arange(n_in) % 13) - 6)[None, :] / 7.0
                    ref = project(x, np.full((1, n_out), 0.125), a, b, config["lora_alpha"])
                    dtype, atol, rtol = "<f8", 1e-12, 1e-10
                out = np.fromfile(f, dtype=dtype, count=ref.size).reshape(ref.shape)
                np.testing.assert_allclose(out, ref, rtol=rtol, atol=atol, equal_nan=False, err_msg=manifest[-1])
                diff = abs(out - ref)
                count, ma, mr = stats.get(dtype, (0, 0, 0))
                stats[dtype] = count + ref.size, max(ma, diff.max()), max(mr, (diff / np.maximum(abs(ref), 1e-12)).max())
        if f.read(1) or weights or manifest != run.stdout.splitlines():
            raise AssertionError(f"{folder.name}: loader and safetensors disagree on layers, targets or rank")
    for dtype, (count, ma, mr) in stats.items():
        kind = "CPU routed" if dtype == "<f4" else "ordinary"
        print(f"{folder.name}: {len(manifest)} projections total, {count} {kind} outputs, "
              f"max_abs={ma:.4g}, max_rel={mr:.4g}", flush=True)


def check_loader(probe, root=None, pinned=None):
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "rows.bin"
        for name, seed, target in (("a", 13, None), ("b", 37, None),
                                   ("gdn", 43, GDN), ("shared", 53, SHARED), ("routed", 73, ROUTED)):
            folder = Path(tmp) / name
            write_fixture(folder, seed, target=target)
            check_adapter(probe, folder, dst)
        bad = Path(tmp) / "invalid"
        write_fixture(bad, 13, layers=[0])
        if subprocess.run([probe, bad, dst]).returncode != 1:
            raise AssertionError("expected loader rejection on a non-QSA layer")
        if pinned:
            check_adapter(probe, pinned_adapter(root, pinned), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="path to the compiled lora_projection_probe")
    parser.add_argument("--root", type=Path, help="same trusted directory as --lora-root")
    parser.add_argument("--pinned", choices=PINNED, help="also check a SHA-pinned local PEFT adapter")
    args = parser.parse_args()
    if args.pinned and not args.root:
        parser.error("--pinned needs --root")
    check_loader(args.probe.resolve(), args.root, args.pinned)
