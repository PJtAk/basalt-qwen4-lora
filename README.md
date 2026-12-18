# Basalt: runtime LoRA and prefix caching for Qwen4-35B-A3B

Fork of [Basalt 0.8.0](https://github.com/jesdga95/basalt/tree/v0.8.0) (`bb70ebe`) that adds hot-swappable runtime PEFT LoRA adapters (including routed MoE experts) and generation-isolated in-memory prefix caching for `Qwen4-35B-A3B` NVFP4/MXFP8 packs.

Load and unload adapters over HTTP while the server is running, select an adapter per request with `"lora"`, and reuse warm conversation prefixes in memory without leaking KV state across the base model or different adapter loads.

## What this fork supports

### Adapter modules

Basalt applies low-rank deltas in memory across all four module families of `Qwen4-35B-A3B` (including routed expert down projections before CPU/GPU result reduction, with coalesced FP32 `[expert, rank, embd]` layout for GPU PCIe reads and CPU SIMD):

| Module | Supported PEFT targets |
| --- | --- |
| Full attention (QSA) | `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj` |
| DeltaNet (GDN) | `linear_attn.out_proj` |
| Shared expert | `mlp.shared_expert.down_proj` |
| Routed experts | `mlp.experts.down_proj` via `target_parameters` |

**Requirements and limits:**
- Target model: `Qwen4-35B-A3B`, single GPU, expert pool enabled (do not pass `--no-pool`), uniform native `NVFP4` or `MXFP8` experts on every routed target layer.
- Standard PEFT LoRA only (no DoRA, rsLoRA, adapter bias, vision targets, or `lm_head`).
- One active text request at a time (`--max-running 1`); additional requests queue.
- Memory bounds: configurable `1-105 MiB` VRAM for ordinary factors (`--lora-vram-mib`, default `105`; use `--lora-vram-mib 4` for `OpenUncensored`/`nchapman` to free ~100 MiB VRAM / ~197 expert slots on 8 GB GPUs), up to `8` loaded generations and `512 MiB` combined host FP32 factors, and one shared `160 MiB` mapped host window (`cudaHostAllocMapped`) for the active routed adapter.

### Prefix caching with runtime LoRA

- Every adapter load receives a monotonic process-local `generation` ID (returned in the load response and in the `X-LoRA-Generation` header). Generation `0` is the base model.
- Live KV state and parked RAM checkpoints are strictly keyed by `generation`. Switching between `base` and an adapter, or unloading and reloading the same adapter name, never reuses another generation's prefix.
- Disk conversation cache stays disabled in LoRA mode.
- Direct decoding (`--spec 0` or `--spec 1`) enables in-memory prefix reuse by default.
- Speculative decoding with prefix reuse requires naming a supported drafter (`--drafter mtp` or `--drafter dflash2`) and explicitly passing a positive `--prompt-cache N`. Uninterrupted same-generation live continuations preserve `DFlash 2` context state automatically; any adapter switch, reload, checkpoint rewind, or parked restore resets speculative state cleanly.

## Build

Requires an NVIDIA Blackwell GPU (`sm_120`) with CUDA 13.0+, CMake 3.30+, and Python 3.12+. Use Ninja + GCC 13+ on Linux/WSL2, or Visual Studio 2022 (MSVC 19.44+) with CUDA integration on Windows (or trigger the included `.github/workflows/build-windows-qwen4.yml` GitHub Actions workflow to build a standalone `windows-x64` release ZIP). See [docs/building.md](docs/building.md) and [docs/models/qwen4-lora-windows.md](docs/models/qwen4-lora-windows.md).

```sh
git clone https://github.com/PJtAk/basalt-qwen4-lora.git
cd basalt-qwen4-lora
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

The build outputs `bin/basalt` on Linux/WSL2 and `bin\basalt.exe` on Windows.

Then check the machine with `bin/basalt doctor` (on Windows, `.\bin\basalt.exe doctor` from PowerShell). It names each missing piece (driver, GPU, cuBLAS, Python packages) with its fix, and `basalt serve` runs the same checks before it starts. The Windows build needs the CUDA 13 cuBLAS DLLs at run time (`cublas64_13.dll` and `cublasLt64_13.dll`) beside `basalt.exe` or on `PATH`; `doctor` names the DLL it could not load.

## Quickstart: serving an adapter on RTX 5060 8 GB

Place each adapter in its own subfolder inside a trusted `--lora-root` directory (regular `adapter_config.json` and `adapter_model.safetensors` files, not symlinks).

### Native Windows (48 GB RAM, recommended: 256K + PLE in RAM + 0 SSD spill)

```powershell
$Pack = "G:\models\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt"
$LoraRoot = "G:\models\Qwen4-35B-A3B-Basalt\adapters"

.\bin\basalt.exe serve $Pack `
  --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 `
  --max-running 1 --max-context 262144 `
  --kv nvfp4 --kv-resident 20480 --ple-io ram --ram-reserve-mib 3072 --pool-workers 4 `
  --drafter dflash2 --spec 8 --prompt-cache 6 `
  --lora-root $LoraRoot --lora-vram-mib 4
```

Use `--drafter dflash2 --spec 8` for peak long-context throughput (`92-113 tok/s` at 32.5K, `TTFT 0.35-0.36 s`) or `--drafter mtp --spec 4` for faster short single-turn responses (`78-86 tok/s`). For `trial-14` (`66.4 MiB` ordinary), pass `--lora-vram-mib 68` or omit the flag (default `105`).

### WSL2 (~23 GiB guest RAM: 128K + MTP keeps 0 experts on SSD)

```sh
./bin/basalt serve "$PACK" \
  --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 \
  --max-running 1 --max-context 131072 \
  --kv nvfp4 --kv-resident 20480 --ple-io direct --pool-workers 4 \
  --drafter mtp --spec 4 --prompt-cache 6 \
  --lora-root "$LORA_ROOT" --lora-vram-mib 4
```

### Register and select an adapter

Once `[server] weights  loaded` appears, register an adapter while the server is idle:

```sh
curl -fsS http://127.0.0.1:8080/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name":"OpenUncensored"}'
```

Select it per request by adding `"lora": "OpenUncensored"` to `POST /v1/chat/completions` (requests without `"lora"` run the base model; verify `X-LoRA-Generation` in the response headers). Unload via `POST /v1/unload_lora_adapter` with the same JSON body.

## Tested adapters

| Local folder | Adapter | Rank | Routed layers | Footprint (FP32) | Minimum `--lora-vram-mib` |
| --- | --- | ---: | ---: | --- | ---: |
| `trial-14` | [ARA, first release](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora/tree/66775e2a78b790da56612f521cb99fef810e4a66/trial-14) | 50 | 0 | 66.4 MiB ordinary, 0 routed | 67 |
| `OpenUncensored` | [FP32, `9ee1c4d`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA/tree/9ee1c4d4a1857b24a48693361224671d3b54e30c) | 2 | 26 | 1.7 MiB ordinary, 130.0 MiB routed | 2 (use 4) |
| `nchapman` | [Heretic, BF16, `42da444`](https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA/tree/42da444aaa30ef26484db17e8960667bc9067ecc) | 2 | 31 | 2.1 MiB ordinary, 155.0 MiB routed | 3 (use 4) |

## Measured performance (RTX 5060 8 GB, Ryzen 5 5600, 48 GB DDR4)

Single-slot auto placement (`--kv nvfp4 --kv-resident 20480 --pool-workers 4 --prompt-cache 6`), `temperature=0`, `enable_thinking=False`, 256 generated tokens, 3-turn 32.5K conversation (`T1` cold, `T2`/`T3` warm with ~33K cached tokens):

### Native Windows (`--ple-io ram --ram-reserve-mib 3072`, 48 GB RAM, 0 experts on SSD)

| Profile | Adapter | VRAM expert slots | Short Go / RU decode | 32.5K cold prefill / decode | 32.5K warm T2 / T3 decode (TTFT) |
| --- | --- | ---: | ---: | ---: | ---: |
| 256K DFlash 2 (no `--lora-root`) | `base` | 1,317 | 73.0 / 70.3 tok/s | 3,460 / 85.4 tok/s | 96.4 / 125.0 tok/s (0.38-0.41 s) |
| **256K DFlash 2 (`--lora-vram-mib 4`)** | `OpenUncensored` | **1,338** | **72.8 / 69.4 tok/s** | **2,070 / 92.5 tok/s** | **104.6 / 112.6 tok/s (0.35-0.36 s)** |
| 256K DFlash 2 (`--lora-vram-mib 105`) | `OpenUncensored` | 1,141 | 67.6 / 66.9 tok/s | 2,210 / 82.2 tok/s | 96.1 / 106.3 tok/s (0.38-0.41 s) |
| **256K MTP (`--lora-vram-mib 4`)** | `OpenUncensored` | **1,307** | **81.2 / 78.4 tok/s** | **2,149 / 77.5 tok/s** | **76.8 / 105.7 tok/s (0.44-0.46 s)** |
| **256K MTP (`--lora-vram-mib 4`)** | `nchapman` | 1,307 | **86.0 / 70.9 tok/s** | 2,157 / 80.5 tok/s | 86.7 / 101.3 tok/s (0.42 s) |
| 128K MTP (`--lora-vram-mib 4`) | `OpenUncensored` | 1,385 | 81.7 / 74.7 tok/s | 2,854 / 81.6 tok/s | 89.4 / 109.4 tok/s (0.41-0.47 s) |

### WSL2 (`--ple-io direct`, ~23 GiB guest RAM)

| Profile | Adapter | Experts on SSD | Short Go / RU decode | 32.5K cold prefill / decode | 32.5K warm T2 / T3 decode (TTFT) |
| --- | --- | ---: | ---: | ---: | ---: |
| 128K MTP (`--lora-root`) | `OpenUncensored` | **0** | 86.6 / 73.8 tok/s | 1,082 / 82.4 tok/s | 91.5 / 113.5 tok/s (0.36-0.40 s) |
| 256K MTP (`--lora-root`) | `OpenUncensored` | 905 (1.5 GiB) | 38.5 / 49.7 tok/s | 782 / 57.7 tok/s | 69.5 / 83.0 tok/s (0.51-0.53 s) |
| 256K DFlash 2 (`--lora-root`) | `OpenUncensored` | 1,296 (2.1 GiB) | 30.9 / 39.5 tok/s | 687 / 61.2 tok/s | 65.9 / 81.1 tok/s (0.50-0.53 s) |

Full methodology, Windows vs WSL2 analysis, and raw JSON results live in [Test 16 of `qwen4-35b-a3b-8gb-lab`](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/16-basalt-lora-prefix-cache-8gb/REPORT.md).

## Documentation

The rest of Basalt's documentation applies unchanged to this fork.

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen4 runtime LoRA on Windows](docs/models/qwen4-lora-windows.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [verification of the LoRA features](TESTING.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Origin

This repository merges two projects: [Basalt](https://github.com/jesdga95/basalt) by jesdga95 (base: release 0.8.0) and the runtime LoRA and prefix-cache work from [ReGo2552/basalt-qwen4-lora](https://github.com/ReGo2552/basalt-qwen4-lora), which was written against Basalt at `7e8de8d` (0.7.3) and is carried here onto 0.8.0.

## License

[MIT](LICENSE) (Copyright (c) 2026 Jesús Gulfo, the Basalt author). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model and adapter weights are obtained separately under their own licenses.
