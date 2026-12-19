# Runtime Qwen4 LoRA: verification

These are test instructions, not measured speed or quality results. Run from the repository root.
Use Python 3.12+ from the [test environment](../building.md#the-servers-python-environment)
(`uv sync --group test`, then activate `.venv`). Examples use Linux paths except where marked.

## No model, no GPU

```sh
python tests/models/qwen4exp/test_lora_reference.py -v
c++ -O2 -std=c++20 -Iinclude tests/models/qwen4exp/lora_projection_probe.cpp src/models/qwen4exp/lora/peft.cpp -o /tmp/lora-probe
python tests/models/qwen4exp/lora_reference.py /tmp/lora-probe
```

The first check compares the unmerged projection to selected rows of an explicit double-precision
`W + (alpha/r) B A` using synthetic dequantized int8 rows. It checks row positions and widths,
zero scale and non-mutation. It includes the shared gate and residual add.
The second runs the **actual host loader** on seeded FP16 fixtures: two QSA adapters, isolated
DeltaNet and shared down projections (rank 8, alpha 16), and routed down alone (rank 2, alpha 4).
A scalar probe and NumPy check layer/target/rank and every element of one ordinary output row per
projection. The routed probe uses Basalt's CPU routines for all 256 expert IDs per targeted layer.
The rejection of QSA on layer 0 is expected. Neither check runs a CUDA kernel.

## CUDA, no model

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build build --config Release --target qsa_lora_parity shared_lora_parity gdn_chunk_parity
ctest --test-dir build -C Release -R '^(qsa_lora_parity|shared_lora_parity|gdn_lora_parity)$' --output-on-failure
build/qsa_lora_parity --bench
```

The targeted `gdn_lora_parity` runs `gdn_chunk_parity --lora-only`: the A3B 1- and 17-row cases
without the large 32K stress test. Use a Blackwell GPU. A skipped GPU test is **not** a pass. Keep the error metrics, row and
rank coverage, capture/replay switch checks and microbench output with the GPU power limit.

## Local HTTP check with a real pack

The legacy `check_lora_http.py` is a **cold** adapter check. Keep `--prompt-cache 0` on
the server for every command in this document, including the stock and pinned runs.
Use the separate [two-turn test](qwen4-lora-prefix.md) to verify prefix reuse.

Use a dedicated loopback server and a new, empty, operator-owned adapter directory. The test
writes temporary PEFT files there, loads and unloads only its own names, and never starts or
stops a server. It needs a single model, no other clients, and access to the exact served pack.
Use `--port N` and `--key-file FILE` on the Python command if needed. Set `PACK` to the absolute
path of the NVFP4 pack and `QA` to the absolute test directory. Use the same paths in both terminals.

1. With the unmodified build, then again with the candidate **without** `--lora-root`, start a
   fresh server for each run. These diagnostic flags fix expert execution for parity, not speed.

   ```sh
   bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 --kv nvfp4 --max-context 8192 --max-running 1 --spec 0 --reproducible --diag-fixed-experts --prompt-cache 0
   ```

   From the other terminal, run the first line for the unmodified build, the second for the candidate.

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --stock-only --pack "$PACK" --draft off > /tmp/stock.json
   python tests/models/qwen4exp/check_lora_http.py --stock-only --pack "$PACK" --draft off --against /tmp/stock.json
   ```

2. Restart the candidate with the same arguments plus `--lora-root "$QA"`. In the second terminal:

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --root "$QA" --pack "$PACK" --draft off --against /tmp/stock.json > /tmp/direct.json
   ```

3. Restart twice, replacing `--spec 0` first by `--spec 8 --drafter dflash2`, then by
   `--spec 8 --drafter mtp`. Run this check against each. Require actual draft proposals
   and the same greedy content token bytes as direct decoding on stock, A and B.

   ```sh
   python tests/models/qwen4exp/check_lora_http.py --root "$QA" --pack "$PACK" --draft on --against /tmp/direct.json
   ```

The probe hashes the pack before and after the checks (two full reads). Chat requests use the same
session and prompt. It also checks a raw completion and the generation headers on both routes.
First and subsequent answer-token logprob fingerprints must distinguish
stock, A and B, even when greedy text agrees. These are **end-to-end** observations, not proof
of a particular kernel: compare with the CUDA test and engine traces. Replays in the same run
must match exactly. A first-token stream hook attempts to unload the active adapter (409 expected),
then submits competing stock and B requests. They may queue: this tests isolation, not parallel GPU
inference. It also checks invalid and duplicate loads, unknown IDs, zero cached prompt tokens even on
repeat requests, a fresh generation after replacing A's files with B, and stock after all unloads.
If a stream ends before the busy check, increase `--tokens` or use a longer-answer `--prompt FILE`.

## Trained adapter on RTX 5060 8 GiB

Start with [ARA trial-14](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora/tree/66775e2a78b790da56612f521cb99fef810e4a66/trial-14)
from the first release, not a similarly named directory under `v2/`. Put its unmodified
`adapter_config.json` and `adapter_model.safetensors` in `$QA/trial-14/`, not the GGUF.
The two tests below verify both files by SHA-256. No download is performed by either test.

Without a GPU or a pack, reuse the compiled probe above:

```sh
python tests/models/qwen4exp/lora_reference.py /tmp/lora-probe --root "$QA" --pinned trial-14
```

Expect rank 50, alpha 50 and 80 projections: 30 `linear_attn.out_proj`, 10 `self_attn.o_proj`
and 40 `mlp.shared_expert.down_proj`. A successful import alone does not establish inference.

**Windows PowerShell** after the [build](../../README.md#verify-on-windows--rtx-5060):
first run `uv sync --group test`; in both terminals set `$Pack` and `$QA` to absolute paths. Start this server in one:

```powershell
.\bin\basalt.exe serve $Pack --host 127.0.0.1 --port 8080 --max-running 1 --max-context 8192 --kv nvfp4 --ple-io ram --spec 0 --reproducible --diag-fixed-experts --prompt-cache 0 --lora-root $QA
```

In the second terminal from the same directory:

```powershell
.\.venv\Scripts\python.exe tests/models/qwen4exp/check_lora_http.py --root $QA --pack $Pack --pinned trial-14 --draft off > trial-14-direct.json
```

This checks base → trained adapter → DeltaNet-only → base → shared-only → base → trained
adapter → unload → base, with one greedy prompt. Each isolated adapter is synthetic, so a change
from the already supported QSA path cannot mask an inactive writer. Each case must have distinct
first and later answer-token logprob fingerprints. Keep the report and server log. If differences
are below the logprob resolution, repeat with a different neutral `--prompt FILE` and investigate;
the HTTP probe cannot prove where a delta was applied. Use the parity tests for that.

Only after direct decoding, restart once per supported drafter as in step 3 above and rerun the
same pinned command with `--draft on --against trial-14-direct.json`, redirecting to a **different**
file. Compare greedy token hashes per case, and record `draft_n_accepted / draft_n` separately.
A changed acceptance rate is not a token mismatch.

## Routed expert checks

Put the two files from each pinned revision in its own direct child directory under `$QA`:

| Local name | PEFT revision | Ordinary + routed targets |
| --- | --- | --- |
| `OpenUncensored` | [FP32, 9ee1c4d](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA/tree/9ee1c4d4a1857b24a48693361224671d3b54e30c) | 52 + 26 |
| `nchapman` | [BF16, 42da444](https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA/tree/42da444aaa30ef26484db17e8960667bc9067ecc) | 62 + 31 |

For a smaller ordinary factor arena, test `--lora-vram-mib 4` with these two revisions.
Their non-routed FP32 factors need 1,810,432 and 2,158,592 bytes respectively; only one
generation is bound at a time. Loading `trial-14` (69,632,000 bytes) should now fail and
leave the loaded adapters usable. Restart with at least `--lora-vram-mib 67` for all three,
or omit the option for the 105 MiB default. Routed host factors, descriptors and scratch
are separate. Compare startup cache slots with `--expert-cache auto`; a fixed count stays fixed.

Both have rank 2 per expert and scale 1. The oracle reads the on-disk A as `[expert,rank,in]`
and B as `[out,rank,expert]`, following [PEFT 0.22 ParamWrapper](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L2447-L2481).
It compares all logical IDs in permuted order using FP64 against the imported FP32 factors,
the production host lookup and CPU low-rank operation, before routing weights. The allowed
absolute error is `2e-6 + 1e-5 * abs(reference)`; relative errors can be large near zero.
The Python unit test separately checks a weighted two-token mix with repeated IDs.

```sh
python tests/models/qwen4exp/lora_reference.py /tmp/lora-probe --root "$QA" --pinned OpenUncensored
python tests/models/qwen4exp/lora_reference.py /tmp/lora-probe --root "$QA" --pinned nchapman
cmake --build build --config Release --target qwen4exp_lora_peft_test qwen4exp_lora_bank_test qwen4exp_lora_cpu_test routed_lora_parity
ctest --test-dir build -C Release -R '^(qwen4exp_lora_(peft|bank|cpu)_test|routed_lora_plan_test|routed_lora_parity)$' --output-on-failure
build/qwen4exp_lora_peft_test "$QA/trial-14" "$QA/OpenUncensored" "$QA/nchapman"
build/qwen4exp_lora_bank_test "$QA/trial-14" "$QA/OpenUncensored" "$QA/nchapman"
```

- **Admission and rollback:** the preflight prints the actual rank range, module counts and
  FP32 bytes per adapter. The bank test uses the real loader with simulated CUDA failures.
  It checks the registry limit, rollback after a failed switch and release after the last
  routed adapter is unloaded. This is not a measurement of free RAM or VRAM on your machine.
- **CPU and GPU in isolation:** inspect the CPU pool test and the GPU test separately. The host
  plan test alone does not run CUDA. The GPU test changes expert IDs without changing physical
  slots and checks that CPU-owned rows are not updated on the GPU.
- **Mixed paths:** repeat the Windows pinned check above with each local name in place of
  `trial-14` (including output filenames). It adds a synthetic routed-only case. First use
  `--diag-fixed-experts` for GPU prompt computation and CPU verifier rows. Then replace that
  flag with `--adapt-swaps 0` for a fixed mixed placement, keeping `--reproducible`. Confirm
  both hits **and** misses from the server log. Do not equate greedy differences across
  placements with adapter leaks: the two base kernels round differently.
- **Moving experts:** restore adaptive swaps for a separate stress run. Compare two fresh
  servers with the same ordered requests, rather than expecting repeated distributions at
  different placements to be bit-identical. Record startup cache slots, peak RAM/VRAM during
  loads and switches, and the tier counters. If a load fails, verify the registry and the
  previous adapter's generation before retrying.

## B5-style memory and speed checks

The [8 GB lab launcher](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/configs/launchers/qwen4-basalt.ps1)
is a reference for the RTX 5060 8 GB / 48 GB RAM profile, not LoRA evidence. After the small-context
checks, remove the diagnostic flags. Start with `--max-context 32768`, then 131072, then 262144
only if memory permits. The last configuration is:

```sh
bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 --kv nvfp4 --kv-resident 20480 --max-context 262144 --ple-io ram --ram-reserve-mib 3072 --drafter dflash2 --max-running 1 --prompt-cache 0 --lora-root "$QA"
```

Use a fresh server for **each** sample, with identical UTF-8 prompt files and output cap.
The sample modes omit logprobs and pack reads, and reject a nonzero cache hit.

```sh
python tests/models/qwen4exp/check_lora_http.py --sample base --prompt "$PROMPT" --tokens 256
python tests/models/qwen4exp/check_lora_http.py --sample a --root "$QA" --prompt "$PROMPT" --tokens 256
```

- In one session alternate baseline, candidate, candidate, baseline. First compare stock builds
  without LoRA; then measure enabling the feature with no selection; finally compare stock versus
  selected A on the enabled candidate. Match expert placement in each pair and keep all four raw
  records. Record revisions, pack hash, OS, driver, command, GPU power limit, actual expert slots,
  peak VRAM, host RAM and any paging. Keep cold timings separate from
  the [warm WSL2 runs](qwen4-lora-prefix-acceptance.md).
- Record adapter load time separately. Report actual `prompt_n`, `prompt_ms`, `predicted_n`,
  `predicted_ms`, decode windows and draft counts, not just tokens/s. Verify the input length;
  setting the capacity alone does not test a long context. Leave room for chat framing and outputs.
- Use [basalt-bench](../configuration/diagnostics.md) separately for unadapted engine window
  ms and passes/s. HTTP request times are not kernel timings. Do not treat random fixtures as a
  quality test. For a trained adapter, compare with its own matching BF16 PEFT reference, tokenizer
  and chat template, and run the [paired quality checks](../precision/quality-suite.md) on stock.
