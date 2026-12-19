# Verification

## Prefix cache on WSL2

Use the [release build](README.md#build), an idle server and a dedicated
adapter root with [the pinned files](README.md#verify-on-windows--rtx-5060).
The two-turn probe manages its own adapter registration. Do not preload
adapters. From the checkout root, edit the two absolute paths below.

**Terminal 1 (Bash):** start the cold control on a free loopback port.

```bash
PACK=/models/Qwen4-35B-A3B-NVFP4.basalt
QA=/models/adapters
uv sync --locked --group test
run_test() {
  ./bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 \
    --max-context 8192 --max-running 1 --spec 0 --reproducible \
    --adapt-swaps 0 --expert-cache 1700 --kv-pool full --kv nvfp4 \
    --ple-io direct --lora-root "$QA" "$@"
}
run_test --prompt-cache 0
```

**Terminal 2 (Bash):** after the server is ready, run:

```bash
probe=tests/models/qwen4exp/check_lora_prefix.py
.venv/bin/python "$probe" --port 8080 --adapter OpenUncensored --expect cold > cold.json
```

Stop the server in terminal 1 with Ctrl+C. Run `run_test --prompt-cache 6` in
the same shell. Confirm the same effective expert placement in both logs.
When ready, return to terminal 2:

```bash
.venv/bin/python "$probe" --port 8080 --adapter OpenUncensored --expect warm --against cold.json > warm.json
```

Check the reused and newly read tokens *and* the correctness comparison. The
first request for a new adapter must not reuse the previous identity's prompt.
A follow-up with the same adapter should reuse the shared prefix. Compare
prefill time and time to first token, not just output tokens per second.
These settings fix expert placement for diagnostics. They are not speed
recommendations.

Read the [probe guide](docs/models/qwen4-lora-prefix.md) for the JSON fields
and failure criteria. Then use the [RTX 5060 acceptance guide](docs/models/qwen4-lora-prefix-acceptance.md)
for a separate Pi session at 128K. Record actual input lengths and peak RAM
and VRAM: setting the context limit is not a full-window test.

## Adapter checks with caching disabled

The [acceptance guide](docs/models/qwen4-lora-prefix-acceptance.md#1-check-the-build-before-loading-a-model)
lists the build targets and CTests for cache keys, the solo dispatcher and
opt-in drafting. The existing adapter probes below still require `--prompt-cache 0`.

Use the [RTX 5060 quick start](README.md#verify-on-windows--rtx-5060) with a fresh
build, a dedicated local adapter directory and no other clients. Keep the two
original files from each pinned revision. This branch does not ship model or
adapter weights.

1. **Verify the ordinary paths first.** Run `trial-14` on a matching Qwen4-35B-A3B
   NVFP4 pack at 8K with `--spec 0`. The expected rank is 50 across 10 QSA, 30
   DeltaNet and 40 shared-expert projections.
2. **Verify the routed inputs.** The [CPU reference and bank tests](docs/models/qwen4-lora-qa.md#routed-expert-checks)
   check both pinned adapters: 52 ordinary plus 26 routed layers for `OpenUncensored`
   and 62 plus 31 for `nchapman`. Each routed layer has rank 2 for each of its 256
   experts and a scale of 1. These are adapter layout checks, not model inference.
3. **Run the native checks.** From the source directory of the build:

   ```sh
   ctest --test-dir build -C Release --output-on-failure -R '^(qwen4exp_lora_(peft|cpu|bank)_test|lora_protocol_test|routed_lora_plan_test|qsa_lora_parity|shared_lora_parity|gdn_lora_parity|routed_lora_parity)$'
   ```

   A skipped CUDA test is **not** a pass. `gdn_lora_parity` avoids the 32K stress
   allocation, and `routed_lora_plan_test` only checks host-side launch planning.
4. **Run the two real routed adapters, one at a time.** Start with
   `--diag-fixed-experts` to route prompt experts to GPU and verifier experts to
   CPU. Restart with `--adapt-swaps 0` instead of `--diag-fixed-experts` for a
   fixed mixed run. Verify hits and misses in the log and save each report under
   a different filename. Compare repeats within the same placement, not outputs
   across different CPU and GPU kernels. Those may round differently.
5. **Leave speculation and long contexts for separate runs.** Compare greedy
   tokens for the same placement and prompt before evaluating drafter acceptance
   or measuring peak RAM/VRAM, throughput and expert-cache size. Full instructions
   for [mixed placement, swaps and longer contexts](docs/models/qwen4-lora-qa.md#routed-expert-checks)
   are in the detailed guide.

If admission fails, keep the exact error and the engine log. Check that the pack
has uniform native NVFP4/MXFP8 experts at the targeted layers, the pool is enabled,
and the driver has enough available pinnable RAM. A failed admission must not
register the new adapter. Verify that the previous generation still works before
retrying.
