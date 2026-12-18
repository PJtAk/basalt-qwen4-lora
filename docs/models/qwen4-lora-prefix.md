# LoRA prefix reuse: two-turn HTTP check

This is a correctness probe, not a launcher or a speed claim. It sends the
[8 GB lab test 15](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/15-basalt-routed-lora-8gb/bench.py)
two-turn workload through Basalt's streaming Chat Completions route. A 300-item prompt is
followed by the actual first answer and a new question. Each answer has a 128-token cap,
greedy sampling, thinking off and three logprob alternatives. The probe never restarts the server.

## Direct control and candidate

Use a fresh dedicated loopback server per run, with no other clients or registered adapters.
From the repository root, activate the [test environment](../building.md#the-servers-python-environment).
Set `PACK` to the absolute path of the NVFP4 pack and `QA` to the absolute adapter root with
the [pinned adapters](qwen4-lora-qa.md#routed-expert-checks). Keep the binary, pack, adapter
files, placement, context, model alias and prompt fixed. The following WSL2 example uses a
diagnostic placement, not a throughput profile.

1. In one terminal, start with the prompt cache **off**:

   ```sh
   bin/basalt serve "$PACK" --host 127.0.0.1 --port 8080 --max-running 1 \
     --max-context 8192 --kv nvfp4 --ple-io direct --spec 0 --reproducible \
     --expert-cache 1700 --kv-pool full --adapt-swaps 0 --lora-root "$QA" --prompt-cache 0
   ```

   In another terminal:

   ```sh
   python tests/models/qwen4exp/check_lora_prefix.py --port 8080 --adapter OpenUncensored --expect cold > cold.json
   ```

2. Stop that test server. Restart with **only** `--prompt-cache 0` changed to `--prompt-cache 6`.
   Confirm the same effective expert placement in both logs. A new session ID or clearing
   parked conversations is not a substitute for restarting: a live prefix may remain.

   ```sh
   python tests/models/qwen4exp/check_lora_prefix.py --port 8080 --adapter OpenUncensored --expect warm --against cold.json > warm.json
   ```

Repeat `--adapter` in the same order on both checks to cover multiple registrations
(e.g. add `--adapter nchapman`). Without `--adapter`, only the base model is tested.
Use `--key-file FILE` for a local API key. Optionally add `--pack "$PACK"` on both
checks to compare SHA-256 values; this reads the file once after each timed run.
Otherwise the probe compares aliases, not pack contents. It does not hash adapter files.

## What to inspect

- Each case has a `first` and `next` row in `cases`. Every first turn must be cold, including
  across adapter switches with identical prompts and session IDs. The probe checks the
  `X-LoRA-Generation` response header against the registration receipt and requires no
  such header on base requests. It unloads its registrations and reruns the last name
  as a new generation (the `@reload` case).
- Check `timings.cache_n` (reused), `timings.prompt_n` (new), `timings.prompt_ms` (prefill),
  `ttft_s` (request to first nonempty SSE text), `wall_s` and `timings.predicted_per_second`.
  Counts are cross-checked against the separate usage event. Cold expects zero reuse.
  Warm requires at least 90% of the first prompt reused and at most 10% of its length
  read as new tokens on the follow-up. This diagnostic threshold allows some replay
  at a checkpoint; inspect the actual tail length, not just the pass/fail.
- `tokens` holds the hex bytes of each visible content token, `logprobs` its chosen logprob.
  First and later fingerprints also include alternatives. Direct parity against a reference
  is strict: changed greedy output, finish or logprob fingerprints return nonzero.
  `comparison` gives the matching prefix length and maximum absolute chosen-logprob
  difference on that prefix. An altered first answer can make the second request different;
  the probe refuses to compare different request hashes. A numeric difference alone
  does not prove a cache leak: resumed and full prompt computation can round differently.
  Inspect `failures`, effective placement and the
  [resume drift check](../../tests/program/prompt_cache_resume_drift_test.py).
- For an experimental draft check, explicitly select `--drafter mtp --spec 4` or
  `--drafter dflash2 --spec 8` on a fresh server with **explicit** `--prompt-cache 6`.
  Unnamed auto-drafting and active DMTP always read cold in LoRA mode.
  Pass `--draft on --expect warm --against warm.json` with the same adapters and save to a
  **new** file. This requires actual proposals on each turn and the same greedy content and
  finish as the direct reference. Logprob comparisons are still reported, not required
  to be bit-identical across draft and direct paths.

For timing work, keep both server logs, revisions, command lines, actual placement,
power limit and JSON reports. Alternate control and candidate in ABBA order. One pair
is not a performance result. For CPU-only probe tests using a simulated engine:
`python -m pytest -q tests/models/qwen4exp/test_lora_prefix.py`.
