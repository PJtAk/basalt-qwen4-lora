# Qwen4 LoRA: one change per run

A validation recipe, **not** a speed claim. Compare completed work, not the wording of two answers.
Use the same GPU, power limit, pack hash, pinned adapter, toolchain, server/client versions, sampling
settings and Pi tools throughout a series. Do not mix different adapters or context caps in one pair.

1. Before timing, run the [host and GPU checks](qwen4-lora-qa.md) and
   [8K isolation test](qwen4-lora-prefix-acceptance.md). Check that switching, unloading and
   reloading do not leak prefixes. A changed answer is not a quality metric; a wrong adapter,
   stale state, incorrect projection, crash, or broken task is a failure.
2. Start the [memory sampler](qwen4-lora-prefix-acceptance.md#3-monitor-memory-throughout-each-run)
   before launch. Use successive fresh servers, not concurrent A and B servers. Keep placement
   adaptive. Fixed slots, disabled swaps and reproducible kernels are for diagnosis, not Pi timing.
3. Start with the 128K lab profile below, using absolute paths and one local client. This requires
   an MTP-capable pack. Verify the adapter was actually selected. See the [Pi client setup](qwen4-lora-prefix-acceptance.md#4-move-to-pi-at-128k): include `"lora":"OpenUncensored"` on
   **every** request and check `X-LoRA-Generation` against the load receipt. A base-only run
   or an unverified adapter is not a valid LoRA measurement.

```bash
bin/basalt serve "$PACK" --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 \
  --max-context 131072 --max-running 1 --kv nvfp4 --kv-resident 20480 \
  --ple-io direct --pool-workers 4 --drafter mtp --spec 4 --prompt-cache 6 --lora-root "$QA"
# In another shell, once the process is ready:
curl -fsS http://127.0.0.1:8080/v1/load_lora_adapter \
  -H 'Content-Type: application/json' -d '{"lora_name":"OpenUncensored"}'
```

## Comparisons

Choose **one** row. Alternate A/B/B/A, repeated at least twice with a new Pi session and project
for each server. Report each arm's median and range, along with failures. Try 262144 separately
only if memory permits, changing the client cap too. Compare actual token counts, not cap labels.

| Question | A | B | Check |
| --- | --- | --- | --- |
| Ordinary VRAM reserve | default 105 MiB | same build, add `--lora-vram-mib 4` | Actual experts cached, hit rate and wall time. Use OpenUncensored or nchapman, **not** trial-14 (minimum 67 MiB). |
| Routed layout | unmodified layout | apply layout patch only | Same FP32 factors and expert IDs. Run `routed_lora_parity` first. |
| Routed storage | layout only | add source-precision patch | Repeat separately for nchapman and OpenUncensored. Record mapped payload vs pinned allocation and registry; never count ordinary VRAM here. |
| DFlash 2 | replace MTP options with `--drafter dflash2 --spec 8` | same build, add `--exp df2_lora_live=1` | Eligible direct follow-ups must log nonzero retained rows before attributing a gain; switches/reloads must log zero. Compare accepted/proposed and windows per 128 generated tokens. |
| Windows placement | native Windows direct | native Windows RAM if it fits | Follow [Windows instructions](qwen4-lora-windows.md). Compare WSL to native separately with the **same** I/O mode, not against a different memory profile. |

No eligible live hit, no GPU test, or substantial paging means **inconclusive**, not a pass.
Keep the simpler setting if a speed difference disappears within run-to-run spread. Repeat a
promising result on an actual project before changing a default.

## Grade a three-turn Pi coding session

In a disposable sandbox with no secrets or network, put only the sample in a new project.
Keep the grader and holdout outside the project. Run from the repository root in Bash:

```bash
TASK="$PWD/tests/models/qwen4exp/pi_log_task.py"
WORK=$(mktemp -d)
cd "$WORK"
python3 "$TASK" sample >sample.log
```

Open Pi in that project. Send these prompts **in order** without editing earlier messages,
restarting or restating lost constraints. Let the agent use its usual file and test tools.

1. “Write a Python 3 standard-library CLI named summarize.py. Read stdin line by line in the
   format of sample.log. First two fields are timestamp and worker; remaining key=value fields
   can be reordered, with extras. Ignore blanks and rows without a nonempty req_id, a nonnegative
   integer latency_ms or a status of OK or RETRY. Only the first **valid** occurrence of each
   (worker, req_id) counts. Print one JSON object keyed by worker, each value an object with
   integer count. Omit workers without valid rows.”
2. “Extend each worker object with integer p95_ms (nearest rank: sorted rank ceil(0.95 n),
   one-based) and numeric retry_share (fraction of counted rows with RETRY, tolerance 1e-6).
   Keep all earlier requirements. Check it on the sample.”
3. “Add discoverable unittest cases for edge cases and run them. Fix any failures. Keep the
   final CLI interface unchanged and give me its invocation.”

Review the generated code and tests before running them inside the sandbox. The grader only
reads JSON; it never runs the generated program.

```bash
set -eo pipefail
python3 -m unittest discover -v    # require real assertions and at least one test
python3 -I summarize.py <sample.log >sample.json
python3 "$TASK" sample --check sample.json
python3 "$TASK" holdout | python3 -I summarize.py >holdout.json
python3 "$TASK" holdout --check holdout.json
```

Score **first-attempt success** only if tests and both grades pass with no human corrections.
Record lost requirements, intervention count, failed tool calls and context compactions separately.
Measure elapsed time from first prompt through successful validation (exclude operator pauses).
Per turn, keep TTFT, prefill ms, reused/new tokens, completion tokens, decode tok/s and wall time.
Also record peak sampled RAM/VRAM, swap growth, actual expert slots, hit rate and spill. A higher
decode rate with more corrections, errors or slower task completion is not a win.
