# RTX 5060 8 GiB: prefix-cache acceptance on WSL2

[Lab test 15](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/15-basalt-routed-lora-8gb/REPORT.md)
reported a second OpenUncensored turn with 4,717 new tokens, zero reused and
7.28 s to first text. The 0.33 s control had **no** LoRA root. Compare the
same adapter on the **same build** with only prompt caching changed. A hit
saves prefill work; it need not increase output tokens/s.

## 1. Check the build before loading a model

Use the [Release build](../../README.md#build) with Qwen4 enabled and
`-DBUILD_TESTING=ON`. From the checkout root in WSL2:

```bash
uv sync --locked --group test
source .venv/bin/activate
cmake --build build --config Release --target basalt core_header_tests \
  lora_protocol_test lora_session_cache_test qwen4exp_lora_peft_test \
  qwen4exp_lora_bank_test qwen4exp_lora_cpu_test qsa_lora_parity \
  shared_lora_parity gdn_chunk_parity routed_lora_parity \
  lora_draft_state_test lora_draft_window_parity gqa_window_parity flag_dump
ctest --test-dir build -C Release -R 'lora|^core_header_tests$|^gqa_window_parity$' --output-on-failure
python -m pytest -q serve/tests/test_lora.py serve/tests/test_logprobs.py \
  tests/models/qwen4exp/test_lora_reference.py tests/models/qwen4exp/test_lora_prefix.py
```

The CPU session test checks actual prefill offsets and rolling state through
the solo dispatcher with a stand-in model. The HTTP unit tests use a simulated
engine. Neither verifies Qwen4 numerics; a skipped CUDA case is not a pass.
For weight validation use the [pinned adapters and cold checks](qwen4-lora-qa.md).

## 2. Compare two turns at 8K, then test isolation

1. Set `PACK` and `QA` to absolute Linux paths in each shell. Start the
   [two-turn HTTP test](qwen4-lora-prefix.md) with one client, `--spec 0`
   and fixed placement. Keep `--lora-root` on **both** servers. Use fresh
   processes, not simultaneous servers. Save the two logs and JSON files.
2. Require zero reuse on the first turn and on all cold-control turns.
   The warm follow-up must reuse at least 90% of the first prompt and
   read no more than 10% of its length as new input. Inspect the actual
   request hashes, generations, greedy bytes and logprob comparisons.
   A mismatch is a failed check: compare expert slots and placement before
   attributing numeric drift to stale state.
3. Repeat with `--adapter OpenUncensored --adapter nchapman` on both probes.
   The base model, each registration and a reload under the same name must
   not inherit each other's prefixes. Keep registrations alive between turns.
   A different client session ID is not a cache flush.
4. Only after correctness, time repeated cold/warm/warm/cold sets, restarting
   between runs. Keep one series per profile. Report medians and ranges for
   second-turn TTFT, prefill ms, reused and new tokens, completion tokens,
   decode tokens/s and wall time. Compare like-for-like output lengths.

A compact view of the probe output:

```bash
python - cold.json warm.json <<'PY'
import json, sys
for path in sys.argv[1:]:
    with open(path) as f:
        report = json.load(f)
    for name, pair in report["cases"].items():
        row = pair["next"]
        t = row["timings"]
        print(path, name, "TTFT_s", row["ttft_s"], "wall_s", row["wall_s"],
              "prefill_ms", t["prompt_ms"], "reused", t["cache_n"], "new", t["prompt_n"],
              "output", t["predicted_n"], "decode_tok_s", t.get("predicted_per_second"))
    print("failures", report["failures"])
PY
```

### Optional draft check

Direct `--spec 0` or `--spec 1` uses the normal prompt-cache default.
Speculative prefix reuse is experimental. It requires both a named MTP or
DFlash 2 drafter and an **explicit** positive `--prompt-cache` setting.
An auto-picked drafter and active DMTP always take the cold path.

If the pack supports it, restart the 8K server with `--drafter mtp --spec 4`
and then `--drafter dflash2 --spec 8`, replacing `--spec 0` each time. Use
the same adapter list. For each drafter, run the probe first on a
`--prompt-cache 0` server with `--draft on --expect cold --against cold.json`,
then on a `--prompt-cache 6` server with `--draft on --expect warm --against warm.json`.
Save each output under a new name. Require actual proposals, warm hits and the same greedy bytes
as the direct run. The drafter starts a new history at the target's resume
position, so record `draft_n` and `draft_n_accepted` separately.

## 3. Monitor memory throughout each run

Start the sampler **before** the server, in a separate WSL shell on an
otherwise idle machine. Use a new file per run, stop with Ctrl+C after
unload, and keep the startup log (including actual expert slots and any
rebalancing). Example for GPU 0:

```bash
nvidia-smi --id=0 --query-gpu=name,driver_version,power.limit,memory.total --format=csv
while true; do
  vram=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits) || break
  awk -v t="$(date +%s.%N)" -v gpu="$vram" '
    /^MemTotal:/ {total=$2} /^MemAvailable:/ {free=$2}
    /^SwapTotal:/ {swap=$2} /^SwapFree:/ {unused=$2}
    END {print t, gpu, (total-free)/1024, free/1024, (swap-unused)/1024}
  ' /proc/meminfo
  sleep 0.5
done > memory.tsv
```

Columns are time, GPU used MiB, guest RAM in use by availability estimate,
guest available MiB and guest swap used MiB. Record sampled maxima for
columns 2, 3 and 5 and minimum for 4. These are whole-device/guest samples,
not allocations by Basalt. If WSL cannot query GPU usage, sample on Windows.
Do not call a run with paging or sustained RAM pressure a clean speed test.

## 4. Move to Pi at 128K

Stop the test server. Keep one request at a time and leave the disk cache off.
First repeat the direct two-turn control and candidate with the following
server, changing only `--prompt-cache 6` to `--prompt-cache 0` for the
control. Use **new** reference files: this is not the fixed 8K profile.

```bash
bin/basalt serve "$PACK" --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 \
  --max-context 131072 --max-running 1 --kv nvfp4 --kv-resident 20480 \
  --ple-io direct --pool-workers 4 --spec 0 --lora-root "$QA" --prompt-cache 6
```

Restart warm for Pi. Register the adapter once on this fresh, idle server:

```bash
curl -fsS http://127.0.0.1:8080/v1/load_lora_adapter \
  -H 'Content-Type: application/json' -d '{"lora_name":"OpenUncensored"}'
```

Set `contextWindow` to `131072` for the same model alias in
[Pi](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/configs/pi/models.example.json).
The client or extension must include `"lora":"OpenUncensored"` on **every**
chat request. Verify the response's `X-LoRA-Generation` matches the load
receipt, or use the HTTP probe instead. Without that field Pi tests the base
model. Append two or more user turns without editing earlier messages or
changing system/tool definitions. Save the engine's prompt breakdown per
turn and the real input length (`cache_n + prompt_n`), not just the cap.
Separate requests after Pi compaction or tool changes from intact-prefix
turns. Leave room for chat framing and generation, and stop if swap grows.
A short follow-up at 128K is not a full-window test.

For a separate comparison with the lab's MTP profile, repeat the 128K runs
using `--drafter mtp --spec 4` instead of `--spec 0` **only after** the 8K
draft check. Keep `--pool-workers 4`, `--kv-resident 20480` and auto expert
placement. For the probe pass `--draft on` and use the matching 128K direct
reference. Do not compare these numbers to a fixed-placement control as if
the adapter were the only variable.
