# Native Windows: Qwen4 LoRA and expert placement

Run this manually. More available RAM may move experts off disk. `--ple-io ram`
is a separate choice: it **uses** RAM for the n-gram table before expert
placement. Neither Windows nor a successful adapter load proves zero spill.

## Build and smoke test

From a fresh checkout in PowerShell 7.4+, use [Visual Studio 2022
17.14+](../platforms.md#building-on-windows) (MSVC 19.44+, x64), CUDA 13
with VS integration and cuBLAS on PATH, CMake 3.30+ and uv. Do not share
a build tree or Python environment with WSL. Record the exact revision.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
git rev-parse HEAD
& "$env:CUDA_PATH\bin\nvcc.exe" --version
nvidia-smi '--query-gpu=name,driver_version,power.limit,memory.total' --format=csv
uv sync --locked --group test
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset release
.\bin\basalt.exe doctor
ctest --test-dir build -C Release --no-tests=error -V -R 'lora|^(path_utf8_test|platform_memory_test|host_registration_test|core_header_tests|gqa_window_parity)$'
.\.venv\Scripts\python.exe -m pytest -q serve/tests/test_lora.py tests/models/qwen4exp/test_lora_prefix.py
```

Check for skipped tests. The bank test mocks CUDA. Keep the actual portable
pin allowance from `host_registration_test`; this alone cannot guarantee
that a routed adapter will fit after loading a model. Test CLI path decoding
with three [pinned adapters](qwen4-lora-qa.md#routed-expert-checks) in real
directories. Adjust the examples to your pack and trusted absolute root.

```powershell
$Pack = 'D:\Models\Qwen4-35B-A3B-NVFP4.basalt'
$QA = 'D:\Models\Адаптеры LoRA'
$Dirs = "$QA\trial-14", "$QA\OpenUncensored", "$QA\nchapman"
.\build\Release\qwen4exp_lora_peft_test.exe @Dirs
.\build\Release\qwen4exp_lora_bank_test.exe @Dirs
```

## Probe a dedicated server

Start with direct PLE reads and automatic placement. Run only one server at
a time. Save the **engine log** at the path printed by the server per start.

```powershell
$Context = 131072
$IO = 'direct'
.\bin\basalt.exe serve $Pack --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 `
  --max-running 1 --max-context $Context --kv nvfp4 --kv-resident 20480 `
  --ple-io $IO --pool-workers 4 --drafter mtp --spec 4 --prompt-cache 6 --lora-root $QA
```

After load, in a second PowerShell from the checkout:

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$run = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
.\.venv\Scripts\python.exe tests/models/qwen4exp/check_lora_prefix.py --port 8080 `
  --adapter OpenUncensored --adapter nchapman --draft on --expect warm > "probe-$run.json"
$e = (Invoke-RestMethod 'http://127.0.0.1:8080/metrics' -Headers @{Accept='application/json'}).engine
if ($e.spill_total -le 0 -or $null -eq $e.spill_experts -or $null -eq $e.spill_bytes) {
    throw 'Missing expert placement counters'
}
$e | Select-Object max_context,expert_slots,spill_total,spill_experts,spill_bytes |
    Tee-Object -Variable placement
$placement | ConvertTo-Json | Set-Content "placement-$run.json"
```

The [probe](qwen4-lora-prefix.md) checks `X-LoRA-Generation` on both
adapters, base and reload, draft proposals and prefix isolation. It is not
a long-context benchmark. Require both spill counters (experts and bytes)
to be zero for an SSD-free **expert placement** at startup. This does not
mean zero I/O. For RAM mode verify `PLE on` and `n-gram table ... its RAM
taken` in the engine log. If it says `not held`, report pageable memory.
Record pin or commit failures, do not disable the guard.

## Measure one change at a time

- For each cap (`131072`, `262144`) repeat Windows **direct, ram, ram,
  direct** with fresh processes. Change only `$IO`. Keep automatic expert
  placement, adaptive swaps and all memory reserves unchanged. Check actual
  slots and spill: if tiers differ, this is a whole-profile comparison, not
  an isolated PLE gain. Never include a fixed-slot, swaps-off diagnostic
  as the control.
- Separately compare Windows and WSL2 on the same host, same source revision,
  same cap and PLE mode. Use Linux paths for `PACK` and `QA` in the WSL
  counterpart below. Compare measured available RAM,
  commit or swap and VRAM before and during runs. If guest RAM is capped
  lower, label the difference rather than attributing it to the OS. Do not
  change machine settings. Stop on paging or failed admission.
- For timing, restart **without** running the probe first. Replay the same
  real tasks and adapter order as [lab 16](https://github.com/ReGo2552/qwen4-35b-a3b-8gb-lab/blob/main/tests/16-basalt-lora-prefix-cache-8gb/REPORT.md)
  or a fixed Pi trace. Record actual input lengths, new vs reused tokens,
  cold prefill, warm TTFT, output length, decode rate, draft acceptance,
  task success and wall time for all four runs. A 32K input at a 256K cap
  is not a 256K input. Keep the power limit, hashes and logs with each series.

```bash
ctx=131072; io=direct
bin/basalt serve "$PACK" --alias qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8080 \
  --max-running 1 --max-context "$ctx" --kv nvfp4 --kv-resident 20480 \
  --ple-io "$io" --pool-workers 4 --drafter mtp --spec 4 --prompt-cache 6 --lora-root "$QA"
```
