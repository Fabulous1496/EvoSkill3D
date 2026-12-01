# EvoSkill3D

Code for evaluating image-conditioned 3D reconstruction, running models through
official coding-agent Harnesses, learning a reusable Skill Library with RSI, and
evaluating the frozen Library on Acquire, Transfer and Composition.

This repository contains source, scripts, example configurations and offline
tests. Dataset assets, encoder weights, learned Libraries, experimental results,
logs and credentials are separate runtime inputs.

## Install

Use Linux, Python 3.11/3.12 and working unprivileged user, mount, PID and network
namespaces. There is no unsandboxed fallback.

```bash
python -m pip install -e '.[api,semantic,test]'
python -m pytest -q
evoskill3d --help
```

Prepare the unpacked EvoSkill3D dataset, a dedicated bpy 5.0.1 runtime, and local
Uni3D/DINOv2 weights. Configure the bpy runtime with
[`examples/runtime.example.json`](examples/runtime.example.json).
`evoskill3d-download-weights --help` describes the encoder downloads.
See [evaluation](docs/evaluation.md) and [metrics](docs/metrics.md).

Dataset: [EvoSkill3D-Bench](https://huggingface.co/datasets/Fabulous1496/EvoSkill3D-Bench).
The default split has 100 training and 900 test tasks, matching RSI. S1–S5
contribute 20 training tasks each; all 132 HardSet tasks are held out. Archive
directory names record storage locations; use the metadata indexes for splits.

Native Harness dependencies are installed separately:

* Codex/Claude Code require their actual native executable, rather than an npm
  shim. Preparation verifies the installed CLI and runtime inputs.
* DeepSeek uses `@deepseek-ai/dsh@0.2.2-rc.1`; Kimi uses
  `@moonshot-ai/kimi-code@2.6.1`, with Node `24.22.2`.
* RSI and dsh/Kimi need a read-only Blender 5.0 Python reference, ripgrep, and a
  separate Python tool directory with the supplied tool guide.

```bash
npm install --prefix /opt/evoskill3d/native-cli \
  node@24.22.2 @deepseek-ai/dsh@0.2.2-rc.1 @moonshot-ai/kimi-code@2.6.1
python -m pip install --target /opt/evoskill3d/agent-tools \
  -r configs/batch-rsi.agent-tools.requirements.txt
```

## Four workflows

Copy a config from [`examples/experiments`](examples/experiments), set paths and
save it as an ignored `*.local.json` file. Use a separate empty `state` directory
for each experiment. Paths resolve relative to the config file. Supply
credentials only through the controller environment:

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=YOUR_KEY
# DeepSeek: DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY
# Kimi: KIMI_BASE_URL / KIMI_API_KEY
# Claude: ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY
```

| Workflow | Prepare without paid inference | Run or resume |
|---|---|---|
| Direct model | `evoskill3d direct prepare --config direct.local.json` | `evoskill3d direct run --config direct.local.json` |
| Model + Harness | `evoskill3d harness prepare --config harness.local.json` | `evoskill3d harness run --config harness.local.json` |
| RSI training | `evoskill3d train prepare --config train.local.json` | `evoskill3d train run --config train.local.json` |
| Frozen RSI test | `evoskill3d test prepare --config test.local.json` | `evoskill3d test run --config test.local.json` |

Equivalent Python launchers are in [`scripts`](scripts). Preparation freezes
input/source identities. Codex RSI and dsh/Kimi preparation also exercises the
installed CLI against a local fixture provider, without a paid API call. `run`
performs paid inference. These workflows connect directly without proxy discovery.

Direct models support `api_format` values `responses`, `chat-completions`,
`anthropic` and `gemini`. Freeze the exact model ID, effort and any vendor-specific
`request_options`. Gemini's base URL ends in `/v1beta`; other bases include `/v1`
where required. A task has one response, no tools, feedback or memory. Unresolved
paid requests are retained and never automatically regenerated.

Harness baselines support engines `codex`, `claude`, `deepseek` and `kimi`. Only the
Actor runs. DeepSeek/Kimi share five normal requests plus three error retries,
with tools disabled on the fifth normal reply. Codex/Claude use their native tool
loop and a configurable request ceiling. No baseline learns or reads a Skill
Library. `--limit N` creates a distinct pilot; use a new state for the full run.

RSI supports Codex and DeepSeek. Training and testing are separate: finishing
training does not launch tests. For a frozen Test configuration, use a new state
and add `"library_bundle": "/path/to/train-state/exports/B_post.json"`.
Imports are recorded as external memory without synthesizing training results.
See [RSI protocol](docs/rsi.md) for budgets, Tree/Graph updates and access masks.

Set `task_workers`, `test_task_workers`, `scoring_workers` and `scoring_devices`
to match allocated resources. Provide one device entry per scoring worker; repeat
a device explicitly to share a GPU. Full semantic evaluation needs GPU encoders;
the offline test suite needs no GPU or paid API.

## Results and resumption

```bash
evoskill3d summarize --state /path/to/experiment-state
```

Reports include failure status and finite per-metric means/counts in order F1,
Local-F1, Detail, Local-Detail, nCD, Scale, Uni3D, DINOv2. Local metrics use GT-area
weights. Valid zero Detail is retained; unavailable regional Detail is excluded
with renormalization. Raw reports and all request receipts remain in the state.
Scores use native units; multiply by 100 for paper display. Failed tasks remain
in execution denominators and are not zero-valued quality observations.

Repeat the same command/config to resume. Source, model, inputs, runtime and
installed tools are frozen; changes require a new state. Scoring recovery reuses
saved code. `SIGTERM`, `SIGINT` and `SIGUSR1` request a checkpoint. No automatic
Blender-cache deletion is performed.

The Python package is `evoskill3d`. Use the four workflows above to run experiments.

## License

Framework: [MIT](LICENSE). Vendored Uni3D code retains its
[upstream license and provenance](src/evoskill3d/vendor/uni3d/PROVENANCE.md).
