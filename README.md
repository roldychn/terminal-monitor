# Terminal Monitor

Read-only Rich terminal dashboard for local AI infrastructure.

It monitors:

- Remote GPU host over SSH, with optional service checks.
- Local workstation CPU, memory, disk, network, NVIDIA GPU, and AMD iGPU telemetry.
- vLLM health and Prometheus metrics.
- Local Codex/Hermes session counts, Codex rollout token usage, and local Codex rate-limit data from JSONL `token_count` events.

Safety rules:

- No service restarts.
- No model deployments.
- No vLLM prompts or completions for health checks.
- No image generation health checks.
- No paid API calls; cost is shown only when explicit local pricing is configured.

## Install

Linux and Python 3.11+ are supported. Local NVIDIA metrics need `nvidia-smi`;
remote GPU probes use SSH key authentication plus Bash, coreutils and `flock`.
Missing services are reported as unavailable. No GPU is required to run the UI.

```bash
git clone https://github.com/roldychn/terminal-monitor.git
cd terminal-monitor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Release wheels can also be installed directly with `python -m pip install
/path/to/terminal_monitor-0.1.0-py3-none-any.whl`. This project is distributed
through GitHub; the similarly named PyPI namespace is not used by this project.

Textual is optional. The default Rich backend is the maintained path.

## Configure

```bash
cp config.example.yaml config.yaml
$EDITOR config.yaml
```

The config file controls panel labels, SSH targets, service URLs, polling intervals, local disk paths, Codex session paths, pricing, and threshold values. The example file is deliberately generic; keep machine-specific addresses and usernames in your private `config.yaml`.

Set `services.<name>.enabled: false` for a retired or intentionally unused remote service. Disabled services are not probed, displayed, or counted against Spark health.

If `--config` is omitted, the loader checks:

1. `./config.yaml`
2. `~/.config/terminal-monitor/config.yaml`

## Run

```bash
terminal-monitor --backend rich --config config.yaml
```

One-shot smoke check:

```bash
terminal-monitor --once --config config.yaml
terminal-monitor --once --json --config config.yaml
```

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check src tests scripts
python -m build
```

## Privacy Scan

Before publishing a customized fork, run the release scan:

```bash
python3 scripts/privacy_scan.py --root . --config privacy-scan.example.yaml --engine regex --fail-on-findings
```

For a stronger local/on-prem scan, install the optional dependencies and use
`openai/privacy-filter`:

```bash
python3 -m pip install -r requirements-privacy.txt
python3 scripts/privacy_scan.py --root . --engine transformers --fail-on-findings
```

The scanner is configurable through `privacy-scan.example.yaml`. It is a
guardrail, not a guarantee: review findings manually before making a repository
public.

## Data and scope

Codex/Hermes usage comes from local session metadata; token counts and limits
are observed values, not an official billing API. Costs appear only when you
configure prices. Keep your real `config.yaml` and collected JSON private.
Remote probes read system metrics and briefly acquire a per-user probe lock;
they never invoke a model or change a service.

## License

MIT. Developed and reviewed with OpenAI Codex from a working Linux dashboard.
---

## Part of the Blackwell Local Agent Stack

This repository is part of a modular stack exploring how to amplify local and frontier agents on NVIDIA Blackwell ([overview](https://github.com/roldychn)):

- **Memory & Anti-Compaction (CPU / DGX Spark)**: [elephas](https://github.com/roldychn/elephas) — calibrated NVFP4 multimodal RAG, revision chains, `context_pack`, and compaction-drift repair over MCP
- **Local Model Serving & Eval**: [qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — paired capability, long-context, vision & throughput measurements on DGX Spark and RTX PRO 6000
- **Observability**: [terminal-monitor](https://github.com/roldychn/terminal-monitor) — read-only terminal telemetry for local/remote GPUs, vLLM, and agent usage
- **Local Agents in Action**: [nightjar](https://github.com/roldychn/nightjar) (bounded local-model home-network watchman) · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life) (continuous embodied experiment on DGX Spark)
