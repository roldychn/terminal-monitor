from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "scan": {
        "max_file_bytes": 524288,
        "include_extensions": [".md", ".py", ".txt", ".yaml", ".yml", ".json"],
        "exclude_dirs": [".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__"],
        "exclude_files": ["config.yaml"],
    },
    "regex": {
        "enabled": True,
        "allowlist_regex": [],
    },
    "transformers": {
        "model": "openai/privacy-filter",
        "device": "auto",
        "aggregation_strategy": "simple",
        "min_score": 0.60,
        "labels": [
            "account_number",
            "private_address",
            "private_email",
            "private_person",
            "private_phone",
            "private_url",
            "private_date",
            "secret",
        ],
    },
}


REGEX_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("private_network", re.compile(r"\b(?:10|127)\.(?:\d{1,3}\.){2}\d{1,3}\b|\b192\.168\.\d{1,3}\.\d{1,3}\b|\b172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}\b")),
    ("local_home_path", re.compile(r"/home/[A-Za-z0-9_.-]+(?:/[^\s\"'`)>,\]]*)?")),
    ("secret", re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|github[_-]?pat|secret|password|passwd|client[_-]?secret)\b\s*[:=]\s*['\"]?[^'\"\s]{8,}")),
    ("secret", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
]


@dataclass
class Finding:
    path: str
    line: int
    label: str
    source: str
    score: float | None
    preview: str


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path | None) -> dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if path is None:
        return config
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return deep_update(config, data)


def candidate_files(root: Path, config: dict[str, Any]) -> list[Path]:
    scan_cfg = config["scan"]
    include_ext = set(scan_cfg.get("include_extensions") or [])
    exclude_dirs = set(scan_cfg.get("exclude_dirs") or [])
    exclude_files = set(scan_cfg.get("exclude_files") or [])
    files = git_candidate_files(root)
    if files is None:
        files = walk_candidate_files(root, exclude_dirs)

    selected: list[Path] = []
    max_bytes = int(scan_cfg.get("max_file_bytes") or 0)
    for fp in files:
        rel = fp.relative_to(root)
        if any(part in exclude_dirs for part in rel.parts):
            continue
        if rel.name in exclude_files or str(rel) in exclude_files:
            continue
        if include_ext and fp.suffix not in include_ext:
            continue
        try:
            if max_bytes > 0 and fp.stat().st_size > max_bytes:
                continue
        except OSError:
            continue
        selected.append(fp)
    return sorted(selected)


def git_candidate_files(root: Path) -> list[Path] | None:
    if not (root / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    return [root / line for line in result.stdout.splitlines() if line]


def walk_candidate_files(root: Path, exclude_dirs: set[str]) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in exclude_dirs]
        base = Path(dirpath)
        files.extend(base / name for name in filenames)
    return files


def read_text(fp: Path) -> str | None:
    try:
        raw = fp.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def line_for_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def masked_preview(text: str, start: int, end: int, *, show_values: bool) -> str:
    value = text[start:end].strip()
    if show_values:
        return value[:160]
    return f"<redacted {len(value)} chars>"


def allowed(value: str, allowlist: list[re.Pattern[str]]) -> bool:
    return any(pattern.search(value) for pattern in allowlist)


def regex_findings(root: Path, fp: Path, text: str, config: dict[str, Any], *, show_values: bool) -> list[Finding]:
    if not config["regex"].get("enabled", True):
        return []
    allowlist = [re.compile(pattern) for pattern in config["regex"].get("allowlist_regex") or []]
    findings: list[Finding] = []
    for label, pattern in REGEX_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(0)
            if allowed(value, allowlist):
                continue
            findings.append(
                Finding(
                    path=str(fp.relative_to(root)),
                    line=line_for_offset(text, match.start()),
                    label=label,
                    source="regex",
                    score=None,
                    preview=masked_preview(text, match.start(), match.end(), show_values=show_values),
                )
            )
    return findings


def transformers_findings(root: Path, files: list[Path], config: dict[str, Any], *, show_values: bool) -> list[Finding]:
    import torch
    from transformers import pipeline

    tf_cfg = config["transformers"]
    device = _transformers_device(str(tf_cfg.get("device", "auto")), torch)
    classifier = pipeline("token-classification", model=tf_cfg["model"], device=device)
    labels = {str(label).lower() for label in tf_cfg.get("labels") or []}
    min_score = float(tf_cfg.get("min_score", 0.0))
    aggregation = tf_cfg.get("aggregation_strategy", "simple")
    findings: list[Finding] = []
    for fp in files:
        text = read_text(fp)
        if text is None or not text.strip():
            continue
        for item in classifier(text, aggregation_strategy=aggregation):
            raw_label = str(item.get("entity_group") or item.get("entity") or "").lower()
            label = raw_label.removeprefix("b-").removeprefix("i-").removeprefix("e-").removeprefix("s-")
            score = float(item.get("score") or 0.0)
            if labels and label not in labels:
                continue
            if score < min_score:
                continue
            start = int(item.get("start") or 0)
            end = int(item.get("end") or start)
            findings.append(
                Finding(
                    path=str(fp.relative_to(root)),
                    line=line_for_offset(text, start),
                    label=label,
                    source="transformers",
                    score=score,
                    preview=masked_preview(text, start, end, show_values=show_values),
                )
            )
    return findings


def _transformers_device(value: str, torch_module: Any) -> int | str:
    if value == "auto":
        return 0 if torch_module.cuda.is_available() else "cpu"
    if value == "cuda":
        return 0
    if value.startswith("cuda:"):
        return int(value.split(":", 1)[1])
    if value == "cpu":
        return "cpu"
    try:
        return int(value)
    except ValueError:
        return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan publish candidates for private data before release.")
    parser.add_argument("--root", default=".", help="Repository root to scan.")
    parser.add_argument("--config", default="privacy-scan.example.yaml", help="Privacy scan YAML config.")
    parser.add_argument("--engine", choices=["regex", "transformers", "both"], default="regex")
    parser.add_argument("--json", action="store_true", help="Emit JSON findings.")
    parser.add_argument("--show-values", action="store_true", help="Show raw matched values. Default masks values.")
    parser.add_argument("--fail-on-findings", action="store_true", help="Exit 2 when findings are present.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config_path = Path(args.config).resolve() if args.config else None
    config = load_config(config_path if config_path and config_path.exists() else None)
    files = candidate_files(root, config)

    findings: list[Finding] = []
    if args.engine in {"regex", "both"}:
        for fp in files:
            text = read_text(fp)
            if text is not None:
                findings.extend(regex_findings(root, fp, text, config, show_values=args.show_values))
    if args.engine in {"transformers", "both"}:
        findings.extend(transformers_findings(root, files, config, show_values=args.show_values))

    payload = {
        "root": str(root),
        "engine": args.engine,
        "files_scanned": len(files),
        "findings_count": len(findings),
        "findings": [asdict(item) for item in findings],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"files scanned: {payload['files_scanned']}")
        print(f"findings: {payload['findings_count']}")
        for item in findings:
            score = "" if item.score is None else f" score={item.score:.3f}"
            print(f"{item.path}:{item.line}: {item.source}:{item.label}{score} {item.preview}")
    return 2 if findings and args.fail_on_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
