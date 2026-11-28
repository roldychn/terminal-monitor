from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from privacy_scan import candidate_files, load_config, read_text, regex_findings  # noqa: E402


def test_privacy_scan_excludes_private_config(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("host: spark.local\n", encoding="utf-8")
    config = load_config(None)

    files = [path.name for path in candidate_files(tmp_path, config)]
    assert files == ["README.md"]


def test_privacy_scan_masks_regex_values(tmp_path: Path) -> None:
    fp = tmp_path / "README.md"
    fp.write_text("Contact alice@example.com from 192.168.1.5\n", encoding="utf-8")
    config = load_config(None)
    text = read_text(fp)

    findings = regex_findings(tmp_path, fp, text or "", config, show_values=False)
    assert {item.label for item in findings} == {"private_email", "private_network"}
    assert all(item.preview.startswith("<redacted") for item in findings)
