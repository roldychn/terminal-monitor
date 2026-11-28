import json
import subprocess
import sys

from terminal_monitor.config import load_config


def test_module_cli_help_from_another_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "terminal_monitor", "--help"], cwd=tmp_path,
        capture_output=True, text=True, check=True,
    )
    assert "--once" in result.stdout
    assert "--config" in result.stdout


def test_default_config_uses_callers_directory(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps({"hosts": {"workstation": {"label": "Local test host"}}}))
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config["hosts"]["workstation"]["label"] == "Local test host"
    assert config["_config_path"] == str(path)
