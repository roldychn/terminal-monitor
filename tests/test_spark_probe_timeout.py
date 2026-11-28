import os
import signal
import subprocess
import time

from terminal_monitor.collectors.spark import _remote_probe_script


def test_stalled_gpu_probe_does_not_block_host_metrics_or_overlap(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls"
    fake = fake_bin / "nvidia-smi"
    fake.write_text(f"#!/bin/sh\nprintf 'called\\n' >> '{calls}'\nsleep 30\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}", XDG_RUNTIME_DIR=str(tmp_path))
    script = _remote_probe_script({"services": {"rag": {"enabled": False}, "flux": {"enabled": False}}})
    processes = []
    outputs = []
    try:
        for index in range(2):
            output = (tmp_path / f"output-{index}").open("w+")
            outputs.append(output)
            processes.append(subprocess.Popen(["bash", "-c", script], env=env, stdout=output,
                                              stderr=subprocess.STDOUT, start_new_session=True))
            if index == 0:
                deadline = time.monotonic() + 2
                while not calls.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert calls.exists()
        for process in processes:
            assert process.wait(timeout=6) == 0
        assert calls.read_text().splitlines() == ["called"]
        for output in outputs:
            output.seek(0)
            assert "__CPU1__" in output.read()
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for output in outputs:
            output.close()
