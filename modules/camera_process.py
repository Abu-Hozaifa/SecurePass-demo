"""Run the attendance camera (attendance.py) as a child process of the dashboard.

The process handle lives in this module, so it survives Streamlit reruns and is shared
by every browser tab: there is only ever one camera window.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMERA_CMD = [sys.executable, "-u", str(ROOT / "attendance.py"), "--once"]
LOG_PATH = "data/exports/camera.log"  # inside a git-ignored folder: it contains names

_proc = None
_log_path = LOG_PATH


def is_running() -> bool:
    return _proc is not None and _proc.poll() is None


def start(cmd=None, log_path: str = LOG_PATH) -> bool:
    """Start the camera. False if it is already running."""
    global _proc, _log_path
    if is_running():
        return False
    _log_path = log_path
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        _proc = subprocess.Popen(cmd or CAMERA_CMD, stdout=log, stderr=subprocess.STDOUT)
    return True


def stop() -> None:
    global _proc
    if is_running():
        _proc.terminate()
        _proc.wait(timeout=10)
    _proc = None


def last_error() -> str:
    """Why the camera quit on its own, or '' if it is running, was stopped or exited cleanly."""
    if _proc is None or _proc.poll() in (None, 0):
        return ""
    lines = Path(_log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith("ERROR:"):
            return line[len("ERROR:"):].strip()
    return f"Camera stopped unexpectedly. Details are in {_log_path}."
