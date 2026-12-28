"""Runs the headless Node harness for workspace.js view toggle + live preview.

The harness (tests/js/test_workspace_view_preview.js) stubs just enough DOM /
canvas to load app/static/js/workspace.js and asserts that:
  · the replacement text is drawn on top of the original image in the
    "显示原文字" view (and is not hidden there),
  · parameter edits on the right panel stay in the current view and redraw the
    live preview immediately (no forced jump back to the result view),
  · an already-baked applied region keeps a clean result image until edited,
  · manual font-size edits turn auto-fit off.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tests" / "js" / "test_workspace_view_preview.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_workspace_view_toggle_and_live_preview():
    proc = subprocess.run(
        ["node", str(SCRIPT)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "ALL VIEW-TOGGLE CHECKS PASSED" in proc.stdout
