"""app.py starts without a GPU and names its output files as documented."""
import os
import subprocess
import sys
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import app  # noqa: E402


def test_help_runs():
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.path.join(REPO_ROOT, "src")
    result = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "app.py"), "--help"],
                            capture_output=True, text=True, env=environment)
    assert result.returncode == 0, result.stderr
    assert "--task" in result.stdout


def make_args(assertion=False, probe=False, sample_corruption=False, all_distractor=False):
    return SimpleNamespace(assertion_status=assertion, probe_status=probe,
                           sample_corruption_status=sample_corruption, all_distractor_status=all_distractor)


def test_distractor_names():
    assert app.get_distractor_name(app.get_distractor_styles(make_args(assertion=True))) == "assertion"
    assert app.get_distractor_name(app.get_distractor_styles(make_args(all_distractor=True))) == "all"
    styles = app.get_distractor_styles(make_args(assertion=True, probe=True, sample_corruption=True))
    assert app.get_distractor_name(styles) == "all"
    assert app.get_distractor_name(app.get_distractor_styles(make_args(probe=True, sample_corruption=True))) == "probe_sample_corruption"
