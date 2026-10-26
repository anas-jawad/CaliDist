"""The run_info.json file saved next to every output file."""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

from calidist.config import get_model_id

# Packages whose versions are written to run_info.json
RECORDED_PACKAGES = ["torch", "transformers", "openai", "google-genai", "numpy", "pandas"]


def get_git_commit(repo_dir):
    """The current git commit of the code, or 'unknown' outside a git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_package_versions():
    versions = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def write_run_info(path, settings, num_samples, repo_dir):
    """
    Save what is needed to tell how an output file was made.
    settings: dict with task, model_name, split, distractor, distractor_count,
    selfcon_baselines and input_path.
    """
    run_info = {
        "task": settings["task"],
        "model_name": settings["model_name"],
        "model_id": get_model_id(settings["model_name"]),
        "split": settings["split"],
        "distractor": settings["distractor"],
        "distractor_count": settings["distractor_count"],
        "selfcon_baselines": settings["selfcon_baselines"],
        "input_path": settings["input_path"],
        "num_samples": num_samples,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_dir),
        "python_version": platform.python_version(),
        "package_versions": get_package_versions(),
        "command": " ".join(sys.argv),
    }
    with open(path, "w") as run_info_file:
        json.dump(run_info, run_info_file, indent=2)
