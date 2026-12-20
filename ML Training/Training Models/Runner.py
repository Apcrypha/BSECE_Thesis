# this code runs all the scripts in the Training Models folder in the correct order, ensuring that base learners are executed before ensemble models. It also sets up a temporary environment to handle matplotlib behavior and prefixes saved figures with the pollutant name.

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ==============================================================================
# 1. CONFIGURE EXECUTION SEQUENCE (Base Learners FIRST -> Ensemble LAST)
# ==============================================================================
PIPELINE_STAGES = {
    "PM2.5": [
        "RF PM2.5.py",
        "MLR PM2.5.py",
        "SVR RBF PM2.5.py",
        "SVR Linear PM2.5.py",
        "SVR Poly PM2.5.py",
        "Ensemble PM2.5.py",  # Must always be last in its group
    ],
    "PM10": [
        "RF PM10.py",
        "MLR PM10.py",
        "SVR RBF PM10.py",
        "SVR Linear PM10.py",
        "SVR Poly PM10.py",
        "Ensemble PM10.py",  # Must always be last in its group
    ],
}

# ==============================================================================
# 2. RELIABLY LOCATE root, root/Training Models/PM2.5, & root/Training Models/PM10
# ==============================================================================
START_DIR = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
)

PROJECT_ROOT = None
for candidate in [START_DIR, *START_DIR.parents]:
  if (candidate / "Training Models" / "PM2.5").is_dir() and (
      candidate / "Training Models" / "PM10"
  ).is_dir():
    PROJECT_ROOT = candidate
    break

if PROJECT_ROOT is None:
  raise FileNotFoundError(
      f"Could not find 'Training Models/PM2.5' and 'Training Models/PM10' "
      f"starting from: {START_DIR}"
  )

MODELS_BASE_DIR = PROJECT_ROOT / "Training Models"

# ==============================================================================
# 3. HEADLESS & COLLISION-SAFE MATPLOTLIB HOOK (Covers plt.savefig & fig.savefig)
# ==============================================================================
HOOK_CODE = """
import os
import matplotlib
matplotlib.use("Agg", force=True)
matplotlib.use = lambda *args, **kwargs: None  # Prevent child scripts from overriding Agg

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

_pollutant_tag = os.environ.get("ACTIVE_POLLUTANT", "")
_orig_plt_savefig = plt.savefig
_orig_fig_savefig = Figure.savefig

def _prefix_path(fname):
    if isinstance(fname, (str, os.PathLike)) and _pollutant_tag:
        dirname, basename = os.path.split(os.fspath(fname))
        if basename and not basename.lower().startswith(_pollutant_tag.lower()):
            basename = f"{_pollutant_tag}_{basename}"
        return os.path.join(dirname, basename) if dirname else basename
    return fname

def _safe_plt_savefig(fname, *args, **kwargs):
    return _orig_plt_savefig(_prefix_path(fname), *args, **kwargs)

def _safe_fig_savefig(self, fname, *args, **kwargs):
    return _orig_fig_savefig(self, _prefix_path(fname), *args, **kwargs)

plt.savefig = _safe_plt_savefig
Figure.savefig = _safe_fig_savefig
plt.show = lambda *args, **kwargs: None
"""


def resolve_script_path(folder_path: Path, expected_name: str) -> Path:
  """Matches exact filename first, then falls back to case-insensitive match."""
  exact_path = folder_path / expected_name
  if exact_path.is_file():
    return exact_path

  for existing_file in folder_path.glob("*.py"):
    if existing_file.name.lower() == expected_name.lower():
      return existing_file

  available = [f.name for f in sorted(folder_path.glob("*.py"))]
  raise FileNotFoundError(
      f"Missing '{expected_name}' in '{folder_path}'.\n"
      f"Available .py files in that folder: {available}"
  )


def run_pipeline():
  total_start = time.time()
  print(f"Project Root : {PROJECT_ROOT}")
  print(f"PM2.5 Folder : {MODELS_BASE_DIR / 'PM2.5'}")
  print(f"PM10 Folder  : {MODELS_BASE_DIR / 'PM10'}\n")

  # Pre-validate all script paths before executing anything
  resolved_plan = {}
  for pollutant, script_list in PIPELINE_STAGES.items():
    folder_path = MODELS_BASE_DIR / pollutant
    resolved_plan[pollutant] = [
        resolve_script_path(folder_path, name) for name in script_list
    ]

  with tempfile.TemporaryDirectory() as hook_dir:
    hook_file = Path(hook_dir) / "sitecustomize.py"
    hook_file.write_text(HOOK_CODE, encoding="utf-8")

    for pollutant, script_paths in resolved_plan.items():
      print("=" * 65)
      print(f"STARTING PIPELINE: {pollutant}")
      print("=" * 65)

      for step_idx, script_path in enumerate(script_paths, start=1):
        print(
            f"\n[{pollutant} | Step {step_idx}/{len(script_paths)}] Running:"
            f" {script_path.name} ..."
        )
        step_start = time.time()

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["ACTIVE_POLLUTANT"] = pollutant
        existing_pypath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{hook_dir}{os.pathsep}{existing_pypath}"
            if existing_pypath
            else hook_dir
        )

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            env=env,
        )

        if result.returncode != 0:
          print(
              f"\n[ERROR] '{script_path.name}' crashed with exit code"
              f" {result.returncode}."
          )
          print(
              "Check the traceback printed directly above this message to fix"
              " that model script."
          )
          sys.exit(result.returncode)

        elapsed = time.time() - step_start
        print(
            f"[{pollutant} | Step {step_idx}/{len(script_paths)}] Completed in"
            f" {elapsed:.2f}s"
        )

  total_elapsed = time.time() - total_start
  print("\n" + "=" * 65)
  print(f"ALL PM2.5 AND PM10 MODELS COMPLETED IN {total_elapsed:.2f}s")
  print("=" * 65)


if __name__ == "__main__":
  run_pipeline()