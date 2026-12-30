"""Build the standalone Representative Storm Selection Tool executable."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

APP_NAME = "Representative Storm Selection Tool"
PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parent
SPEC_FILE = PACKAGING_DIR / "storm_selection_gui32.spec"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Build the standalone '{APP_NAME}' executable with PyInstaller."
    )
    return parser.parse_args()


def main() -> int:
    parse_args()

    if not SPEC_FILE.is_file():
        print(f"Error: Spec file not found at {SPEC_FILE}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as work_dir:
        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(PACKAGING_DIR),
            "--workpath",
            work_dir,
            str(SPEC_FILE),
        ]

        print(f"Building from: {REPO_ROOT}")
        print(f"Running: {' '.join(cmd)}")

        result = subprocess.run(cmd, cwd=REPO_ROOT)
        if result.returncode != 0:
            return result.returncode

    exe_name = f"{APP_NAME}.exe" if sys.platform == "win32" else APP_NAME
    output_path = PACKAGING_DIR / exe_name
    if output_path.exists():
        print(f"\nBuild complete: {output_path}")
    else:
        print(f"\nBuild finished. Check output under: {PACKAGING_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
