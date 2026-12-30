"""Build the standalone Representative Storm Selection Tool executable."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

APP_NAME = "Representative Storm Selection Tool"
PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parent
SPEC_FILE = PACKAGING_DIR / "storm_selection_gui32.spec"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Build the standalone '{APP_NAME}' executable with PyInstaller."
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Reuse PyInstaller's build cache instead of passing --clean.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not SPEC_FILE.is_file():
        print(f"Error: Spec file not found at {SPEC_FILE}", file=sys.stderr)
        return 1

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm"]
    if not args.no_clean:
        cmd.append("--clean")
    cmd.append(str(SPEC_FILE))

    print(f"Building from: {REPO_ROOT}")
    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        return result.returncode

    exe_name = f"{APP_NAME}.exe" if sys.platform == "win32" else APP_NAME
    output_path = REPO_ROOT / "dist" / exe_name
    if output_path.exists():
        print(f"\nBuild complete: {output_path}")
    else:
        print(f"\nBuild finished. Check output under: {REPO_ROOT / 'dist'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
