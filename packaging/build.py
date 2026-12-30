"""Build the standalone Representative Storm Selection Tool executable."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

APP_NAME = "RepresentativeStormSelectionTool"
PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parent
SRC_DIR = REPO_ROOT / "src"
SPEC_FILE = PACKAGING_DIR / "storm_selection_gui32.spec"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Build the standalone '{APP_NAME}' executable with PyInstaller."
    )
    return parser.parse_args()


def prompt_create_zip() -> bool:
    try:
        answer = input(
            f"Create a .zip archive in '{PACKAGING_DIR.name}/' with the executable and src/ contents? [y/N]: "
        )
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def create_zip_archive(output_path: Path, src_dir: Path, zip_path: Path) -> Path:
    root_dir = Path(APP_NAME)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(output_path, arcname=(root_dir / output_path.name).as_posix())
        for file_path in sorted(src_dir.rglob("*")):
            if (
                file_path.is_file()
                and "__pycache__" not in file_path.parts
                and file_path.suffix != ".pyc"
            ):
                zf.write(
                    file_path,
                    arcname=(root_dir / file_path.relative_to(REPO_ROOT)).as_posix(),
                )
    return zip_path


def main() -> int:
    parse_args()

    if not SPEC_FILE.is_file():
        print(f"Error: Spec file not found at {SPEC_FILE}", file=sys.stderr)
        return 1

    should_zip = prompt_create_zip()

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
        if should_zip:
            if not SRC_DIR.is_dir():
                print(f"Error: Source directory not found at {SRC_DIR}", file=sys.stderr)
                return 1
            zip_path = PACKAGING_DIR / f"{APP_NAME}.zip"
            create_zip_archive(output_path, SRC_DIR, zip_path)
            print(f"Zip archive created: {zip_path}")
    else:
        print(f"\nBuild finished. Check output under: {PACKAGING_DIR}")
        if should_zip:
            print("Warning: Executable not found; skipped creating zip archive.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
