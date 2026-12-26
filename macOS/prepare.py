"""Assemble local application resources in a new, private staging directory."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def standalone(target, deps):
    # A Homebrew or system interpreter can depend on an external framework.
    # This layout is intended only for the relocatable standalone distribution.
    prefix = Path(sys.base_prefix)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    if not (prefix / "BUILD").is_file() or not (prefix / "bin" / version).is_file():
        raise SystemExit("Use a uv-managed standalone CPython for --standalone")
    target.mkdir()
    (target / "bin").mkdir()
    shutil.copy2(prefix / "bin" / version, target / "bin" / "python3")
    shutil.copy2(prefix / "BUILD", target)
    library = target / "lib" / version
    shutil.copytree(
        prefix / "lib" / version,
        library,
        ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc"),
    )
    for lib in (prefix / "lib").glob("*.dylib"):
        shutil.copy2(lib, target / "lib" / lib.name)
    packages = library / "site-packages"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--link-mode",
            "copy",
            "--only-binary",
            ":all:",
            "--python",
            sys.executable,
            "--target",
            packages,
            *deps,
        ],
        check=True,
    )
    # Avoid including console-entry scripts with build-specific shebangs.
    if (packages / "bin").is_dir():
        shutil.rmtree(packages / "bin")
    subprocess.run(
        [
            target / "bin" / "python3",
            "-I",
            "-B",
            "-c",
            "import numpy, scipy, h5py, pyvista, vtkmodules",
        ],
        cwd=target,
        check=True,
    )


def prepare(resources, portable):
    root = Path(__file__).resolve().parents[1]
    src = root / "eonpost"
    core = resources / "Core" / "eonpost"
    core.mkdir(parents=True)
    for item in src.iterdir():
        if item.suffix in {".py", ".html", ".js", ".css"}:
            shutil.copy2(item, core / item.name)
    if portable:
        spec = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        standalone(resources / "Runtime", spec["project"]["dependencies"])
        python = resources / "Runtime/bin/python3"
    else:
        (resources / "python.path").write_text(sys.executable, encoding="utf-8")
        python = Path(sys.executable)
    with tempfile.TemporaryDirectory(dir=resources.parent.parent.parent) as folder:
        out = Path(folder) / "demo"
        env = dict(
            os.environ, MPLCONFIGDIR=folder, XDG_CACHE_HOME=folder, PYVISTA_OFF_SCREEN="true"
        )
        subprocess.run(
            [python, "-B", "-m", "eonpost", "demo", "-o", out],
            cwd=resources / "Core",
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        demo = resources / "Demo"
        demo.mkdir()
        (out / "input").rename(demo / "input")
        (out / "analysis/report.html").rename(demo / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    prepare(args.resources.resolve(), args.standalone)
