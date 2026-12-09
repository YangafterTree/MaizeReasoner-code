"""Compile the bundled modules using the pinned Lean compiler."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MODULES = (
    "Types", "PredicateContract", "BridgeClosure", "AnswerBinding", "PathBinding",
    "MaizeLean/Core/Domain", "MaizeLean/Core/Safety", "MaizeLean/Logic/Horn",
    "MaizeLean/Checker/Trace", "MaizeLean/Logic/Modules", "MaizeLean/Semantics/Measurement",
    "MaizeLean/Semantics/Biology", "MaizeLean/Semantics/Experiment",
    "MaizeLean/Checker/Declaration", "MaizeLean", "extension/Open", "extension/InputBinding",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    args = parser.parse_args()
    version = subprocess.check_output([args.lean, "--version"], text=True)
    pinned = (HERE / "lean-toolchain").read_text().strip().split(":v")[-1]
    if f"version {pinned}," not in version:
        parser.error(f"Expected Lean {pinned}. Found {version.strip()}")
    target = HERE / ".lake/build/lib/lean"
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        staging = Path(work)
        for name in MODULES:
            obj = staging / (name + ".olean")
            obj.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([args.lean, "-o", str(obj), name + ".lean"], cwd=HERE,
                           env=dict(os.environ, LEAN_PATH=str(staging)), check=True)
        for artifact in staging.rglob("*"):
            if artifact.is_file():
                destination = target / artifact.relative_to(staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(artifact, destination)


if __name__ == "__main__":
    main()
