"""Verify a frozen typed deduction against native knowledge graph records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .domain import Fault, dependencies, digest, fail, parse_json, search, shape, validate_trace
from .emission import lean_source
from .input_binding import binding_source
from .sources import verify_sources

HERE = Path(__file__).resolve().parents[1]


def read_bound_json(path):
    raw = path.read_bytes()
    value = parse_json(raw.decode("utf-8"))
    expected = json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if raw != expected.encode("ascii"):
        fail("E_INPUT_BYTES", path.name, "Expected frozen JSON: ASCII escapes, indent=2, LF and final newline")
    return value, expected


def check(args):
    package, package_text = read_bound_json(args.package)
    request, request_text = read_bound_json(args.request)
    shape(request, ["format", "package_sha256", "goal", "allowed_assumptions"],
          ["request_id", "source_root", "policy", "verifier_binding"], "/request")
    if request["format"] != "maizelean.request.v1" or request.get("policy", "typed_evidence_v1") != "typed_evidence_v1":
        fail("E_REQUEST_FORMAT", "/request", "Unsupported request format or policy")
    package_id = digest(package)
    if args.package_sha256 != package_id or request["package_sha256"] != package_id:
        fail("E_PACKAGE_HASH", "/package_sha256", "Package differs from the requested or independently pinned package")
    request_id = digest({k: v for k, v in request.items() if k != "request_id"})
    if request.get("request_id", request_id) != request_id:
        fail("E_REQUEST_HASH", "/request_id", "Request hash mismatch")
    if sorted(request["allowed_assumptions"]) != sorted(args.allow_assumption):
        fail("E_ASSUMPTION", "/allowed_assumptions", "Explicitly authorize each frozen assumption")
    if not package.get("sources") or package.get("example"):
        fail("E_GROUNDING", "/sources", "Expected a production package with original KG sources")
    source_checks = verify_sources(package, args.kg_root)
    assumptions = request["allowed_assumptions"]
    trace = (parse_json(args.trace.read_text(encoding="utf-8")) if args.trace
             else search(package, assumptions)["trace"])
    known, closed = validate_trace(package, assumptions, trace)
    goal = request["goal"]
    reached = goal in known
    if args.outcome == "proved" and not reached:
        fail("E_GOAL", "/trace", "Trace did not reach the frozen goal")
    if args.outcome != "proved" and (reached or not closed):
        fail("E_FRONTIER", "/trace", "Non-derivation requires a closed frontier excluding the goal")
    source = lean_source(package, dict(request, request_id=request_id), trace, args.outcome)
    source = binding_source(source, [package, request], [package_text, request_text])
    version = subprocess.check_output([args.lean, "--version"], text=True).strip()
    pin = (HERE / "lean-toolchain").read_text().strip().split(":v")[-1]
    if f"version {pin}," not in version:
        raise ValueError(f"Expected Lean {pin}")
    library = HERE / ".lake/build/lib/lean"
    if not (library / "extension/InputBinding.olean").is_file():
        raise ValueError("Run python lean/build.py before checking a deduction")
    data = source.encode("utf-8")
    with tempfile.TemporaryDirectory() as folder:
        proof = Path(folder) / "Check.lean"
        proof.write_bytes(data)
        run = subprocess.run([args.lean, str(proof)], cwd=folder, env=dict(os.environ, LEAN_PATH=str(library)),
                             capture_output=True, encoding="utf-8", errors="replace", timeout=args.timeout)
    if run.returncode or "declaration uses 'sorry'" in run.stdout + run.stderr or "sorryAx" in run.stdout + run.stderr:
        raise ValueError("Lean rejected the certificate\n" + run.stdout + run.stderr)
    verify_sources(package, args.kg_root)
    if args.certificate:
        with args.certificate.open("xb") as output:
            output.write(data)
    return {"checked": True, "scope": "typed_source_bound", "outcome": args.outcome,
            "package_sha256": package_id, "request_id": request_id, "goal": goal,
            "permitted_assumptions": assumptions, "trace": trace, "sources": source_checks,
            "goal_dependencies": dependencies(package, assumptions, trace, goal),
            "input_bytes_bound": True, "lean_version": version,
            "certificate_sha256": hashlib.sha256(data).hexdigest()}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("--kg-root", type=Path, required=True, help="Read-only native KG directory")
    parser.add_argument("--package-sha256", required=True, help="Canonical package digest from a trusted record")
    parser.add_argument("--trace", type=Path, help="JSON array of ordered rule IDs; otherwise find a trace")
    parser.add_argument("--allow-assumption", action="append", default=[], metavar="ID")
    parser.add_argument("--outcome", choices=["proved", "not_derivable_in_verified_fragment"], default="proved")
    parser.add_argument("--certificate", type=Path, help="Create a new file with the checked Lean proof")
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--timeout", type=int, default=600, help="Kernel timeout in seconds")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(check(args), ensure_ascii=True))
        return 0
    except Fault as exc:
        print(json.dumps(exc.as_dict()), file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
    return 1
