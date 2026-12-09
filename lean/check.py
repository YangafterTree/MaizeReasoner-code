"""Check a proposed trace against a separately supplied, finite Horn theory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile



HERE = Path(__file__).resolve().parent
SCHEMAS = HERE.parent / "schemas"


def read_input(path, schema_name):
    from jsonschema import Draft202012Validator
    value = json.loads(path.read_text(encoding="utf-8"))
    schema = json.loads((SCHEMAS / schema_name).read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(value), key=lambda e: e.json_path)
    if errors:
        raise ValueError(f"{path.name} at {errors[0].json_path}: {errors[0].message}")
    return value


def proof_source(theory, request):
    atoms = {}
    def atom(label):
        return atoms.setdefault(label, len(atoms))

    facts = [atom(entry["atom"]) for entry in theory["facts"]]
    rules = {}
    definitions = []
    for entry in theory["rules"]:
        name = entry["id"]
        if name in rules:
            raise ValueError(f"Repeated rule ID: {name}")
        rules[name] = f"r{len(rules)}"
        inputs = [atom(label) for label in entry["premises"]]
        result = atom(entry["conclusion"])
        definitions.append(f"def {rules[name]} : Rule := ⟨{inputs}, {result}⟩")

    for name in request["trace"]:
        if name not in rules:
            raise ValueError(f"Unknown rule ID: {name}")
    trace = ", ".join(rules[name] for name in request["trace"])
    library = ", ".join(rules.values())
    goal = atom(request["conclusion"])
    return "\n".join([
        "import MaizeLean.Checker.Trace", "open MaizeLean.Horn", *definitions,
        f"def theory : Theory := ⟨{facts}, [{library}]⟩",
        f"example : Entails theory {goal} := by",
        f"  exact checked_proof_entails (trace := [{trace}]) (by decide +kernel)", "",
    ])


def main():
    if sys.argv[1:2] == ["grounded"]:
        from grounding.verify import main as grounded_main
        return grounded_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, epilog="For KG evidence and typed rules use: check.py grounded --help")
    parser.add_argument("theory", type=Path, help="Approved facts and allowed rules")
    parser.add_argument("request", type=Path, help="Ordered rule IDs and proposed conclusion")
    parser.add_argument("--lean", default="lean")
    args = parser.parse_args()
    try:
        theory = read_input(args.theory, "theory.schema.json")
        request = read_input(args.request, "request.schema.json")
        source = proof_source(theory, request)
        version = subprocess.check_output([args.lean, "--version"], text=True)
        pinned = (HERE / "lean-toolchain").read_text().strip().split(":v")[-1]
        if f"version {pinned}," not in version:
            raise ValueError(f"Expected Lean {pinned}. Found {version.strip()}")
        library = HERE / ".lake/build/lib/lean"
        if not (library / "MaizeLean/Checker/Trace.olean").is_file():
            raise ValueError("Build the library in lean/ with lake build first.")
        env = dict(os.environ, LEAN_PATH=str(library))
        with tempfile.TemporaryDirectory() as temp:
            proof = Path(temp) / "Check.lean"
            proof.write_text(source, encoding="utf-8")
            run = subprocess.run([args.lean, str(proof)], env=env, capture_output=True,
                                 text=True, timeout=120)
        if run.returncode:
            print(run.stdout + run.stderr, file=sys.stderr)
            return 1
        print(json.dumps({"checked": True, "scope": "supplied_horn_theory", "sources_checked": False, "conclusion": request["conclusion"]}))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
