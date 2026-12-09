"""Bind displayed clauses to checked source excerpts and explicit review decisions."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

SCOPE = ("subject", "relation", "object", "organism", "tissue", "treatment", "time", "readout")
CHECKS = ("identity", "direction", "conditions", "source_support", "numbers", "uncertainty")
HERE = Path(__file__).resolve().parents[1] / "lean"


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def lean_string(value):
    if any(ord(c) < 32 and c not in "\n\t\r" for c in value):
        raise ValueError("Unsupported control character in certificate")
    return json.dumps(value, ensure_ascii=False)


def seq(xs):
    return "[" + ", ".join(xs) + "]"


def pair(a, b):
    return "(" + a + ", " + b + ")"


def boolean(v):
    if type(v) is not bool:
        raise ValueError("Review flags must be JSON booleans")
    return "true" if v else "false"


def certificate(clauses, sources, review):
    ids = [c["id"] for c in clauses]
    submitted = review["decisions"]
    if not isinstance(submitted, list) or sorted(d["id"] for d in submitted) != sorted(ids):
        raise ValueError("Review must cover every displayed clause exactly once")
    decisions = {d["id"]: d for d in submitted}
    cdefs, ddefs = [], []
    def witness(uid):
        return pair(lean_string(uid), lean_string(sources[uid]["sha256"]))
    for c in clauses:
        cid = c["id"]
        d = decisions[cid]
        if d["binding"] != c["binding"] or set(d["checks"]) != set(CHECKS):
            raise ValueError(f"Incomplete or mismatched review for {cid}")
        checks = [boolean(d["checks"][k]) for k in CHECKS]
        scope = seq("some " + lean_string(c["scope"][k]) if k in c["scope"] else "none" for k in SCOPE)
        refs = seq(witness(u) for u in dict.fromkeys(x["id"] for x in c["citations"]))
        cdefs.append("⟨" + ", ".join([lean_string(cid), lean_string(c["text"]), "1", scope, refs, lean_string(c["binding"])]) + "⟩")
        ddefs.append("⟨" + ", ".join([lean_string(cid), lean_string(d["binding"]), boolean(all(v == "true" for v in checks)), "1", seq(checks)]) + "⟩")
    cover, rcover = [], []
    for n, part in enumerate(review["parts"], 1):
        if not isinstance(part["text"], str) or not part["text"].strip():
            raise ValueError("A reviewed question part must have text")
        linked = part["ids"]
        if not isinstance(linked, list) or any(i not in ids for i in linked) or len(set(linked)) != len(linked):
            raise ValueError("Invalid clause IDs in question coverage")
        key = lean_string(f"Q{n}")
        cover.append(pair(key, seq(map(lean_string, linked))))
        rcover.append(pair(key, boolean(part["covered"])))
    return "\n".join([
        "import AnswerBinding", "open MaizeAnswer",
        "def clauses : List Clause := " + seq(cdefs), "def decisions : List Decision := " + seq(ddefs),
        "def bound : Bool := wholeAnswerOK clauses decisions " + seq(witness(k) for k in sources) +
        " " + seq(map(lean_string, ids)) + " " + seq(cover) + " " + seq(rcover) +
        " " + boolean(review["complete"]) + " true " + boolean(review["numeric"]),
        "example : bound = true := by decide +kernel", "",
    ])


def toolchain(lean):
    library = HERE / ".lake/build/lib/lean"
    if not (library / "AnswerBinding.olean").is_file():
        raise ValueError("Compile the bundled Lean modules using lean/build.py first")
    version = subprocess.run([lean, "--version"], capture_output=True, text=True, check=True, timeout=15)
    pinned = (HERE / "lean-toolchain").read_text().strip().split(":v")[-1]
    if f"version {pinned}," not in version.stdout:
        raise ValueError(f"Lean {pinned} is required")
    return library


def check(source, lean, library):
    with tempfile.TemporaryDirectory() as folder:
        code = Path(folder) / "Answer.lean"
        code.write_text(source, encoding="utf-8")
        result = subprocess.run([lean, str(code)], env=dict(os.environ, LEAN_PATH=str(library)),
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
    return result.returncode == 0, (result.stdout + result.stderr).strip()

