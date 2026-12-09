"""Emit a path certificate from reviewed routes and independently reopened KG evidence."""
from .paths import native_legs
from .verification import boolean, digest, lean_string, pair, seq


def leg_literal(leg, sources):
    def group(g):
        evidence = seq(pair(lean_string(uid), lean_string(sources[uid]["sha256"])) for uid in g["source_ids"])
        return "⟨" + ", ".join([lean_string(g[k]) for k in ("item_id", "point_id", "article_id")]
                               + [evidence]) + "⟩"
    fields = [lean_string(leg[k]) for k in ("linkage_id", "src", "dst")]
    return "⟨" + ", ".join(fields + [lean_string(digest(leg)), seq(map(group, leg["evidence_groups"]))]) + "⟩"


def extend_certificate(code, clauses, traversal, sources, review, kg, index):
    routes = {r["id"]: r for r in traversal["paths"]}
    decisions = {d["id"]: d for d in review["decisions"]}
    uses, native = [], {}
    with native_legs(kg, index) as (_, witnessed):
        for clause in clauses:
            route = routes[clause["path_id"]]
            if digest(route) != clause["path_sha256"]:
                raise ValueError("Reviewed route digest differs from the displayed route")
            for leg in route["legs"]:
                lid = leg["linkage_id"]
                if lid not in native:
                    fresh = witnessed(lid)
                    if not fresh:
                        raise ValueError(f"Missing native path witnesses for {lid}")
                    native[lid] = leg_literal(*fresh)
            checks = decisions[clause["id"]]["path_checks"]
            fields = [lean_string(clause["id"]), lean_string(clause["binding"]),
                      seq(leg_literal(leg, sources) for leg in route["legs"])]
            fields.extend(boolean(checks[k]) for k in ("leg_support", "context_compatible", "inference_qualified"))
            uses.append("⟨" + ", ".join(fields) + "⟩")
    target = "(some " + lean_string(traversal["target"]) + ")" if traversal["target"] else "none"
    return "import PathBinding\n" + code + "\n".join([
        "open MaizePath",
        "def nativeLegs : List Leg := " + seq(native.values()),
        "def routeUses : List RouteUse := " + seq(uses),
        "def pathBound := pathsOK nativeLegs " + seq(map(lean_string, traversal["starts"])) +
        " " + target + " " + str(int(traversal["max_hops"])) + " clauses routeUses",
        "theorem checked_answer_and_paths : (bound && pathBound) = true := by decide +kernel", "",
    ])

