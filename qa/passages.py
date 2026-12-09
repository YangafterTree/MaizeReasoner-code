"""Index and retrieve original KG article passages with SQLite FTS5."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import tempfile

STOP = set("a an and are as at be by can could did do does explain for from give how in into is it its may of on or that the their these this to under was were what which with would maize evidence mechanism gene genes".split())


def article_file(kg, article_id, filename):
    if not re.fullmatch(r"A[0-9]+", article_id):
        raise ValueError("Invalid KG article identifier")
    path = (kg / "Article" / article_id / filename).resolve()
    path.relative_to(kg.resolve())
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("article_id") != article_id:
        raise ValueError(f"KG owner mismatch for {article_id}/{filename}")
    return data


def build_index(kg, target):
    if target.exists():
        raise ValueError("Choose a new passage index filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        staging = Path(folder) / "passages.sqlite"
        with closing(sqlite3.connect(staging)) as db, db:
            db.executescript("""
                CREATE TABLE sentences(uid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,
                    article TEXT NOT NULL, text TEXT NOT NULL, source_type TEXT NOT NULL);
                CREATE VIRTUAL TABLE sentence_fts USING fts5(text,content='sentences',content_rowid='uid');
                CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
            """)
            with (kg / "Article/article_index.jsonl").open(encoding="utf-8-sig") as articles:
                for line in articles:
                    if not line.strip():
                        continue
                    aid = json.loads(line)["article_id"]
                    units = article_file(kg, aid, "content.json")["content"]
                    for unit in units:
                        if not re.fullmatch(aid + r"C[0-9]+", unit["content_id"]):
                            raise ValueError(f"Invalid content identifier under {aid}")
                        if not isinstance(unit["text"], str):
                            raise ValueError(f"Missing text for {unit['content_id']}")
                    db.executemany("INSERT INTO sentences(id,article,text,source_type) VALUES(?,?,?,?)",
                                   ((u["content_id"], aid, u["text"], u.get("source_type") or "unknown") for u in units))
            count = db.execute("SELECT count(*) FROM sentences").fetchone()[0]
            if not count:
                raise ValueError("No source passages found")
            db.execute("INSERT INTO sentence_fts(sentence_fts) VALUES('rebuild')")
            db.execute("INSERT INTO meta VALUES('status','complete')")
        # Publish the complete database atomically without replacing a concurrent build.
        target.hardlink_to(staging)
    return count


def query_plans(query):
    tokens = list(dict.fromkeys(t for t in re.findall(r"[^\W_]+", query, re.UNICODE)
                                if t.casefold() not in STOP))[:16]
    if not tokens:
        return [], []
    def variant(t):
        forms = dict.fromkeys([t, re.sub(r"^Zm(?=[A-Z0-9])", "", t)])
        return "(" + " OR ".join('"' + s + '"' + ("*" if len(s) >= 3 else "") for s in forms) + ")"
    names = [variant(t) for t in tokens if any(c.isalpha() for c in t) and any(c.isdigit() for c in t)]
    terms = [variant(t) for t in tokens]
    plans = [" AND ".join('"' + t + '"' for t in tokens), " AND ".join(terms)]
    if names:
        plans.extend([" AND ".join(names), " OR ".join(names)])
    else:
        plans.append(" OR ".join(terms))
    return tokens, list(dict.fromkeys(plans))


def search(kg, index, query, limit):
    terms, plans = query_plans(query)
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT value FROM meta WHERE key='status'").fetchone() != ("complete",):
            raise ValueError("A complete passage index is required")
        rows = []
        for plan in plans:
            rows = db.execute("""
                SELECT s.id,s.article,s.text FROM sentence_fts JOIN sentences s ON s.uid=sentence_fts.rowid
                WHERE sentence_fts MATCH ? ORDER BY rank LIMIT ?
            """, (plan, limit)).fetchall()
            if rows:
                break

    articles = {}
    results = {}
    adjacent = []
    def add(unit, aid, role):
        uid, text = unit["content_id"], unit["text"]
        if not re.fullmatch(aid + r"C[0-9]+", uid):
            raise ValueError("Source identifier and article differ")
        if uid in results or not text.strip():
            return
        # Present a contiguous excerpt and retain the full unit hash for local replay.
        anchors = [text.casefold().find(t.casefold()) for t in sorted(terms, key=len, reverse=True)]
        start = max(0, next((v for v in anchors if v >= 0), 0) - 400) if len(text) > 1800 else 0
        start = min(start, max(0, len(text) - 1800))
        results[uid] = dict(id=uid, article=aid, role=role, source_type=unit.get("source_type"),
                            doi=articles[aid][2].get("doi"), title=articles[aid][2].get("title"),
                            sha256=sha256(text.encode()).hexdigest(), excerpt=text[start:start+1800])
    for uid, aid, indexed in rows:
        if aid not in articles:
            units = article_file(kg, aid, "content.json")["content"]
            positions = {u["content_id"]: i for i, u in enumerate(units)}
            if len(positions) != len(units):
                raise ValueError(f"Duplicate content identifier in {aid}")
            articles[aid] = (units, positions, article_file(kg, aid, "meta.json"))
        units, positions, _ = articles[aid]
        pos = positions.get(uid)
        if pos is None or units[pos]["text"] != indexed:
            raise ValueError(f"Passage index differs from KG at {uid}. Rebuild the index.")
        add(units[pos], aid, "match")
        for offset in (-1, 1):
            if 0 <= pos + offset < len(units):
                adjacent.append((units[pos + offset], aid))
    primary = len(results)
    for unit, aid in adjacent:
        if len(results) >= primary + min(limit, 4):
            break
        add(unit, aid, "adjacent")
    return results



def linked_points(kg, sources, terms):
    """Return bounded single-Point context only when it cites a retrieved original."""
    matches = [s for s in sources.values() if s["role"] == "match"]
    articles = list(dict.fromkeys(s["article"] for s in matches))[:2]
    hints = []
    tokens, _ = query_plans(terms)
    for aid in articles:
        if not (kg / "Article" / aid / "relations.json").is_file():
            continue
        rows = article_file(kg, aid, "relations.json").get("points", [])
        def relevance(row):
            brief = (row.get("point_brief") or "").casefold()
            return sum(t.casefold() in brief for t in tokens)
        for row in sorted(rows, key=relevance, reverse=True)[:6]:
            pid = row["point_id"]
            if not re.fullmatch(r"P[0-9]+", pid):
                raise ValueError("Invalid linked Point ID")
            path = (kg / "Point" / pid / "point.json").resolve()
            path.relative_to(kg.resolve())
            if not path.is_file():
                continue
            point = json.loads(path.read_text(encoding="utf-8-sig"))
            if (point.get("point_id"), point.get("article_id")) != (pid, aid):
                raise ValueError(f"Point ownership mismatch for {pid}")
            ids = [uid for uid in point.get("evidence_content_ids", [])
                   if uid in sources and sources[uid]["article"] == aid]
            if ids:
                fields = ("linkage_id", "active_entity_name", "biological_polarity", "passive_entity_name")
                edges = [{k:e.get(k) for k in fields} for e in (point.get("linkages") or [])[:2]]
                hints.append(dict(point_id=pid, article=aid, original_ids=ids,
                                  summary=(point.get("point_text") or "")[:600], links=edges))
                if len(hints) == 4:
                    return hints
    return hints

