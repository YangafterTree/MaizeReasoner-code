"""Bounded, directed KG path discovery with original evidence for every leg."""
from collections import deque
from contextlib import closing, contextmanager
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import tempfile

from .passages import article_file

FORMAT = "maize-qa-paths-1"
FANOUT = 24
EXPANSIONS = 96
CANDIDATES = 64
MAX_PATHS = 4


def build_path_index(kg, target):
    if target.exists():
        raise ValueError("Choose a new path index filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "index.sqlite"
        with closing(sqlite3.connect(staging)) as db, db:
            db.executescript("""
                CREATE TABLE meta(format TEXT, linkage_bytes INTEGER);
                CREATE TABLE names(name TEXT, eid TEXT, PRIMARY KEY(name,eid)) WITHOUT ROWID;
                CREATE TABLE edges(src TEXT,dst TEXT,id TEXT PRIMARY KEY,pos INTEGER,size INTEGER,hash BLOB);
            """)
            with (kg / "Entity/entity_index.jsonl").open(encoding="utf-8-sig") as entities:
                for line in entities:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    eid = row["entity_id"]
                    labels = [eid, row["entity_name"], *(row.get("aliases") or [])]
                    db.executemany("INSERT OR IGNORE INTO names VALUES(?,?)",
                                   ((s.casefold().strip(), eid) for s in labels if s and s.strip()))
            with (kg / "Linkage/linkage_index.jsonl").open("rb") as links:
                offset = 0
                for data in links:
                    if data.strip():
                        row = json.loads(data)
                        db.execute("INSERT INTO edges VALUES(?,?,?,?,?,?)",
                                   (row["active_entity_id"], row["passive_entity_id"], row["relation_id"],
                                    offset, len(data), sha256(data).digest()))
                    offset += len(data)
            db.execute("CREATE INDEX outgoing ON edges(src,dst,id)")
            db.execute("CREATE INDEX incoming ON edges(dst,src,id)")
            db.execute("INSERT INTO meta VALUES(?,?)", (FORMAT, offset))
            count = db.execute("SELECT count(*) FROM edges").fetchone()[0]
        target.hardlink_to(staging)
    return count


def entities(db, terms, specified):
    def lookup(label):
        return [row[0] for row in db.execute("SELECT eid FROM names WHERE name=? LIMIT 2",
                                              (label.casefold().strip(),))]
    if specified:
        hits = lookup(specified)
        if len(hits) != 1:
            raise ValueError(f"Unknown or ambiguous entity: {specified}. Supply its native E identifier.")
        return hits
    tokens = re.findall(r"[\w.-]+", terms)[:32]
    found = []
    for i in range(len(tokens)):
        for width in range(min(5, len(tokens)-i), 0, -1):
            label = " ".join(tokens[i:i+width]).strip("-.")
            if len(label) < 3:
                continue
            hits = lookup(label)
            if len(hits) == 1:
                if hits[0] not in found:
                    found.append(hits[0])
                break
        if len(found) == 4:
            break
    return found


def routes(db, starts, target, hops, stats):
    # From a specified terminal also walk incoming edges. Store results in native arrow order.
    queue = deque((False, [eid], []) for eid in starts if eid != target)
    if target and starts:
        queue.append((True, [target], []))
    seen = set()
    while queue and stats["expanded_prefixes"] < EXPANSIONS:
        backward, nodes, edges = queue.popleft()
        stats["expanded_prefixes"] += 1
        tail = nodes[-1]
        first, second = ("dst", "src") if backward else ("src", "dst")
        query = f"SELECT id,{second} FROM edges WHERE {first}=?"
        neighbors = list(db.execute(query + f" ORDER BY {second},id LIMIT ?", (tail, FANOUT)))
        ends = starts if backward else ([target] if target else [])
        direct = []
        for end in ends:
            direct.extend(db.execute(query + f" AND {second}=? ORDER BY id LIMIT ?", (tail, end, FANOUT)))
        for edge, neighbor in dict.fromkeys(direct + neighbors):
            if neighbor in nodes:
                continue
            path = edges + [edge]
            if len(path) >= 2 and (not ends or neighbor in ends):
                ordered = tuple(reversed(path)) if backward else tuple(path)
                if ordered not in seen:
                    seen.add(ordered)
                    stats["candidate_paths"] += 1
                    yield ordered
                    if stats["candidate_paths"] >= CANDIDATES:
                        return
            if len(path) < hops and neighbor not in ends:
                queue.append((backward, nodes+[neighbor], path))


@contextmanager
def native_legs(kg, index):
    if not index.is_file():
        raise ValueError("Missing path index. Run ask.py --build-path-index or supply --path-index.")
    links_path = kg / "Linkage/linkage_index.jsonl"
    with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro", uri=True)) as db, links_path.open("rb") as links:
        if db.execute("SELECT format,linkage_bytes FROM meta").fetchone() != (FORMAT, links_path.stat().st_size):
            raise ValueError("Incompatible path index. Rebuild it for this KG.")
        @lru_cache(maxsize=24)
        def article(aid):
            units = article_file(kg, aid, "content.json")["content"]
            return {u["content_id"]:u for u in units}, article_file(kg, aid, "meta.json")

        @lru_cache(maxsize=256)
        def witnessed(eid):
            src,dst,pos,size,checksum = db.execute("SELECT src,dst,pos,size,hash FROM edges WHERE id=?", (eid,)).fetchone()
            links.seek(pos)
            data = links.read(size)
            if sha256(data).digest() != checksum:
                raise ValueError(f"Stale linkage offset or record for {eid}; rebuild the path index")
            edge = json.loads(data)
            if (edge["relation_id"],edge["active_entity_id"],edge["passive_entity_id"]) != (eid,src,dst):
                raise ValueError(f"Linkage identity mismatch: {eid}")
            groups, all_evidence = [], {}
            for position, item in enumerate(edge.get("relation_items", []), 1):
                pid = item.get("point_id","")
                if not re.fullmatch(r"P[0-9]+",pid) or pid not in edge.get("point_ids",[]):
                    continue
                p = (kg / "Point" / pid / "point.json").resolve()
                p.relative_to(kg.resolve())
                if not p.is_file():
                    continue
                point = json.loads(p.read_bytes())
                aid = point["article_id"]
                if point.get("point_id") != pid or aid not in edge.get("article_ids",[]):
                    continue
                if not any((r.get("linkage_id"),r.get("active_entity_id"),r.get("passive_entity_id"))
                           == (eid,src,dst) for r in point.get("linkages",[])):
                    continue
                evidence = {}
                for uid in item.get("reference_content_ids",[]):
                    if uid not in point.get("evidence_content_ids",[]) or not re.fullmatch(re.escape(aid)+r"C[0-9]+",uid):
                        continue
                    units, meta = article(aid)
                    unit = units.get(uid)
                    if unit and unit.get("text","").strip():
                        text = unit["text"]
                        evidence[uid] = dict(id=uid,article=aid,role="path_evidence",source_type=unit.get("source_type"),
                                             title=meta.get("title"),doi=meta.get("doi"),sha256=sha256(text.encode()).hexdigest(),
                                             excerpt=text)
                if evidence:
                    groups.append(dict(item_id=item.get("relation_item_id") or f"{eid}:{position}",
                                       point_id=pid, article_id=aid, description=item.get("relation_description"),
                                       condition=item.get("condition"), source_ids=list(evidence)))
                    all_evidence.update(evidence)
            if not groups:
                return None
            leg = dict(linkage_id=eid, src=src, dst=dst, src_name=edge["active_entity_name"],
                       dst_name=edge["passive_entity_name"], polarity=edge["biological_polarity"],
                       evidence_groups=groups, source_ids=list(all_evidence),
                       point_ids=sorted({g["point_id"] for g in groups}),
                       article_ids=sorted({g["article_id"] for g in groups}))
            return leg, all_evidence

        yield db, witnessed


def discover(kg, index, terms, start, target, hops):
    stats = {"expanded_prefixes":0, "candidate_paths":0}
    paths, originals = [], {}
    with native_legs(kg, index) as (db, witnessed):
        starts = entities(db, terms, start)
        end = entities(db, terms, target)[0] if target else None
        pool = list(routes(db, starts, end, hops, stats))
        candidates = []
        for path in pool:
            legs, evidence = [], {}
            for eid in path:
                entry = witnessed(eid)
                if not entry:
                    break
                leg, refs = entry
                legs.append(leg)
                evidence.update(refs)
            if len(legs) == len(path):
                weakest = min(len(leg["article_ids"]) for leg in legs)
                papers = {aid for leg in legs for aid in leg["article_ids"]}
                candidates.append((legs, evidence, weakest, len(papers)))
        tails = {}
        while candidates and len(paths) < MAX_PATHS:
            def priority(entry):
                legs, _, weakest, papers = entry
                return (len(legs), -min(weakest, 8), tails.get(legs[-1]["linkage_id"], 0), -papers)
            idx = min(range(len(candidates)), key=lambda i: priority(candidates[i]))
            legs, evidence, weakest, papers = candidates.pop(idx)
            paths.append(dict(id=f"R{len(paths)+1}", legs=legs, min_articles_per_leg=weakest,
                              distinct_articles=papers))
            originals.update(evidence)
            tail = legs[-1]["linkage_id"]
            tails[tail] = tails.get(tail, 0) + 1
    return dict(starts=starts,target=end,max_hops=hops,paths=paths,**stats), originals

