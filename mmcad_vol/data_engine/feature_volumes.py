"""Volumes of removed and added features by defeaturing, with face-set completion and checks.

Quiddity's face sets for prismatic features are often partial (a slot record may list only its two side walls).
Completion uses the attributed adjacency graph (Joshi & Chang): starting from the record's faces, add neighbouring faces
across edges of the feature's own convexity, never crossing into another solid:
  removed feature (pocket, slot, step, groove, ...): grow across CONCAVE edges (walls, floor, corner blends)
  added feature   (boss, pad, rib):                  grow across CONVEX edges  (side walls, top, edge blends)
Across smooth edges only fillet/chamfer faces are added (a base fillet must not leak into the body); holes are not
completed (their face sets are complete by construction). Growth stops at edges of the other kind, which form the
feature's rim / junction with the body. A cap limits leaks:
the completed set may not exceed max(3x the seed, seed + 6) faces; otherwise completion is rejected.

Then OpenCascade's BRepAlgoAPI_Defeaturing removes the completed faces and closes the gap by extending neighbours.
  removed feature volume = vol(defeatured) - vol(original)   (> 0 expected)
  added feature volume   = vol(original) - vol(defeatured)   (> 0 expected)

Checks per feature: defeaturing changed the shape, result valid (BRepCheck), sign of dV correct, |dV| > 0; for holes the
volume must agree with removal_volumes.py (independent method) within 1%.

Usage: python data_engine/feature_volumes.py --step data/dev_step --quiddity out/quiddity/json --holes out/volumes \
       --out out/feature_volumes [--jobs 30] [--uids ...]
"""
import argparse, csv, collections, json, math, os, signal, sys
from multiprocessing import Pool
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard import cap, guarded
from removal_volumes import load, face_nodes
from records import resolve

from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.TopAbs import TopAbs_REVERSED


def vol(s):
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g); return g.Mass()


def face_mesh(faces):
    """One triangle mesh of all faces with a triangle -> B-rep face index map (0-based)."""
    V, F, fid, off = [], [], [], 0
    for i in range(1, faces.Extent() + 1):
        f = TopoDS.Face(faces.FindKey(i))
        loc = TopLoc_Location(); tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        pts = [tri.Node(k).Transformed(tr) for k in range(1, tri.NbNodes() + 1)]
        V += [(p.X(), p.Y(), p.Z()) for p in pts]
        rev = f.Orientation() == TopAbs_REVERSED
        for k in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(k).Get()
            F.append((off + a - 1, off + c - 1, off + b - 1) if rev else (off + a - 1, off + b - 1, off + c - 1))
            fid.append(i - 1)
        off += len(pts)
    m = trimesh.Trimesh(np.array(V), np.array(F), process=False)
    m.merge_vertices()
    return m, np.array(fid)


def face_graph(m, fid):
    """{(a,b): 'convex'|'concave'|'smooth'} between B-rep faces, by majority over shared mesh edges."""
    adj, ang, cvx = m.face_adjacency, np.degrees(m.face_adjacency_angles), m.face_adjacency_convex
    a, b = fid[adj[:, 0]], fid[adj[:, 1]]
    sel = a != b
    votes = collections.defaultdict(list)
    for x, y, t, c in zip(a[sel], b[sel], ang[sel], cvx[sel]):
        votes[(min(x, y), max(x, y))].append((t, c))
    g = {}
    for k, v in votes.items():
        t = np.median([p[0] for p in v])
        g[k] = "smooth" if t < 5 else ("convex" if np.mean([p[1] for p in v]) > 0.5 else "concave")
    return g


def complete(seed, sign, graph, nb, blends):
    """Grow across the feature's own edge type; across smooth edges only into blend faces (fillets/chamfers), and
    from a blend face continue only across the feature's own edge type (so a base fillet can't leak into the body)."""
    want = "concave" if sign == "removed" else "convex"
    out, stack = set(seed), list(seed)
    while stack:
        u = stack.pop()
        for v in nb[u]:
            if v in out:
                continue
            e = graph[(min(u, v), max(u, v))]
            if e == want or (e == "smooth" and v in blends and u not in blends):
                out.add(v); stack.append(v)
    cap = max(3 * len(seed), len(seed) + 6)
    return out if len(out) <= cap else None


def defeature(shape, faces, ids):
    d = BRepAlgoAPI_Defeaturing(); d.SetShape(shape); d.SetRunParallel(False)
    for f in ids:
        d.AddFaceToRemove(TopoDS.Face(faces.FindKey(f + 1)))
    d.Build()
    if not d.IsDone():
        return None, False
    D = d.Shape()
    return D, BRepCheck_Analyzer(D).IsValid()


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def run_one(args):
    uid, step, qjson, hjson, out, timeout = args
    res = dict(uid=uid, features=0, ok=0, error="")
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    try:
        doc = json.load(open(qjson))["document"]
        holes = {h["record"]: h for h in json.load(open(hjson))["holes"]} if os.path.exists(hjson) else {}
        insts, _ = resolve(doc, {k: h["checks"] for k, h in holes.items()})
        insts = [i for i in insts if i["sign"] in ("removed", "added")]
        res["features"] = len(insts)
        if not insts:
            return res
        shape, faces, solids, diag = load(step)
        V0 = vol(shape)
        m, fid = face_mesh(faces)
        graph = face_graph(m, fid)
        blends = set()
        for r in doc["records"]:
            if r["family"] in ("fillets", "blends", "chamfers", "internal_bevels"):
                blends |= set(r.get("faces") or r.get("constituent_faces") or (r.get("parameters") or {}).get("faces") or [])
        nb = collections.defaultdict(set)
        for x, y in graph:
            nb[x].add(y); nb[y].add(x)
        rows = []
        for i in insts:
            chk, rec = {}, dict(record=i["id"], cls=i["cls"], sign=i["sign"], seed=sorted(i["faces"]))
            if i["family"] == "holes":          # hole face sets are complete by construction (bore, cbore, csink, ...)
                full = set(i["faces"])
            else:
                full = complete(i["faces"], i["sign"], graph, nb, blends)
            chk["completion"] = full is not None
            ids = full if full is not None else i["faces"]
            rec["faces"] = sorted(int(x) for x in ids)
            D, valid = defeature(shape, faces, ids)
            chk["defeatured"] = D is not None
            if D is not None:
                dv = vol(D) - V0
                v = dv if i["sign"] == "removed" else -dv
                rec["volume_mm3"] = float(v)
                chk["valid"] = valid
                chk["changed"] = abs(dv) > 1e-6 * max(V0, 1)
                chk["sign"] = v > 0
                h = (holes.get(i["id"]) or {}).get("volume")
                if h:
                    rec["hole_ref_mm3"] = float(h["volume_mm3"])
                    chk["agrees_with_hole_method"] = abs(v - h["volume_mm3"]) <= 0.01 * h["volume_mm3"]
            rec["checks"] = {k: bool(v) for k, v in chk.items()}
            rec["status"] = "ok" if all(rec["checks"].values()) else "fail"
            res["ok"] += rec["status"] == "ok"
            rows.append(rec)
        signal.alarm(0); _p = os.path.join(out, f"{uid}.json")
        with open(_p + ".tmp", "w") as _fh:
            json.dump(dict(uid=uid, volume_mm3=float(V0), features=rows), _fh)
        os.replace(_p + ".tmp", _p)
    except Timeout:
        signal.alarm(0); res["error"] = f"timeout > {timeout} s"
    except Exception as e:
        signal.alarm(0); res["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        signal.alarm(0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="data/dev_step")
    ap.add_argument("--quiddity", default="out/quiddity/json")
    ap.add_argument("--holes", default="out/volumes")
    ap.add_argument("--out", default="out/feature_volumes")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--uids", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    uids = a.uids or sorted(f[:-5] for f in os.listdir(a.quiddity) if f.endswith(".json"))
    summ = os.path.join(a.out, "summary.csv")
    done = {r["uid"] for r in csv.DictReader(open(summ))} if os.path.exists(summ) and not a.uids else set()
    todo = [(u, os.path.join(a.step, f"{u}.step"), os.path.join(a.quiddity, f"{u}.json"),
             os.path.join(a.holes, f"{u}.json"), a.out, a.timeout) for u in uids if u not in done]
    print(f"{len(uids)} models, {len(done)} done, {len(todo)} to run", flush=True)
    new = a.uids or not os.path.exists(summ)
    with Pool(a.jobs, maxtasksperchild=50, initializer=cap) as p, open(summ, "w" if a.uids else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "features", "ok", "error"])
        if new:
            w.writeheader()
        for k, r in enumerate(guarded(p, run_one, todo, a.timeout + 300), 1):
            w.writerow(r); f.flush()
            if k % 250 == 0:
                print(f"  {k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
