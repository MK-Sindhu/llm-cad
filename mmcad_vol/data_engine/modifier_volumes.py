"""Volumes of fillets and chamfers (edge modifiers) by defeaturing.

A round on a convex edge removed material (defeaturing restores the sharp edge, volume grows): sign 'removed',
e.g. the negative torus of a round on a circular edge. A fillet in a concave corner added material: sign 'added'.
Instances: one per Quiddity fillet chain (tangent-continuous fillet faces, e.g. a circular round split at a seam),
remaining fillets / blends one per record, chamfers one per record. Fillets already inside a hole/pocket instance
(mouth chamfers, corner blends) are skipped here: they belong to that feature's volume.

  dV = vol(defeatured) - vol(original);  sign = removed if dV > 0, added if dV < 0
Checks: defeatured + valid + changed; sign agrees with Quiddity's 'side' (convex -> removed, concave -> added);
fillets: |dV| within 25% of the constant-radius 90-degree estimate  r^2 (1 - pi/4) L, with L = area / (pi r / 2)
(i.e. 0.1366 x face area x r);  chamfers: |dV| within 25% of leg1 * leg2 / 2 * L, L = area / hypot(leg1, leg2).
The estimates assume 90-degree corners; other angles fail the check and are reported, not dropped.

Usage: python data_engine/modifier_volumes.py --step data/dev_step --quiddity out/quiddity/json \
       --out out/modifier_volumes [--jobs 16] [--uids ...]
"""
import argparse, csv, json, math, os, signal, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard import cap, guarded
from removal_volumes import load
from records import resolve, record_faces
from feature_volumes import defeature, vol, Timeout, _alarm

from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Torus, GeomAbs_Cylinder
import numpy as np
from removal_volumes import face_nodes

SP_AREA = 1 - math.pi / 4          # spandrel (square minus quarter disc) area / r^2
SP_C = math.sqrt(2) * (1 - (10 - 3 * math.pi) / (12 - 3 * math.pi))   # spandrel centroid distance from tube centre / r
ARC_C = 2 * math.sqrt(2) / math.pi                                     # quarter-arc centroid distance from tube centre / r


def angle_span(ang):
    a = np.sort(np.mod(ang, 2 * math.pi))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
    return 2 * math.pi - gaps.max()


def cylinder_estimate(face):
    """Round on a straight edge of any angle: face = cylinder patch turning through theta.
    spandrel area r^2 (tan(theta/2) - theta/2), length = area / (r theta)."""
    s = BRepAdaptor_Surface(face)
    if s.GetType() != GeomAbs_Cylinder:
        return None
    c = s.Cylinder(); rr = c.Radius(); ax = c.Axis()
    o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
    a = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
    n = face_nodes(face)
    if len(n) < 3:
        return None
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    q = n - o
    th = angle_span(np.arctan2(q @ v, q @ u))
    if not 1e-3 < th < math.pi - 1e-3:
        return None
    g = GProp_GProps(); BRepGProp.SurfaceProperties_s(face, g); A = g.Mass()
    return A / (rr * th) * rr ** 2 * (math.tan(th / 2) - th / 2)


def torus_estimate(face):
    """Pappus: expected spandrel volume for a 90-degree round whose face is a torus patch; None if not a torus."""
    s = BRepAdaptor_Surface(face)
    if s.GetType() != GeomAbs_Torus:
        return None
    t = s.Torus(); R, rr = t.MajorRadius(), t.MinorRadius()
    ax = t.Axis(); o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
    a = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
    n = face_nodes(face)
    if len(n) < 3:
        return None
    z = (n - o) @ a; rho = np.linalg.norm((n - o) - np.outer(z, a), axis=1)
    d = np.stack([rho - R, z], 1); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    nhat = d.mean(0); nhat /= max(np.linalg.norm(nhat), 1e-12)          # towards the sharp corner, in the meridian plane
    g = GProp_GProps(); BRepGProp.SurfaceProperties_s(face, g); A = g.Mass()
    phi = A / ((math.pi * rr / 2) * (R + ARC_C * rr * nhat[0]))           # swept angle
    return SP_AREA * rr ** 2 * phi * (R + SP_C * rr * nhat[0])


def area(faces, ids):
    tot = 0.0
    for f in ids:
        g = GProp_GProps(); BRepGProp.SurfaceProperties_s(TopoDS.Face(faces.FindKey(f + 1)), g); tot += g.Mass()
    return tot


def modifier_instances(doc):
    """[(id, cls, faces, params)] : fillet chains, loose fillets/blends, chamfers; minus faces owned by features."""
    insts, _ = resolve(doc)
    owned = set().union(*[i["faces"] for i in insts if i["sign"] in ("removed", "added")]) if insts else set()
    recs = {r["id"]: r for r in doc["records"]}
    out, used = [], set()
    for r in doc["records"]:
        if r["family"] == "fillet_chains":
            ids = [x if isinstance(x, str) else f"fillets/{x}" for x in (r["parameters"].get("fillets") or [])]
            mem = [recs[x] for x in ids if x in recs]
            f = set().union(*[record_faces(m) for m in mem]) if mem else set(r["parameters"].get("faces") or [])
            f -= owned
            if f:
                p = dict(radius=r["parameters"].get("radius"), side=r["parameters"].get("side"),
                         turned=any((m["parameters"] or {}).get("turned") for m in mem), members=[m["id"] for m in mem])
                out.append((r["id"], "fillet", f, p)); used |= {m["id"] for m in mem}
    for r in doc["records"]:
        if r["family"] in ("fillets", "blends") and r["id"] not in used:
            f = record_faces(r) - owned
            if f:
                p = r["parameters"] or {}
                out.append((r["id"], "fillet", f, dict(radius=p.get("radius"), side=p.get("side"), turned=bool(p.get("turned")))))
        elif r["family"] == "chamfers":
            f = record_faces(r) - owned
            if f:
                p = r["parameters"] or {}
                out.append((r["id"], "chamfer", f, dict(leg1=p.get("leg1"), leg2=p.get("leg2"), side=p.get("side"))))
    return out


def run_one(args):
    uid, step, qjson, out, timeout = args
    res = dict(uid=uid, modifiers=0, ok=0, error="")
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    try:
        doc = json.load(open(qjson))["document"]
        mods = modifier_instances(doc)
        res["modifiers"] = len(mods)
        if not mods:
            return res
        shape, faces, solids, diag = load(step)
        V0 = vol(shape)
        rows = []
        for rid, cls, f, p in mods:
            chk, rec = {}, dict(record=rid, cls=cls, faces=sorted(int(x) for x in f), params=p)
            D, valid = defeature(shape, faces, f)
            chk["defeatured"] = D is not None
            if D is not None:
                dv = vol(D) - V0
                A = area(faces, f)
                rec.update(dV_mm3=float(dv), volume_mm3=float(abs(dv)), sign="removed" if dv > 0 else "added", area_mm2=float(A))
                chk["valid"] = bool(valid)
                chk["changed"] = abs(dv) > 1e-7 * max(V0, 1)
                side = (p.get("side") or "").lower()
                if side in ("convex", "concave"):
                    chk["sign_matches_side"] = (dv > 0) == (side == "convex")
                if cls == "fillet" and isinstance(p.get("radius"), (int, float)) and p["radius"] > 0:
                    fl = [TopoDS.Face(faces.FindKey(x + 1)) for x in f]
                    each = [torus_estimate(x) if torus_estimate(x) is not None else cylinder_estimate(x) for x in fl]
                    if all(t is not None for t in each):
                        est = float(sum(each)); rec["estimate"] = "per_face (torus: Pappus, cylinder: any angle)"
                    else:
                        est = 2 / math.pi * (1 - math.pi / 4) * A * p["radius"]; rec["estimate"] = "straight_edge"
                    rec["estimate_mm3"] = float(est)
                    chk["matches_estimate"] = abs(abs(dv) - est) <= 0.25 * est
                if cls == "chamfer" and all(isinstance(p.get(k), (int, float)) and p[k] > 0 for k in ("leg1", "leg2")):
                    est = p["leg1"] * p["leg2"] / 2 * A / math.hypot(p["leg1"], p["leg2"])
                    rec["estimate_mm3"] = float(est)
                    chk["matches_estimate"] = abs(abs(dv) - est) <= 0.25 * est
            rec["checks"] = {k: bool(v) for k, v in chk.items()}
            rec["status"] = "ok" if all(rec["checks"].values()) else "fail"
            res["ok"] += rec["status"] == "ok"
            rows.append(rec)
        signal.alarm(0); _p = os.path.join(out, f"{uid}.json")
        with open(_p + ".tmp", "w") as _fh:
            json.dump(dict(uid=uid, volume_mm3=float(V0), modifiers=rows), _fh)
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
    ap.add_argument("--step", default="data/step")
    ap.add_argument("--quiddity", default="out/quiddity/json")
    ap.add_argument("--out", default="out/modifier_volumes")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--uids", nargs="*")
    ap.add_argument("--uid-file", help="one uid per line")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    uids = a.uids or ([l.strip() for l in open(a.uid_file) if l.strip()] if a.uid_file else
                      sorted(f[:-5] for f in os.listdir(a.quiddity) if f.endswith(".json")))
    summ = os.path.join(a.out, "summary.csv")
    done = {r["uid"] for r in csv.DictReader(open(summ))} if os.path.exists(summ) and not a.uids else set()
    todo = [(u, os.path.join(a.step, f"{u}.step"), os.path.join(a.quiddity, f"{u}.json"), a.out, a.timeout)
            for u in uids if u not in done]
    print(f"{len(uids)} models, {len(done)} done, {len(todo)} to run", flush=True)
    new = a.uids or not os.path.exists(summ)
    with Pool(a.jobs, maxtasksperchild=50, initializer=cap) as p, open(summ, "w" if a.uids else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "modifiers", "ok", "error"])
        if new:
            w.writeheader()
        for i, r in enumerate(guarded(p, run_one, todo, a.timeout + 300), 1):
            w.writerow(r); f.flush()
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
