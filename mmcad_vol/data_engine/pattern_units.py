"""Single units of rotational patterns (gear / sprocket teeth, lobes, spokes) as volumes with their B-rep faces.

Input: Quiddity circular_face_patterns records (faces, axis, origin, count n, pitch).
1. Radial band: r_root..r_tip = min..max distance of the pattern faces' mesh nodes from the axis; axial band likewise.
2. Phase: sample a ring at r_mid = (r_root + r_tip)/2 over one pitch at several heights; material = unit, air = gap.
   Sector boundaries go to the middle of the longest air run, so each sector holds one whole unit (external or
   internal teeth alike). No air run -> the pattern is not separable into units (status 'no_gap').
3. Unit j = solid  AND  annular sector [phi0 + j p, phi0 + (j+1) p] x [r_root, r_tip] x axial band (OpenCascade
   BRepAlgoAPI_Common with a revolved rectangle); pattern faces go to the sector holding their area centroid.
Checks: n sectors each get len(faces)/n faces; unit volumes equal within 1% (rotational copies); units > 0;
caption count ("with 24 teeth") equals n when the caption gives one (reported separately, not a check).

Usage: python data_engine/pattern_units.py --uids 84 100009 1180 1176 [--out out/pattern_units]
       python data_engine/pattern_units.py --uid-file <list> --jobs 16
"""
import argparse, csv, json, math, os, re, signal, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard import cap, guarded
from removal_volumes import load, face_nodes, in_material
from feature_volumes import vol, Timeout, _alarm

from OCP.gp import gp_Pnt, gp_Dir, gp_Ax1, gp_Vec
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TopoDS import TopoDS

NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
COUNT_RE = re.compile(r"\b(\d+|" + "|".join(NUM) + r")[\s-]+(?:\w+[\s-]+){0,2}?(teeth|tooth|lobes?|spokes?|splines?|blades?|fins?|ribs?|arms?|vanes?|slots?)\b")


def caption_count(text):
    m = COUNT_RE.search((text or "").lower())
    if not m:
        return None, None
    c = m.group(1)
    return (int(c) if c.isdigit() else NUM[c]), m.group(2)


def frame(a):
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def sector_solid(o, a, u, v, phi0, pitch, r0, r1, z0, z1):
    """Annular sector: rectangle [r0, r1] x [z0, z1] in the half-plane at angle phi0, revolved by pitch."""
    d = math.cos(phi0) * u + math.sin(phi0) * v
    P = lambda r, z: gp_Pnt(*(o + r * d + z * a))
    poly = BRepBuilderAPI_MakePolygon(P(r0, z0), P(r1, z0), P(r1, z1), P(r0, z1), True)
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(*o), gp_Dir(*a)), pitch).Shape()


def units(rec, shape, faces, solids, diag, n=None):
    p = rec["parameters"]; ids = rec.get("faces") or rec.get("constituent_faces") or []
    n = int(n or p.get("count") or 0)
    a = np.array(p["axis_direction"], float); a /= np.linalg.norm(a); o = np.array(p["axis_origin"], float)
    u, v = frame(a); pitch = 2 * math.pi / n
    tol = max(diag * 1e-4, 1e-3)
    out = dict(record=rec["id"], count=n, pitch_deg=math.degrees(pitch), n_faces=len(ids), checks={})
    nodes, cents = [], []
    for f in ids:
        F = TopoDS.Face(faces.FindKey(f + 1))
        nd = face_nodes(F); nodes.append(nd)
        g = GProp_GProps(); BRepGProp.SurfaceProperties_s(F, g); c = g.CentreOfMass(); cents.append([c.X(), c.Y(), c.Z()])
    P = np.concatenate([x for x in nodes if len(x)]); q = P - o
    z = q @ a; rad = np.linalg.norm(q - np.outer(z, a), axis=1)
    r0, r1, z0, z1 = rad.min(), rad.max(), z.min(), z.max()
    out.update(r_root=float(r0), r_tip=float(r1), z_band=[float(z0), float(z1)])
    if r1 - r0 < 10 * tol or z1 - z0 < 10 * tol:
        out["status"] = "flat_band"; return out
    # phase from a material ring at mid radius
    rm, K = 0.5 * (r0 + r1), 180
    ang = np.linspace(0, pitch, K, endpoint=False)
    mat = np.zeros(K, bool)
    for zz in np.linspace(z0, z1, 5)[1:-1]:
        pts = o + zz * a + rm * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v))
        mat |= in_material(solids, pts, tol)
    if mat.all() or not mat.any():
        out["status"] = "no_gap" if mat.all() else "no_material"; return out
    # longest circular run of air
    air = ~mat; best, start = 0, 0
    for s0 in range(K):
        if air[s0] and not air[s0 - 1]:
            L = 0
            while air[(s0 + L) % K] and L < K: L += 1
            if L > best: best, start = L, s0
    phi0 = float(ang[0] + (start + best / 2) * (pitch / K))
    # faces -> sectors
    C = np.array(cents) - o
    th = np.mod(np.arctan2(C @ v, C @ u) - phi0, 2 * math.pi)
    sec = np.floor(th / pitch).astype(int) % n
    per = np.bincount(sec, minlength=n)
    out["checks"]["faces_per_unit_equal"] = bool(len(ids) % n == 0 and (per == len(ids) // n).all())
    vols, rows = [], []
    for j in range(n):
        S = sector_solid(o, a, u, v, phi0 + j * pitch, pitch, r0 - tol, r1 + tol, z0 - tol, z1 + tol)
        cm = BRepAlgoAPI_Common(shape, S); cm.Build()
        V = vol(cm.Shape()) if cm.IsDone() else float("nan")
        vols.append(V)
        rows.append(dict(unit=j, faces=sorted(int(ids[k]) for k in np.where(sec == j)[0]), volume_mm3=float(V),
                         phi_deg=[math.degrees(phi0 + j * pitch), math.degrees(phi0 + (j + 1) * pitch)]))
    vols = np.array(vols)
    out["checks"]["units_positive"] = bool(np.all(vols > 0))
    out["checks"]["units_equal_1pct"] = bool(np.all(np.abs(vols - np.median(vols)) <= 0.01 * np.median(vols)))
    out.update(phase_deg=math.degrees(phi0), unit_volume_mm3=float(np.median(vols)), units=rows,
               status="ok" if all(out["checks"].values()) else "fail")
    return out


def run_one(args):
    uid, step, qjson, text, out, timeout = args
    res = dict(uid=uid, patterns=0, ok=0, error="")
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    try:
        doc = json.load(open(qjson))["document"]
        pats = [r for r in doc["records"] if r["family"] == "circular_face_patterns" and (r["parameters"].get("count") or 0) >= 3]
        res["patterns"] = len(pats)
        if not pats:
            return res
        shape, faces, solids, diag = load(step)
        cc, noun = caption_count(text)
        rows = []
        rrp = [x["parameters"].get("repeat_count") for x in doc["records"] if x["family"] == "repeating_radial_profiles"]
        for r in pats:
            # Quiddity may report a coarser symmetry (5-fold for a 25-tooth gear): also try finer counts from its
            # radial-profile records and from the caption; keep the finest count that passes every check.
            n0, nf = int(r["parameters"]["count"]), len(r.get("faces") or [])
            cands = sorted({c for c in [n0, cc, *rrp] if isinstance(c, int) and c >= n0 and c % n0 == 0 and nf % c == 0},
                           reverse=True)
            x, tried = None, []
            for c in cands:
                try:
                    y = units(r, shape, faces, solids, diag, n=c)
                except Exception as e:
                    y = dict(record=r["id"], status="error", error=f"{type(e).__name__}: {e}"[:200])
                tried.append((c, y.get("status")))
                if x is None or y.get("status") == "ok":
                    x = y
                if y.get("status") == "ok":
                    break
            x["quiddity_count"], x["tried"] = n0, tried
            x["caption_count"], x["caption_noun"] = cc, noun
            res["ok"] += x.get("status") == "ok"
            rows.append(x)
        signal.alarm(0); _p = os.path.join(out, f"{uid}.json")
        with open(_p + ".tmp", "w") as _fh:
            json.dump(dict(uid=uid, patterns=rows), _fh)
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
    ap.add_argument("--meta", default="data/mmcad_meta/mmcad_b/metadata.parquet")
    ap.add_argument("--out", default="out/pattern_units")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--uids", nargs="*")
    ap.add_argument("--uid-file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    uids = a.uids or [l.strip() for l in open(a.uid_file) if l.strip()]
    meta = pd.read_parquet(a.meta, columns=["uid", "title", "description"])
    text = dict(zip(meta.uid.astype(str), meta.title.fillna("") + ". " + meta.description.fillna("")))
    summ = os.path.join(a.out, "summary.csv")
    done = {r["uid"] for r in csv.DictReader(open(summ))} if os.path.exists(summ) and not a.uids else set()
    todo = [(u, os.path.join(a.step, f"{u}.step"), os.path.join(a.quiddity, f"{u}.json"), text.get(u, ""), a.out, a.timeout)
            for u in uids if u not in done]
    print(f"{len(uids)} models, {len(done)} done, {len(todo)} to run", flush=True)
    new = a.uids or not os.path.exists(summ)
    with Pool(a.jobs, maxtasksperchild=20, initializer=cap) as p, open(summ, "w" if a.uids else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "patterns", "ok", "error"])
        if new:
            w.writeheader()
        for i, r in enumerate(guarded(p, run_one, todo, a.timeout + 300), 1):
            w.writerow(r); f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
