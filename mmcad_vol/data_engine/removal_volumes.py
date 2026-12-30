"""Removed volumes of holes, built from the B-rep faces (not from Quiddity's parameters), with checks.

For each Quiddity `holes` record, all faces it lists (bore, counterbore, countersink, spotface, outer/far steps, mouth
chamfers) are read from the STEP file with OpenCascade. Every cylindrical or conical face must share the hole axis; it
contributes a frustum (solid of revolution) over its exact extent along the axis. The hole's removed volume is the union
of these coaxial frustums = a radius profile r(t) along the axis (max over frustums at each t).

Checks per hole (all must pass for status "ok"):
  faces_found     every listed face exists and is a cylinder or cone (planar floors/annuli are allowed and skipped)
  coaxial         each cylinder/cone axis is parallel to the hole axis and its axis line within tol of it
  radius_param    the bore's measured radius matches Quiddity's diameter/2 (rel. 1e-3)
  empty_inside    >= 99% of points sampled inside the volume (shrunk by 2%) are outside all solids
  walled          >= 50% of points sampled just outside the bore wall are inside material (it is a hole, not air)

Usage: python data_engine/removal_volumes.py --step data/dev_step --quiddity out/quiddity/json --out out/volumes [--jobs 30]
Writes <out>/<uid>.json (one entry per hole: profile, volume, checks) and <out>/summary.csv.
"""
import argparse, csv, glob, json, math, os, signal, sys, traceback
from multiprocessing import Pool
from guard import cap, guarded
import numpy as np

from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_IN, TopAbs_ON
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Plane
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.gp import gp_Pnt

RNG = np.random.default_rng(0)


def load(path):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        raise IOError("STEP read failed")
    r.TransferRoots()
    shape = r.OneShape()
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)          # same ordering rule FreeCAD's shape.Faces uses
    solids = []
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        solids.append(TopoDS.Solid(ex.Current())); ex.Next()
    box = Bnd_Box(); BRepBndLib.Add_s(shape, box)
    lo, hi = box.CornerMin(), box.CornerMax()
    diag = math.dist((lo.X(), lo.Y(), lo.Z()), (hi.X(), hi.Y(), hi.Z()))
    BRepMesh_IncrementalMesh(shape, diag * 1e-3, False, 0.2, True)
    return shape, faces, solids, diag


def bbox(shape):
    box = Bnd_Box(); BRepBndLib.Add_s(shape, box)
    lo, hi = box.CornerMin(), box.CornerMax()
    return [[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]]


def face_nodes(face):
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3))
    tr = loc.Transformation()
    pts = []
    for i in range(1, tri.NbNodes() + 1):
        p = tri.Node(i).Transformed(tr); pts.append((p.X(), p.Y(), p.Z()))
    return np.array(pts)


def surf_info(face):
    s = BRepAdaptor_Surface(face)
    t = s.GetType()
    if t == GeomAbs_Cylinder:
        ax = s.Cylinder().Axis()
        return "cyl", ax.Direction(), ax.Location(), s.Cylinder().Radius()
    if t == GeomAbs_Cone:
        ax = s.Cone().Axis()
        return "cone", ax.Direction(), ax.Location(), None
    if t == GeomAbs_Plane:
        return "plane", None, None, None
    return "other", None, None, None


def in_material(solids, pts, tol):
    out = np.zeros(len(pts), bool)
    for s in solids:
        c = BRepClass3d_SolidClassifier(s)
        for i, p in enumerate(pts):
            if out[i]:
                continue
            c.Perform(gp_Pnt(*map(float, p)), tol)
            out[i] = c.State() in (TopAbs_IN, TopAbs_ON)
    return out


def hole_faces(q):
    ids = list(q.get("bore_faces") or [])
    for k in ("cbore", "csink", "spotface"):
        if q.get(k):
            ids += q[k].get("faces", [])
    for k in ("outer_steps", "far_steps", "mouth_chamfers"):
        for s in q.get(k) or []:
            ids += s.get("faces", [])
    return ids


def build_hole(rec, faces, solids, diag):
    q = rec["parameters"]
    a = np.array(q["axis"], float); a /= np.linalg.norm(a)
    o = np.array(q["location"], float)
    tol = max(diag * 1e-4, 1e-3)
    chk, frus = {}, []
    ids = hole_faces(q)
    chk["faces_found"] = all(0 <= i < faces.Extent() for i in ids) and len(ids) > 0
    if not chk["faces_found"]:
        return None, chk
    coax, bore_r = True, None
    for i in ids:
        f = TopoDS.Face(faces.FindKey(i + 1))
        kind, d, p, r = surf_info(f)
        if kind == "plane":
            continue
        if kind not in ("cyl", "cone"):
            coax = False; continue
        dv = np.array([d.X(), d.Y(), d.Z()]); pv = np.array([p.X(), p.Y(), p.Z()])
        off = (pv - o) - np.dot(pv - o, a) * a
        if abs(abs(np.dot(dv, a)) - 1) > 1e-4 or np.linalg.norm(off) > tol * 10:
            coax = False; continue
        n = face_nodes(f)
        if len(n) == 0:
            coax = False; continue
        t = (n - o) @ a
        rad = np.linalg.norm((n - o) - np.outer(t, a), axis=1)
        t0, t1 = t.min(), t.max()
        if kind == "cyl":
            frus.append((t0, t1, r, r))
            if i in (q.get("bore_faces") or []):
                bore_r = r
        else:  # cone: radius at each end from the nodes nearest that end
            e = max((t1 - t0) * 0.02, tol)
            frus.append((t0, t1, float(rad[t <= t0 + e].mean()), float(rad[t >= t1 - e].mean())))
    chk["coaxial"] = coax and len(frus) > 0
    chk["radius_param"] = bore_r is not None and abs(bore_r - q["diameter"] / 2) <= 1e-3 * max(q["diameter"], 1)
    if not frus:
        return None, chk

    ts = np.unique(np.concatenate([[f[0], f[1]] for f in frus]))
    def radius(t):
        best = 0.0
        for t0, t1, r0, r1 in frus:
            if t0 - 1e-9 <= t <= t1 + 1e-9:
                best = max(best, r0 + (r1 - r0) * (t - t0) / max(t1 - t0, 1e-12))
        return best
    # profile on a fine grid (exact at frustum ends), volume by trapezoid on r^2
    grid = np.unique(np.concatenate([ts, np.linspace(ts[0], ts[-1], 200)]))
    prof = np.array([radius(t) for t in grid])
    vol = float(np.trapezoid(math.pi * prof ** 2, grid))

    # sampling frame
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    def sample(n, scale, use_wall):
        tt = RNG.uniform(grid[0], grid[-1], n)
        rr = np.array([radius(t) for t in tt])
        ok = rr > 0
        tt, rr = tt[ok], rr[ok]
        th = RNG.uniform(0, 2 * math.pi, len(tt))
        rad = rr * (scale if use_wall else np.sqrt(RNG.uniform(0, 1, len(tt))) * scale)
        return o + np.outer(tt, a) + np.outer(rad * np.cos(th), u) + np.outer(rad * np.sin(th), v)
    span = grid[-1] - grid[0]
    inner = sample(200, 0.98, False)
    inner = inner[((inner - o) @ a > grid[0] + 0.02 * span) & ((inner - o) @ a < grid[-1] - 0.02 * span)]
    chk["empty_inside"] = bool(len(inner)) and float((~in_material(solids, inner, tol)).mean()) >= 0.99
    wall = sample(100, 1.0, True)
    wall = o + (wall - o) + 0  # points on the profile wall
    radial = (wall - o) - np.outer((wall - o) @ a, a)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    probe = wall + radial * max(0.05 * (q["diameter"] / 2), 2 * tol)
    chk["walled"] = float(in_material(solids, probe, tol).mean()) >= 0.5
    # is each end open? probe a disc just beyond the end (at half its radius): mostly air -> open.
    # Through hole = open at both ends; Quiddity's "bottom" field misses this for holes in thin walls.
    ends_open = []
    for t_end, sgn in ((grid[0], -1), (grid[-1], 1)):
        r_end = max(radius(t_end), 1e-6)
        th = np.linspace(0, 2 * math.pi, 8, endpoint=False)
        pts = [o + (t_end + sgn * max(0.05 * r_end, 2 * tol)) * a]
        pts += [o + (t_end + sgn * max(0.05 * r_end, 2 * tol)) * a + 0.5 * r_end * (math.cos(x) * u + math.sin(x) * v) for x in th]
        ends_open.append(bool(float((~in_material(solids, np.array(pts), tol)).mean()) >= 0.75))
    vol_rec = dict(record=rec["id"], family="holes", sign="removed", axis=a.tolist(), origin=o.tolist(),
                   frustums=[list(map(float, f)) for f in frus], t_range=[float(grid[0]), float(grid[-1])],
                   volume_mm3=vol, max_radius=float(prof.max()), ends_open=ends_open, through=all(ends_open))
    return vol_rec, chk


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def run_one(args):
    uid, step, qjson, out, timeout = args
    res = dict(uid=uid, holes=0, ok=0, error="")
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(timeout))
    try:
        doc = json.load(open(qjson))["document"]
        holes = [r for r in doc["records"] if r["family"] == "holes"]
        res["holes"] = len(holes)
        if not holes:
            return res
        shape, faces, solids, diag = load(step)
        if len(doc.get("face_accounting") or []) != faces.Extent():
            res["error"] = f"face count {len(doc.get('face_accounting') or [])} (quiddity) vs {faces.Extent()} (OCP)"
        vols = []
        for r in holes:
            try:
                v, chk = build_hole(r, faces, solids, diag)
            except Exception as e:
                v, chk = None, {"exception": f"{type(e).__name__}: {e}"[:200]}
            ok = v is not None and all(chk.values())
            res["ok"] += ok
            vols.append(dict(volume=v, checks=chk, status="ok" if ok else "fail", record=r["id"]))
        signal.alarm(0); _p = os.path.join(out, f"{uid}.json")
        with open(_p + ".tmp", "w") as _fh:
            json.dump(dict(uid=uid, diag=diag, n_faces=faces.Extent(), bbox=bbox(shape), holes=vols), _fh)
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
    ap.add_argument("--out", default="out/volumes")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--uids", nargs="*")
    ap.add_argument("--timeout", type=float, default=180, help="seconds per model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    uids = a.uids or sorted(os.path.splitext(f)[0] for f in os.listdir(a.quiddity) if f.endswith(".json"))
    summ = os.path.join(a.out, "summary.csv")
    done = set()
    if os.path.exists(summ) and not a.uids:      # resume: skip models already in the summary
        done = {r["uid"] for r in csv.DictReader(open(summ))}
    todo = [(u, os.path.join(a.step, f"{u}.step"), os.path.join(a.quiddity, f"{u}.json"), a.out, a.timeout)
            for u in uids if u not in done]
    print(f"{len(uids)} models, {len(done)} done, {len(todo)} to run", flush=True)
    new = not os.path.exists(summ) or a.uids
    with Pool(a.jobs, maxtasksperchild=50, initializer=cap) as p, open(summ, "w" if a.uids else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "holes", "ok", "error"])
        if new:
            w.writeheader()
        for i, r in enumerate(guarded(p, run_one, todo, a.timeout + 300), 1):
            w.writerow(r); f.flush()
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
