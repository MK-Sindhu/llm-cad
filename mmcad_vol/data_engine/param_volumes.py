"""Feature volumes from Quiddity parameters, accepted only if the geometry confirms them.

Primitives:
  slots, pockets, channels   axis-aligned box: long axis [lo, hi], width axis w_center ± width/2, depth axis [d_lo, d_hi]
  pads                       axis-aligned box [x0,x1] × [y0,y1] × [z0,z1]
  prismatic_pockets          polygon `section` (in the two non-axis coordinates, x-y-z order) extruded `depth` along
                             `axis` from `at`; the side (+ or -) is decided by the geometry (must be air)
  bosses                     cylinder Ø`diameter`, `height` along ±`axis` from `location`; side decided by the geometry
                             (must be material; points inside the model's checked hole volumes are excluded, since
                             a boss often carries a hole)

Checks:
  removed feature: >= 95% of points sampled inside the primitive (shrunk 5%) are outside all solids  (empty)
  added feature:   >= 95% of those points are inside material                                          (solid)
  for ambiguous sides both are tried; exactly one must pass, else "ambiguous".
Corner radii are ignored (the box slightly over-covers rounded corners; the 95% threshold allows for that).

Usage: python data_engine/param_volumes.py --uids 1036 1657 ... --out out/param_test
"""
import argparse, csv, json, math, os, signal, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard import cap, guarded
from removal_volumes import load, in_material
from records import resolve

AX = {"x": 0, "y": 1, "z": 2}
RNG = np.random.default_rng(0)
N = 300


def box_points(lo, hi, shrink=0.05):
    lo, hi = np.array(lo, float), np.array(hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2 * (1 - shrink)
    return c + RNG.uniform(-1, 1, (N, 3)) * h


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def in_poly(pts, P):
    x, y = pts[:, 0], pts[:, 1]; inside = np.zeros(len(pts), bool)
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, axis=0)):
        cond = (y1 > y) != (y2 > y)
        xi = (x2 - x1) * (y - y1) / np.where(y2 - y1 == 0, 1e-12, y2 - y1) + x1
        inside ^= cond & (x < xi)
    return inside


def inside_holes(X, holes):
    """Mask of points inside any checked hole volume (coaxial frustum profile) of this model."""
    m = np.zeros(len(X), bool)
    for h in holes:
        v = h.get("volume")
        if not v or h.get("status") != "ok":
            continue
        a, o = np.array(v["axis"]), np.array(v["origin"])
        t = (X - o) @ a
        r = np.linalg.norm((X - o) - np.outer(t, a), axis=1)
        for t0, t1, r0, r1 in v["frustums"]:
            sel = (t >= t0) & (t <= t1)
            rad = r0 + (r1 - r0) * (t - t0) / max(t1 - t0, 1e-12)
            m |= sel & (r <= rad)
    return m


def primitive(fam, q):
    """Return list of candidate (description, volume, sample_points) — several when the side is ambiguous."""
    if fam in ("slots", "pockets", "channels") and all(k in q for k in ("long_axis", "lo", "hi", "d_lo", "d_hi")):
        L = AX[q["long_axis"]]
        W = AX.get(q.get("width_axis"))
        if W is None or q.get("width") is None or q.get("w_center") is None:
            return []
        D = 3 - L - W
        lo, hi = [0] * 3, [0] * 3
        lo[L], hi[L] = q["lo"], q["hi"]
        lo[W], hi[W] = q["w_center"] - q["width"] / 2, q["w_center"] + q["width"] / 2
        lo[D], hi[D] = q["d_lo"], q["d_hi"]
        v = abs(np.prod(np.array(hi) - np.array(lo)))
        return [("box", v, box_points(lo, hi), dict(lo=lo, hi=hi))]
    if fam == "pads":
        lo = [q["x0"], q["y0"], q["z0"]]; hi = [q["x1"], q["y1"], q["z1"]]
        return [("box", abs(np.prod(np.array(hi) - np.array(lo))), box_points(lo, hi), dict(lo=lo, hi=hi))]
    if fam == "prismatic_pockets":
        A = AX[q["axis"]]; U, V = [i for i in range(3) if i != A]
        P = np.array(q["section"], float)
        area = poly_area(P)
        out = []
        for s in (+1, -1):
            a0, a1 = sorted((q["at"][A], q["at"][A] + s * q["depth"]))
            pts = []
            while len(pts) < N:
                c = np.column_stack([RNG.uniform(P[:, 0].min(), P[:, 0].max(), 4 * N), RNG.uniform(P[:, 1].min(), P[:, 1].max(), 4 * N)])
                c = c[in_poly(c, P)]
                pts += list(c)
            pts = np.array(pts[:N])
            X = np.zeros((N, 3)); X[:, U], X[:, V] = pts[:, 0], pts[:, 1]
            X[:, A] = RNG.uniform(a0 + 0.05 * (a1 - a0), a1 - 0.05 * (a1 - a0), N)
            out.append((f"prism{'+' if s > 0 else '-'}", area * q["depth"], X, dict(axis=A, a0=a0, a1=a1, section=P.tolist())))
        return out
    if fam == "bosses" and q.get("diameter") and q.get("height"):
        a = np.array(q["axis"], float); a /= np.linalg.norm(a); o = np.array(q["location"], float); r = q["diameter"] / 2
        u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(a, u)
        out = []
        for s in (+1, -1):
            t = RNG.uniform(0.05, 0.95, N) * q["height"] * s
            rr = r * 0.95 * np.sqrt(RNG.uniform(0, 1, N)); th = RNG.uniform(0, 2 * math.pi, N)
            X = o + np.outer(t, a) + np.outer(rr * np.cos(th), u) + np.outer(rr * np.sin(th), w)
            out.append((f"cyl{'+' if s > 0 else '-'}", math.pi * r * r * q["height"], X,
                        dict(origin=o.tolist(), axis=(a * s).tolist(), radius=r, height=q["height"])))
        return out
    return []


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
        insts = [i for i in insts if i["sign"] in ("removed", "added") and i["family"] != "holes"]
        res["features"] = len(insts)
        if not insts:
            return res
        shape, faces, solids, diag = load(step)
        tol = max(diag * 1e-4, 1e-3)
        holes_list = list(holes.values())
        rows = []
        for i in insts:
            rec = dict(record=i["id"], family=i["family"], cls=i["cls"], sign=i["sign"])
            cands = primitive(i["family"], i["params"])
            if not cands:
                rec.update(status="no_primitive"); rows.append(rec); continue
            passed = []
            for name, v, X, geo in cands:
                if i["sign"] == "added":                 # a boss may carry a hole: hole space is not a failure
                    X = X[~inside_holes(X, holes_list)]
                    if len(X) < 30:
                        continue
                mat = in_material(solids, X, tol).mean()
                frac = mat if i["sign"] == "added" else 1 - mat
                if frac >= 0.95:
                    passed.append((name, v, geo, frac))
                rec.setdefault("tried", []).append(dict(kind=name, frac=round(float(frac), 3)))
            if len(passed) == 1:
                name, v, geo, frac = passed[0]
                rec.update(status="ok", kind=name, volume_mm3=float(v), geometry=geo)
                res["ok"] += 1
            else:
                rec.update(status="ambiguous" if passed else "fail")
            rows.append(rec)
        signal.alarm(0); _p = os.path.join(out, f"{uid}.json")
        with open(_p + ".tmp", "w") as _fh:
            json.dump(dict(uid=uid, features=rows), _fh)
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
    ap.add_argument("--out", default="out/param_volumes")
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
