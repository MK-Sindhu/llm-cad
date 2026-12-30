"""Export engine segmentations of MM-CAD models to the shared viewer (docs/Jyothish/viewer, model browser index.html).

Per model a manifest entry 'mmcad_<uid>_seg' with three views (added to the manifest's view list once):
  seg_units    pattern units (gear teeth ...): one colour per unit, everything else light grey
  seg_features volumetric features: pattern units, holes / pockets / slots / bosses ... (records.resolve),
               fillets and chamfers (modifier_volumes): one colour per instance; base body light grey
  gt_brepface  one colour per B-rep face
Geometry: OpenCascade tessellation of the STEP (mm), one vertex triple per triangle so colours stay per face.

Usage: python tools/export_viewer.py --uids 84 100009 1176
"""
import argparse, colorsys, json, os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data_engine"))
from removal_volumes import load
from feature_volumes import face_mesh
from records import resolve
from pattern_units import units
from modifier_volumes import modifier_instances

GREY = np.array([205, 205, 210], np.uint8)
VIEWS = [("seg_units", "Seg: pattern units (teeth)"), ("seg_features", "Seg: volumetric features")]


def palette(n, seed=0):
    rng = np.random.default_rng(seed)
    h = (np.arange(n) * 0.618034 + rng.random()) % 1.0
    return np.array([[int(255 * c) for c in colorsys.hsv_to_rgb(x, 0.65 + 0.3 * (i % 2), 0.95 - 0.2 * (i % 3 == 2))]
                     for i, x in enumerate(h)], np.uint8)


def write_glb(V, F, tri_rgb, path):
    verts = V[F].reshape(-1, 3)
    vc = np.repeat(np.hstack([tri_rgb, np.full((len(tri_rgb), 1), 255, np.uint8)]), 3, axis=0)
    trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), vertex_colors=vc, process=False).export(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids", nargs="+")
    ap.add_argument("--root", default=os.path.join(HERE, ".."))
    ap.add_argument("--viewer", default=os.path.join(HERE, "..", "..", "docs", "Jyothish", "viewer", "data"))
    a = ap.parse_args()
    R = os.path.abspath(a.root)
    man_p = os.path.join(a.viewer, "manifest.json"); man = json.load(open(man_p))
    for k, lab in VIEWS:
        if not any(g["key"] == k for g in man["gt_levels"]):
            man["gt_levels"].append(dict(key=k, label=lab))
    for uid in a.uids:
        shape, faces, solids, diag = load(os.path.join(R, "data", "step", f"{uid}.step"))
        m, fid = face_mesh(faces)
        V, F = np.asarray(m.vertices), np.asarray(m.faces)
        doc = json.load(open(os.path.join(R, "out", "quiddity", "json", f"{uid}.json")))["document"]
        nfaces = faces.Extent()
        # pattern units (try the finer counts like pattern_units.run_one does)
        unit_of = -np.ones(nfaces, int); n_units = 0; accepted = []
        rrp = [x["parameters"].get("repeat_count") for x in doc["records"] if x["family"] == "repeating_radial_profiles"]
        for r in [x for x in doc["records"] if x["family"] == "circular_face_patterns" and (x["parameters"].get("count") or 0) >= 3]:
            n0, nf = int(r["parameters"]["count"]), len(r.get("faces") or [])
            for c in sorted({c for c in [n0, *rrp] if isinstance(c, int) and c % n0 == 0 and nf % c == 0}, reverse=True):
                y = units(r, shape, faces, solids, diag, n=c)
                if y.get("status") == "ok":
                    for un in y["units"]:
                        unit_of[un["faces"]] = n_units + un["unit"]
                    accepted.append((r, y, n_units)); n_units += c
                    print(f"{uid}: {r['id']} -> {c} units, {y['unit_volume_mm3']:.3f} mm3 each")
                    break
        # Triangle-level units. A B-rep face shared by several units (the flat top of all teeth) can't go to one unit,
        # so for mesh / pixel / point labels its triangles are split by sector: refine the mesh, then give each
        # triangle of a non-unit face that lies in a unit's radial + axial band, on the material side, to its sector.
        tri_unit = unit_of[fid]
        if accepted:
            # refine only triangles of non-unit faces that reach into a unit band (the shared caps), to ~band/2 edges
            band = min(y["r_tip"] - y["r_root"] for _, y, _ in accepted)
            touch = np.zeros(len(F), bool)
            for rec, y, _ in accepted:
                pa = rec["parameters"]; ax = np.array(pa["axis_direction"], float); ax /= np.linalg.norm(ax)
                q = V - np.array(pa["axis_origin"], float); zz = q @ ax
                rr = np.linalg.norm(q - np.outer(zz, ax), axis=1)
                vin = (rr > y["r_root"]) & (rr < y["r_tip"] + 1e-6)
                spans = (rr[F].min(1) < y["r_tip"]) & (rr[F].max(1) > y["r_root"])
                touch |= vin[F].any(1) | spans
            touch &= tri_unit < 0
            if touch.any():
                Vs, Fs, idx = trimesh.remesh.subdivide_to_size(V, F[touch], max_edge=band / 2, max_iter=10, return_index=True)
                keep = ~touch
                F = np.vstack([F[keep], Fs + 0]); V = Vs                     # Vs extends V (original vertices first)
                fid = np.concatenate([fid[keep], fid[touch][idx]]); tri_unit = unit_of[fid]
            mesh = trimesh.Trimesh(V, F, process=False)
            C, N = mesh.triangles_center, mesh.face_normals
            for rec, y, base in accepted:
                pa = rec["parameters"]; ax = np.array(pa["axis_direction"], float); ax /= np.linalg.norm(ax)
                o = np.array(pa["axis_origin"], float)
                u = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
                q = C - o; z = q @ ax; rho = np.linalg.norm(q - np.outer(z, ax), axis=1)
                tol = 1e-3 * (y["r_tip"] - y["r_root"]) + 1e-6
                z0, z1 = y["z_band"]; nz = N @ ax
                inband = (rho > y["r_root"] + tol) & (rho < y["r_tip"] + tol) & (z > z0 - tol) & (z < z1 + tol)
                cap_ok = ~(((np.abs(z - z0) < 10 * tol) & (nz > 0.5)) | ((np.abs(z - z1) < 10 * tol) & (nz < -0.5)))
                sel = (tri_unit < 0) & inband & cap_ok
                pitch = np.radians(y["pitch_deg"]); th = np.mod(np.arctan2(q @ v, q @ u) - np.radians(y["phase_deg"]), 2 * np.pi)
                tri_unit[sel] = base + (np.floor(th[sel] / pitch).astype(int) % y["count"])
        # viewer convention (build_viewer.py): GLB coords = (mesh - centre) / radius; three.js is Y-up, STEP is Z-up
        centre = (V.min(0) + V.max(0)) / 2; radius = float(np.linalg.norm(V - centre, axis=1).max()) or 1.0
        V = (V - centre) / radius
        V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)
        # features: units first, then resolved instances, then modifiers (first owner wins)
        inst_of = -np.ones(nfaces, int); names = []
        for j in range(n_units):
            inst_of[(unit_of == j) & (inst_of < 0)] = len(names); names.append(f"unit {j}")
        insts, _ = resolve(doc)
        for i in insts:
            if i["sign"] in ("removed", "added"):
                f = np.array(sorted(i["faces"]), int); f = f[inst_of[f] < 0]
                if len(f):
                    inst_of[f] = len(names); names.append(i["id"])
        for rid, cls, f, p in modifier_instances(doc):
            f = np.array(sorted(f), int); f = f[inst_of[f] < 0]
            if len(f):
                inst_of[f] = len(names); names.append(rid)
        name = f"mmcad_{uid}_seg"; d = os.path.join(a.viewer, name); os.makedirs(d, exist_ok=True)
        tri_face = fid
        tri_inst = np.where(tri_unit >= 0, tri_unit, inst_of[tri_face])     # units are the first n_units instances
        views = {}
        cols_u = palette(max(n_units, 1), 1); rgb = np.where((tri_unit >= 0)[:, None], cols_u[np.clip(tri_unit, 0, None)], GREY)
        write_glb(V, F, rgb, os.path.join(d, "seg_units.glb")); views["seg_units"] = n_units
        cols_f = palette(max(len(names), 1), 2); rgb = np.where((tri_inst >= 0)[:, None], cols_f[np.clip(tri_inst, 0, None)], GREY)
        write_glb(V, F, rgb, os.path.join(d, "seg_features.glb")); views["seg_features"] = len(names)
        rgb = palette(nfaces, 3)[tri_face]
        write_glb(V, F, rgb, os.path.join(d, "gt_brepface.glb")); views["gt_brepface"] = nfaces
        entry = dict(name=name, faces=int(len(F)),
                     scales={k: dict(glb=f"{name}/{k}.glb", parts=int(n), source="gt") for k, n in views.items()},
                     centre=[round(float(c), 6) for c in centre], radius=radius)
        man["models"] = [x for x in man["models"] if x["name"] != name] + [entry]
        print(f"{uid}: {n_units} units, {len(names)} feature instances, {nfaces} faces -> {d}")
    json.dump(man, open(man_p, "w"), indent=1)


if __name__ == "__main__":
    main()
