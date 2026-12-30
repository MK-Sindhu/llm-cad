"""Label quality of the data engine (Quiddity + taxonomy) against MFInstSeg ground truth.

Both sides are mapped to 9 comparable groups (MFInstSeg's 24 classes are finer in shape, e.g. triangular vs rectangular
pocket; Quiddity does not split those the same way):
  through_hole, blind_hole, passage, slot, step, oring, pocket, chamfer, round      (+ stock / none)

Metrics per group:
  face precision / recall   faces Quiddity puts in the group vs faces MFInstSeg puts in it
  instance P / R / F1       an instance (Quiddity record / MFInstSeg instance) matches if same group and face IoU >= 0.5
  "abstain"                 faces Quiddity leaves unexplained/refused: not counted as errors in precision (that's the
                            ignore mask in training) but they lower recall

Face order: MFInstSeg indexes faces in OCC exploration order; Quiddity's order is checked against it by face count
(models where counts differ are skipped and reported).

Usage: python data_engine/eval_labels_mfinst.py --labels data/raw/mfinstseg/labels --quiddity out/quiddity_mfinst/json
"""
import argparse, collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy import classify
from records import resolve

MF = ['chamfer', 'through_hole', 'triangular_passage', 'rectangular_passage', '6sides_passage',
      'triangular_through_slot', 'rectangular_through_slot', 'circular_through_slot',
      'rectangular_through_step', '2sides_through_step', 'slanted_through_step', 'Oring', 'blind_hole',
      'triangular_pocket', 'rectangular_pocket', '6sides_pocket', 'circular_end_pocket',
      'rectangular_blind_slot', 'v_circular_end_blind_slot', 'h_circular_end_blind_slot',
      'triangular_blind_step', 'circular_blind_step', 'rectangular_blind_step', 'round', 'stock']
MF_GROUP = {'chamfer': 'chamfer', 'through_hole': 'through_hole', 'blind_hole': 'blind_hole', 'Oring': 'oring',
            'round': 'round', 'stock': None}
for n in MF:
    if n.endswith('passage'): MF_GROUP[n] = 'passage'
    elif 'slot' in n: MF_GROUP[n] = 'slot'
    elif 'step' in n: MF_GROUP[n] = 'step'
    elif n.endswith('pocket'): MF_GROUP[n] = 'pocket'
GROUPS = ['through_hole', 'blind_hole', 'passage', 'slot', 'step', 'oring', 'pocket', 'chamfer', 'round']

Q_GROUP = {"slot": "slot", "blind_slot": "slot", "notch": "slot", "groove": "slot",
           "pocket": "pocket", "recess": "pocket", "passage": "passage",
           "step": "step", "turned_step": "step", "chamfer": "chamfer", "fillet": "round"}


def q_group(rec):
    cls, sign, _ = classify(rec["family"])
    if cls == "hole" or cls == "countersink":
        return "through_hole" if rec["parameters"].get("bottom") == "through" else "blind_hole"
    if rec["family"] == "round_grooves":
        return "oring"
    return Q_GROUP.get(cls)


def gt_instances(lab):
    seg = {int(k): v for k, v in lab["seg"].items()}
    inst = np.array(lab["inst"])
    n = len(seg)
    seen, out = set(), []
    for i in range(n):
        if i in seen or MF_GROUP[MF[seg[i]]] is None:
            continue
        members = {j for j in range(n) if inst[i, j] or j == i}
        seen |= members
        out.append((MF_GROUP[MF[seg[i]]], members))
    face_group = {i: MF_GROUP[MF[seg[i]]] for i in range(n)}
    return n, face_group, out


def q_instances(doc, hole_checks=None):
    """Instances from the engine's resolved records (records.resolve), mapped to the comparison groups."""
    insts, abstain = resolve(doc, hole_checks)
    out = [("oring" if i["cls"] == "ring_groove" else q_group(dict(family=i["family"], parameters=i["params"])), i["faces"]) for i in insts]
    out = [(g, f) for g, f in out if g is not None]
    face_group = {}
    for g, fs in sorted(out, key=lambda x: GROUPS.index(x[0])):   # first group wins on overlap (holes first)
        for f in fs:
            face_group.setdefault(f, g)
    return len(doc.get("face_accounting") or []), face_group, out, abstain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/raw/mfinstseg/labels")
    ap.add_argument("--quiddity", default="out/quiddity_mfinst/json")
    ap.add_argument("--volumes", default="out/volumes_mfinst")
    ap.add_argument("--out", default="out/eval_labels_mfinst.md")
    a = ap.parse_args()
    fc = collections.Counter(); ic = collections.Counter(); skipped = []; n_models = 0; abst = tot_faces = 0
    for f in sorted(os.listdir(a.quiddity)):
        uid = f[:-5]
        lp = os.path.join(a.labels, uid + ".json")
        if not os.path.exists(lp):
            continue
        lab = json.load(open(lp))[0][1]
        n, gfg, ginst = gt_instances(lab)
        vp = os.path.join(a.volumes, f)
        hc = {h["record"]: h["checks"] for h in json.load(open(vp))["holes"]} if os.path.exists(vp) else None
        qn, qfg, qinst, abstain = q_instances(json.load(open(os.path.join(a.quiddity, f)))["document"], hc)
        if qn != n:
            skipped.append(uid); continue
        n_models += 1; abst += len(abstain); tot_faces += n
        for i in range(n):
            g, q = gfg[i], qfg.get(i)
            if q is not None and i not in abstain:
                fc[(q, "pred")] += 1; fc[(q, "tp")] += (q == g)
            if g is not None:
                fc[(g, "gt")] += 1; fc[(g, "hit")] += (q == g)
        used = set()
        for g, gf in ginst:
            ic[(g, "gt")] += 1
            for k, (q, qf) in enumerate(qinst):
                if k not in used and q == g and len(gf & qf) / len(gf | qf) >= 0.5:
                    used.add(k); ic[(g, "tp")] += 1; break
        for q, _ in qinst:
            ic[(q, "pred")] += 1
    L = [f"# Data-engine labels vs MFInstSeg ground truth", "",
         f"Models: {n_models} evaluated, {len(skipped)} skipped (face count differs). "
         f"Faces Quiddity abstains on: {abst / max(tot_faces,1):.1%}.", "",
         "| group | face P | face R | inst P | inst R | inst F1 | GT instances |", "|---|---|---|---|---|---|---|"]
    def d(x, y): return x / y if y else float("nan")
    for g in GROUPS:
        fp, fr = d(fc[(g, "tp")], fc[(g, "pred")]), d(fc[(g, "hit")], fc[(g, "gt")])
        ip, ir = d(ic[(g, "tp")], ic[(g, "pred")]), d(ic[(g, "tp")], ic[(g, "gt")])
        f1 = d(2 * ip * ir, ip + ir) if ip == ip and ir == ir else float("nan")
        L.append(f"| {g} | {fp:.1%} | {fr:.1%} | {ip:.1%} | {ir:.1%} | {f1:.1%} | {ic[(g, 'gt')]} |")
    tp = sum(ic[(g, "tp")] for g in GROUPS); pr = sum(ic[(g, "pred")] for g in GROUPS); gt = sum(ic[(g, "gt")] for g in GROUPS)
    L += [f"| **all** | | | {d(tp, pr):.1%} | {d(tp, gt):.1%} | {d(2*tp, pr+gt):.1%} | {gt} |"]
    open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
    if skipped:
        print("skipped (first 5):", skipped[:5])


if __name__ == "__main__":
    main()
