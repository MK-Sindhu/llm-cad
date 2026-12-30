"""Resolve Quiddity records into one clean set of feature instances per model (used by every later stage).

Rules (geometry/definition based; the same for ABC and MFInstSeg, never tuned per benchmark):
  1. Only feature signs (removed / added / modifier) become instances; body, group, other -> not instances.
  2. Generic families (section_recesses) yield to specific ones: a generic record is dropped if >= 50% of its faces are
     already covered by a specific record.
  3. Duplicates: records of the same class whose face sets overlap with IoU >= 0.5 are merged (union of faces; the
     first record by family priority keeps its id and parameters).
  4. Faces Quiddity marks unexplained / refused -> abstain (ignore mask).
  6. Aliases: a `countersinks` record describes the same feature as the `holes` record that carries its csink, so
     class countersink merges with class hole under rule 3.
  7. Modifiers absorbed: a fillet/chamfer instance whose faces all belong to a removed/added instance (e.g. a hole's
     mouth chamfer) is part of that feature, not a separate instance.
  5. Annular grooves: a `holes` record whose removed volume is NOT empty inside (removal_volumes.py check
     `empty_inside` false: material stands inside the bore) is an annular / O-ring groove, not a hole -> class
     `ring_groove`. Validated on MFInstSeg: 297/298 O-ring grooves vs 2/653 real holes fail that check.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy import classify

GENERIC = {"section_recesses"}
FEATURE_SIGNS = {"removed", "added", "modifier"}


def record_faces(r):
    faces = set(r.get("faces") or r.get("constituent_faces") or [])
    p = r.get("parameters") or {}
    faces |= set(p.get("faces") or []) | set(p.get("bore_faces") or [])
    for k in ("cbore", "csink", "spotface"):
        if p.get(k):
            faces |= set(p[k].get("faces", []))
    for k in ("outer_steps", "far_steps", "mouth_chamfers"):
        for s in p.get(k) or []:
            faces |= set(s.get("faces", []))
    return faces


def resolve(doc, hole_checks=None):
    """hole_checks: {record_id: checks dict} from removal_volumes.py (optional).
    Return (instances, abstain). instance = dict(id, family, cls, sign, faces:set, params, merged:[ids])."""
    cand = []
    for r in doc["records"]:
        cls, sign, _ = classify(r["family"])
        if sign not in FEATURE_SIGNS or r.get("record_type", "").endswith("Refusal"):
            continue
        f = record_faces(r)
        if r["family"] == "holes" and hole_checks and hole_checks.get(r["id"], {}).get("empty_inside") is False:
            cls = "ring_groove"
        if f:
            cand.append(dict(id=r["id"], family=r["family"], cls=cls, sign=sign, faces=f,
                             params=r.get("parameters") or {}, merged=[]))
    specific = set().union(*[c["faces"] for c in cand if c["family"] not in GENERIC]) if cand else set()
    cand = [c for c in cand if c["family"] not in GENERIC or len(c["faces"] & specific) < 0.5 * len(c["faces"])]
    alias = {"countersink": "hole"}
    out = []
    for c in cand:
        for o in out:
            if alias.get(o["cls"], o["cls"]) == alias.get(c["cls"], c["cls"]) and len(o["faces"] & c["faces"]) / len(o["faces"] | c["faces"]) >= 0.5:
                o["faces"] |= c["faces"]; o["merged"].append(c["id"]); break
        else:
            out.append(c)
    for o in out:
        if o["cls"] == "countersink":
            o["cls"] = "hole"
    feat_faces = [o["faces"] for o in out if o["sign"] in ("removed", "added")]
    out = [o for o in out if o["sign"] != "modifier" or not any(o["faces"] <= f for f in feat_faces)]
    acc = doc.get("face_accounting") or []
    abstain = {i for i, a in enumerate(acc) if a["group"] in ("unexplained", "refused")}
    return out, abstain


def congruence_key(inst):
    """Same class + same parameters (rounded to 0.01 mm / 0.1 deg). Holes and bosses only for now."""
    p = inst["params"]
    if inst["family"] == "holes":
        sub = lambda k: (round(p[k]["diameter"], 2), round(p[k]["depth"], 2)) if p.get(k) and "diameter" in p[k] else None
        return (inst["cls"], round(p["diameter"], 2), round(p.get("depth") or 0, 2), p.get("bottom"), sub("cbore"),
                (round(p["csink"]["major_diameter"], 2), round(p["csink"]["included_angle"], 1)) if p.get("csink") else None)
    if inst["family"] == "bosses":
        return (inst["cls"], round(p.get("diameter") or 0, 2), round(p.get("height") or 0, 2))
    return None
