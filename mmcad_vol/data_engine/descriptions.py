"""Parametric descriptions (L1/L2/L3) of feature records, from Quiddity parameters. Units: mm, degrees.

  L1  class noun                          "hole"
  L2  noun + qualifiers                   "counterbored through hole"
  L3  L2 + dimensions + orientation       "Ø6 mm counterbored through hole, 5 mm deep; counterbore Ø11 × 8.8 mm; axis -Z"

Deterministic so every number can be checked against the geometry. Currently: holes, bosses; other classes fall back to
L1 only (extend per class as their volumes are built).

Usage (check on a Quiddity JSON): python data_engine/descriptions.py out/quiddity/json/1012.json
"""
import json, sys

AXES = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y", (0, 0, 1): "+Z", (0, 0, -1): "-Z"}


def num(x):
    """Engineering rounding: 3 significant figures, no trailing zeros."""
    if x is None:
        return "?"
    s = f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"
    return s.rstrip("0").rstrip(".") if "." in s and "e" not in s else s


def axis_name(a):
    r = tuple(int(round(v)) for v in a)
    if r in AXES and sum(abs(v - w) for v, w in zip(a, r)) < 1e-6:
        return AXES[r]
    return "(" + ", ".join(f"{v:.2f}" for v in a) + ")"


def hole(q):
    quals = []
    if q.get("cbore"):
        quals.append("counterbored")
    if q.get("csink"):
        quals.append("countersunk")
    if q.get("spotface"):
        quals.append("spotfaced")
    if q.get("outer_steps") or q.get("far_steps"):
        quals.append("stepped")
    bottom = q.get("bottom")
    kind = {"through": "through hole", "flat": "flat-bottom blind hole", "drill_point": "drilled blind hole"}.get(bottom, "hole")
    l2 = " ".join(quals + [kind])
    if q.get("mouth_chamfers"):
        l2 += " with chamfered mouth"
    parts = [f"Ø{num(q['diameter'])} mm {l2}"]
    if bottom != "through" and q.get("depth") is not None:
        parts[0] += f", {num(q['depth'])} mm deep"
    elif q.get("depth") is not None:
        parts[0] += f", {num(q['depth'])} mm long"
    if q.get("cbore"):
        parts.append(f"counterbore Ø{num(q['cbore']['diameter'])} × {num(q['cbore']['depth'])} mm")
    if q.get("csink"):
        c = q["csink"]
        parts.append(f"countersink Ø{num(c.get('major_diameter'))} mm, {num(c.get('included_angle'))}°")
    if q.get("spotface"):
        parts.append(f"spotface Ø{num(q['spotface']['diameter'])} × {num(q['spotface']['depth'])} mm")
    parts.append(f"axis {axis_name(q['axis'])}")
    return "hole", l2, "; ".join(parts)


def boss(q):
    l3 = f"Ø{num(q.get('diameter'))} mm boss, {num(q.get('height'))} mm high; axis {axis_name(q['axis'])}"
    return "boss", "cylindrical boss", l3


BUILDERS = {"holes": hole, "bosses": boss}


def describe(record):
    """Return dict(l1, l2, l3) for a Quiddity record, or None if the family has no builder yet."""
    b = BUILDERS.get(record["family"])
    if b is None:
        return None
    l1, l2, l3 = b(record["parameters"])
    return dict(l1=l1, l2=l2, l3=l3)


if __name__ == "__main__":
    doc = json.load(open(sys.argv[1]))["document"]
    for r in doc["records"]:
        d = describe(r)
        if d:
            print(f"{r['id']:12s} | {d['l1']} | {d['l2']} | {d['l3']}")
