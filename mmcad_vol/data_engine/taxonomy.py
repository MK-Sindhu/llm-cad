"""Quiddity family -> our feature class, sign and MFInstSeg class.

sign:
  removed   material taken away (gets a removed volume)
  added     material added on a body (gets an added volume by defeaturing)
  modifier  edge treatment, labelled on the surface only (fillet, chamfer)
  body      describes the stock / body, not a feature (step levels, plates, turned bodies, ...)
  group     a pattern or grouping of other records (hole patterns, fillet chains, ...); used for descriptions, not volumes
  refusal   Quiddity declined to name these faces -> ignore mask
  other     recognised but out of scope for v1 (freeform, threads, springs, ...)

MFInstSeg classes (AAGNet, 24 features + stock) are given where the match is clear, so the label precision of the
engine can be measured on MFInstSeg; None = not comparable. Names follow the AAGNet repo; verify spelling against the
downloaded label file before use.
"""

# family: (class, sign, mfinstseg_class)
FAMILY = {
    # ---- removed
    "holes":                         ("hole",                "removed", "through_hole/blind_hole"),
    "countersinks":                  ("countersink",         "removed", None),
    "double_d_bores":                ("double_d_bore",       "removed", None),
    "slots":                         ("slot",                "removed", "slot"),
    "rectangular_blind_slots":       ("blind_slot",          "removed", "rectangular_blind_slot"),
    "semicircular_blind_slots":      ("blind_slot",          "removed", None),
    "pockets":                       ("pocket",              "removed", "pocket"),
    "prismatic_pockets":             ("pocket",              "removed", "pocket"),
    "edge_open_prismatic_recesses":  ("pocket",              "removed", None),
    "section_recesses":              ("recess",              "removed", None),
    "section_passages":              ("passage",             "removed", "rectangular_passage"),
    "prismatic_through_cuts":        ("passage",             "removed", None),
    "channels":                      ("groove",              "removed", None),
    "v_channels":                    ("groove",              "removed", "v_circular_end_blind_slot"),
    "grooves":                       ("groove",              "removed", None),
    "round_grooves":                 ("groove",              "removed", None),
    "rectangular_through_notches":   ("notch",               "removed", "rectangular_through_slot"),
    "through_steps":                 ("step",                "removed", "rectangular_through_step"),
    "local_steps":                   ("step",                "removed", None),
    "angled_steps":                  ("step",                "removed", None),
    "paired_ramp_steps":             ("step",                "removed", None),
    "oblique_through_steps":         ("step",                "removed", None),
    "circular_blind_steps":          ("step",                "removed", "circular_blind_step"),
    "turned_steps":                  ("turned_step",         "removed", None),
    "interior_voids":                ("void",                "removed", None),
    # ---- added
    "bosses":                        ("boss",                "added",   None),
    "polygonal_bosses":              ("boss",                "added",   None),
    "pads":                          ("pad",                 "added",   None),
    "gusset_ribs":                   ("rib",                 "added",   None),
    # ---- modifiers
    "fillets":                       ("fillet",              "modifier", "round"),
    "blends":                        ("fillet",              "modifier", "round"),
    "chamfers":                      ("chamfer",             "modifier", "chamfer"),
    "internal_bevels":               ("chamfer",             "modifier", "chamfer"),
    "tapers":                        ("taper",               "modifier", None),
    # ---- body
    "step_levels":                   ("level",               "body", None),
    "risers":                        ("riser",               "body", None),
    "plates":                        ("plate",               "body", None),
    "flats":                         ("flat",                "body", None),
    "turned_bodies":                 ("turned_body",         "body", None),
    "cylindrical_profiles":          ("cylindrical_profile", "body", None),
    "thin_wall_bodies":              ("thin_wall_body",      "body", None),
    "sheet_metal_bodies":            ("sheet_metal_body",    "body", None),
    # ---- groups
    "fillet_chains":                 ("fillet_chain",        "group", None),
    "fillet_groups":                 ("fillet_group",        "group", None),
    "hole_patterns":                 ("hole_pattern",        "group", None),
    "slot_patterns":                 ("slot_pattern",        "group", None),
    "pocket_patterns":               ("pocket_pattern",      "group", None),
    "section_recess_patterns":       ("recess_pattern",      "group", None),
    "circular_face_patterns":        ("circular_pattern",    "group", None),
    "repeating_radial_profiles":     ("radial_pattern",      "group", None),
    # ---- other (out of scope for v1)
    "freeform_surfaces":             ("freeform",            "other", None),
    "modelled_threads":              ("thread",              "other", None),
    "helical_springs":               ("spring",              "other", None),
}


def classify(family):
    """(class, sign, mfinstseg) for a Quiddity family; refusals and unknown families handled explicitly."""
    if family.endswith("_refusals"):
        return ("refusal", "refusal", None)
    return FAMILY.get(family, ("unknown", "other", None))


# L1 names used in descriptions (class -> human noun)
L1 = {
    "hole": "hole", "countersink": "countersunk hole", "double_d_bore": "double-D bore", "slot": "slot",
    "blind_slot": "blind slot", "pocket": "pocket", "recess": "recess", "passage": "through passage",
    "groove": "groove", "notch": "notch", "step": "step", "turned_step": "turned step", "void": "interior void",
    "ring_groove": "annular groove", "boss": "boss", "pad": "pad", "rib": "rib", "fillet": "fillet", "chamfer": "chamfer", "taper": "taper",
}
