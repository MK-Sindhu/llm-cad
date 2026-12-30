# Research plan: volumetric segmentation of CAD shapes, with descriptions and class discovery on MM-CAD

Target: **ICCV 2027** (Hong Kong, 2–8 Oct 2027). Deadline not yet announced; trackers project **~5–8 March 2027**.
Plan assumes **5 March 2027** → 12 weeks from 14 Dec 2026. Fallback: NeurIPS 2027 (~May).
Task definition follows `MMCAD_volumetric_segmentation_plan.md` (9 Dec), extended with per-volume descriptions.
Items marked **[verify]** still need a first-hand check.

---

## 0. Goal as clarified (11 Dec 2026)

**End product: a multimodally segmented MM-CAD (working name MM-CAD-Seg).** Every MM-CAD:B part is split into its
volumetric features by grouping B-rep faces: one gear tooth, a through hole, the negative torus left by a round on a
circular edge. Each feature gets the right term, and the feature is linked to the matching segment in every modality:

| Modality | Segment linked to each 3D feature | Status (11 Dec) |
|---|---|---|
| B-rep | face set + signed volume | engine running (§5.1); fillets/chamfers and pattern units added |
| Mesh | triangles (tessellation keeps the face id) | direct |
| Point cloud | points (MM-CAD clouds are in the STEP frame, metres) → nearest B-rep face | direct |
| Renders (iso1, iso2, top) | pixel mask: face-id image from the recovered camera | camera recovered: iso az 45°, el 35.1°, perspective at ~1.9× bbox diagonal, part centred; silhouette IoU 0.994–0.996 on 2 models |
| Sketches (contour, same views) | stroke segments ↔ projected B-rep edges of the feature | same camera as the renders; stroke matching to do |
| Caption text | sentence / phrase spans | phrase linker running (§5.1.6); captions to be **rewritten** feature-accurate and complete, grounded in the engine output |

Terminology: MM-CAD's own classification (`mmcad_b/taxonomy`) turned out to be an **application tree** (20 groups →
4,591 leaves; each model in ~5.4 leaves, 99.9% shared), i.e. what a part is *used for*. Part type comes from the caption
title (head noun: plate, bracket, gear, flange …: 117 families ≥ 200 models); feature terms come from the engine
taxonomy (§5.2), with the application tree as context.

Per-family evaluation decides where to start (§5.6). The clustering / class-discovery part of §1 remains a research
direction on top of the dataset.

## 1. Goal

Given a CAD shape (B-rep, mesh or point cloud), produce:

1. **Volumetric segmentation**: the volumes its features added or removed (base stock, bosses, ribs, holes, pockets,
   slots, steps …), each with a **sign** (added / removed).
2. **A description of every volume**, at three levels like MM-CAD's captions:
   - L1 type: "hole"
   - L2 type + qualifiers: "counterbored through hole"
   - L3 with dimensions and placement: "Ø4.6 mm counterbored through hole (counterbore Ø18.7 mm), along Y, through the base plate"
3. **Classes across the dataset**: cluster all volumes of all MM-CAD models so the same kind of feature gets the same
   class in every model (cross-model class identity), at two levels:
   - **semantic class**: what kind of feature (counterbored hole, rectangular pocket, …)
   - **congruence class**: the identical feature spec (all M6 counterbores with the same dimensions)

Working title: **"Parse, Describe, Cluster: Volumetric Feature Segmentation and Class Discovery on 190k CAD Models"**

**One headline:** *feature classes can be discovered across a 190k-model CAD dataset once shapes are parsed into
volumes.* Segmentation is the means; descriptions name the discovered classes and ground them in MM-CAD's captions.
All three outputs stay in scope; the paper is written around this one claim.

## 2. Why this fits MM-CAD

From MM-CAD (Section 8 of the technical appendix, see the 9 Dec plan):
- the surface motif tokenizer covers 65.4% of faces; freeform-heavy models leave >80% untokenized;
- the authors' lesson: a surface feature is the residue of a volumetric operation, so its boundary can't be found from
  local surface evidence → **volumetric decomposition** is their named, untested next step;
- evaluation bar they set: rigid invariance (P1), arrangement sensitivity (P2), cross-model consistency (P3), judged by
  rank correlation with the congruence distance d. We adopt these for the clustering.

MM-CAD:B gives what this needs: 192,625 STEP B-reps (labels can be computed), point clouds, renders, sketches, three-level
captions, a taxonomy tree and joint encoder checkpoints.

## 3. Prior work and what is taken

| Work | What it does | Our difference |
|---|---|---|
| UV-Net (CVPR 2021) | Rule-based per-face labels on 46k ABC models, unknown faces ignored | Volumes, descriptions, classes; not just face labels |
| STEP-Parts (arXiv 2604.14927) | Deterministic geometric face partitions on ~180k ABC, released | Geometric, "not a semantic or functional taxonomy"; no volumes, no text |
| BRepFacetGen (arXiv 2612.03899) | Generative CAD face segmentation from points | Faces, not volumes; no description or classes |
| BRepNet / Fusion 360 Seg, CADOps-Net | Per-face modelling operation labels | Surface only |
| Split-and-Fit (arXiv 2406.05261) | Partition volume space, fit primitives | For B-rep reconstruction; no semantics or classes |
| FeatureFox, BRepMAE, AAGNet, BRepFormer | B-rep machining-feature recognition | B-rep input, synthetic data, closed classes |
| Schütte et al. (arXiv 2610.13466) | Real-CAD hole benchmark: rule-based generalises better than learned | Reviewer objection to answer (§9) |
| P3-SAM, SAMPart3D, PartField, SegviGen | Generic 3D part segmentation | Surface parts, class-agnostic, no CAD semantics, no volumes |
| Find3D (ICCV 2025) | Text-queried 3D parts | Generic objects; not CAD features |
| MM-CAD motif tokenizer | Recurring face groups, exact matching | Surface only, 65.4% coverage; our clustering baseline |

**Gap:** no work segments CAD shapes into **signed feature volumes**, **describes** each one, and **discovers classes
across a large real-CAD dataset**. Part-level captioning for 3D exists in general objects **[survey needed]**, not for
CAD features with dimensions.

## 4. Contributions

1. **Task + benchmark**: volumetric feature segmentation + per-volume description + cross-model class discovery, with
   metrics for all three, on MM-CAD.
2. **MM-CAD-Vol dataset**: signed volumes, three-level descriptions and class labels for MM-CAD:B, generated from the
   B-rep and verified; human-checked test set.
3. **Model**: from mesh/point cloud only, predicts volume masks, sign, a description and an embedding used for clustering;
   shown to recover classes consistent with MM-CAD's P1–P3 criteria.

## 5. Data engine (ground truth from the B-rep)

### 5.1 Per STEP file
1. **Features**: Quiddity (Apache-2.0; ~1.3 s/file in a 100-model test) → feature records with family, parameters
   (diameters, depths, axes, locations) and faces. Reported on MFInstSeg: overall recall 77%, holes 96%, fillets 87%,
   pockets 85%, chamfers 54%.
2. **Cross-check with the operation history** where MM-CAD:B has it (FeatureScript / operation sequence **[verify
   availability]**): keep models where feature counts agree as high-confidence (from the 9 Dec plan).
3. **Tessellate** and **verify the face map** between Quiddity and the mesh (surface, anchor, feature-geometry tests;
   904/904 checks passed in a 100-model test, 1 model failed).
4. **Face adjacency graph**; keep a record only if verified, connected in the graph (89% are), not a refusal; unexplained
   faces → ignore in losses.
5. **Volumes** on a 128³ grid:
   - **Removed volumes** (holes, pockets, slots, steps, grooves): parametric from Quiddity parameters where possible;
     otherwise close the opening loop of the feature faces and fill. Checks: analytic vs voxel volume, parametric vs
     generic agreement.
   - **Added volumes** (bosses, pads, ribs), defined by **defeaturing** so the boundary is unique:
     - the *attachment face* is the body face the feature stands on (found in the adjacency graph: the face sharing the
       feature's base loop);
     - the added volume = material on the feature side of the attachment face's surface, bounded by the feature faces;
       equivalently, what disappears if the feature faces are replaced by the extended attachment surface;
     - parametric where Quiddity gives parameters (bosses: diameter, height, axis, location → exact cylinder);
     - check: removing the added volume must leave a valid closed solid; otherwise the volume is marked ambiguous and
       excluded from training and scoring (count reported);
     - scored separately from removed volumes, so ambiguity in added volumes can't hide behind clean removed volumes.
   - **Base stock**: remaining material.
   - **Fillets/chamfers are volumes too** (changed 11 Dec): one instance per tangent fillet chain, volume by
     defeaturing; sign from the volume change (convex round = removed, e.g. the negative torus; concave fillet = added).
     Independent check: exact expected volume from the face geometry (torus faces: Pappus; cylinder faces: corner of
     any angle, r²(tan θ/2 − θ/2) per unit length). 8 test models: every defeatured fillet that changed the shape
     matches to <0.2%; failures (no-op defeaturing, fillets between curved surfaces) are flagged, not kept.
   - **Pattern units** (gear/sprocket teeth, lobes, spokes): from Quiddity's rotational face patterns; unit =
     solid ∩ annular sector (root..tip radius × one pitch), sector boundaries at the gaps found on a material ring;
     faces assigned by centroid. Checks: equal faces per unit, unit volumes equal within 1%. Finer counts from
     Quiddity's radial-profile records or the caption are tried when Quiddity reports a coarser symmetry
     (5 gears: all pass; one caption says 24 teeth, geometry has 25).
   - Non-uniqueness (one shape, many feature trees): canonical rule — maximal removed volumes, added volumes by
     defeaturing as above; the human check (§5.3) also rates volume extent, so the rule is validated, not assumed.
6. **Descriptions**, two kinds, named as such in the paper:
   - **Parametric descriptions** (exact, checkable): L1/L2 from the class taxonomy (§5.2); L3 from Quiddity parameters +
     placement (axis, which body, relation to neighbours from the adjacency graph), units in mm. Optional LLM paraphrase
     into MM-CAD caption style; numbers must survive (re-parsed and compared).
   - **Grounded natural language** (real text): MM-CAD:B already has three-level captions per model ("a mounting
     plate with four countersunk holes and a central boss"). Link each feature phrase in the caption to the volume(s)
     it refers to (match phrase type + count + dimensions to the parametric descriptions; keep only unambiguous
     links). This gives free-text supervision per volume and a **phrase → volume grounding** task, evaluated on the
     human-checked set. Caption errors exist (one of 100 test models had a caption not matching its geometry) →
     links that contradict the geometry are dropped and counted.
7. **Reference classes (evaluation only, never used for training)**:
   - semantic class = taxonomy class (§5.2);
   - congruence class = same class + parameters equal within tolerance (exact match, like MM-CAD motifs);
   - kept strictly out of training (see §6 embedding) so the clustering evaluation is not circular.

### 5.2 Taxonomy
Map Quiddity families to a hierarchy compatible with MFInstSeg's 24 classes (for cross-dataset tests).
MM-CAD's `mmcad_b/taxonomy` is an application tree (checked 11 Dec), so it labels the *part's use*, not features;
it is attached as context per model, and the part family comes from the caption title (`part_families.py`).
Removed: through/blind hole, counterbore, countersink, slot, pocket (rect/circ/other), step, groove, passage.
Added: boss, pad, rib/gusset, pattern unit (tooth, lobe, spoke). Edge modifiers (signed volumes): fillet/round, chamfer.

### 5.3 Label quality (gate G1)
- Run the engine on **MFInstSeg / MFCAD++** test splits (they have per-face ground truth) → per-class precision/recall.
- **Human check of 300 MM-CAD:B models** (2 annotators on 50 for agreement): volume extent, sign, class, description.
- Classes with precision below ~90% are dropped or merged.

### 5.4 Scale, splits, licences
- MM-CAD:B official split 173,363 / 19,263; **deduplicate** ABC duplicates before use and report the rate.
- Release **labels, descriptions and scripts only**: ABC geometry has no open licence (Onshape terms), MM-CAD
  derivatives are CC BY-NC 4.0.
- Disk: budget ~0.5–1 TB **[verify on 10k models]**.

### 5.5 Multimodal links (per feature)
- **Mesh / point cloud**: triangle → face id from the tessellation; MM-CAD point → nearest B-rep face (same frame).
- **Renders**: face-id image rendered with the recovered camera (fixed iso direction + perspective; per-model framing
  from the bbox). Check per model: silhouette IoU with the MM-CAD render ≥ 0.98, else the model's image links are
  dropped. Feature mask = union of its faces' visible pixels; occluded features get an empty mask, not a wrong one.
- **Sketches**: same camera; each stroke pixel → nearest projected B-rep edge (visible edges only); feature strokes =
  strokes on the feature's boundary edges. Hand-drawn wobble → distance tolerance, measured on traced sketches.
- **Captions**: phrase linker (count + type + qualifiers + size/position words; links only when unique). Then
  **rewrite**: an LLM writes a feature-complete caption from the engine output (all volumes, terms, counts, key
  dimensions), with each phrase carrying the id of its feature; numbers and counts are re-parsed and checked against
  the engine. The original caption is kept; disagreements are reported (e.g. "24 teeth" vs 25 in the geometry).

### 5.6 Where to start: per-family evaluation
`family_report.py`, per part family (title head noun, 117 families; 11 super-families):
share of faces Quiddity leaves unexplained, share of faces inside a volumetric instance (removed / added / modifier),
instances per model, share with rotational patterns, caption phrases per model and link rate; plus, on a stratified
sample (~100 models per family), volume pass rates per method and silhouette IoU of the camera fit.
Preliminary (5k models, 11 Dec): turned parts (bushing, collar, sleeve, disc, shaft) and plates are most ready;
gears are low only because teeth were not instances yet (fixed by pattern units); housings / enclosures / panels have
the weakest caption links. Final ranking after the full 192k Quiddity run.
Qualitative check per family: the shared viewer (`docs/Jyothish/viewer`) shows segmented meshes; it stays a viewer only.

## 6. Model

Input: point cloud or mesh (main setting); B-rep optional.

- **Backbone**: Point Transformer V3 / sparse voxel U-Net (Pointcept; PTv3 object checkpoint from SAMPart3D as init),
  or the MM-CAD point-cloud encoder if it gives per-point features **[verify]**.
- **Active sites**: surface voxels dilated by r plus the visual hull, so empty space (removed volumes) can be labelled.
- **Volume decoder**: query-based mask decoder (Mask2Former-style) over voxels; Hungarian matching to GT volumes. Each
  query outputs:
  - a voxel mask and a **sign** (added / removed);
  - an **embedding** used for clustering, trained **without the reference classes**:
    - self-supervised positives: the same volume under rigid motion, remeshing, resampling and noise (→ P1 rigid
      invariance by construction);
    - text alignment (CLIP-style) to the volume's **grounded caption phrase** and paraphrased description, via the
      MM-CAD text encoder **[verify access]** or an open sentence encoder as fallback;
    - no congruence or taxonomy labels enter this loss; whether same-spec volumes end up together is then a real test;
  - a **description**: L1/L2 by classification; L3 numbers by regression heads (diameter, depth, axis) filled into the
    template; plus a small text decoder (conditioned on the query feature) trained on the grounded caption phrases for
    free-text output.
- **Clustering at test time**: HDBSCAN on query embeddings across the whole test set → discovered classes, no fixed
  class count; hierarchical (semantic → congruence) by two distance thresholds.

Compute: RTX 5070 Ti 16 GB is enough for PTv3 + mask decoder at 128³ with small batches **[verify]**. SegviGen
(needs ≥24 GB, no training code) is a zero-shot segmentation baseline only.

## 7. Evaluation

| Output | Metric |
|---|---|
| Segmentation | per-volume IoU, AP over volumes (AP50/AP75), Panoptic Quality, sign accuracy |
| Description | L1/L2 class accuracy; L3 parameter error (mm, relative); axis angle error; free text: grounding accuracy (phrase → volume IoU > 0.5) and caption-retrieval recall; BLEU/CIDEr secondary |
| Clustering (independent of training) | (a) **MM-CAD P1–P3**: rigid invariance, arrangement sensitivity, cross-model consistency, rank correlation with congruence distance d; (b) **human-checked set**: annotators mark pairs of volumes same/different kind → pairwise precision/recall; (c) **MM-CAD:A sources with their own class labels** (MCB, CADNET, ESB): do volume-class histograms predict the model's class (linear probe)?; (d) NMI / ARI vs the reference classes, reported last and labelled as agreement with the rule-based reference |
| Downstream | text → volume retrieval ("find all M6 counterbores") across the dataset; recall@k |

**Test sets**
1. MM-CAD:B human-checked (300 models) — main.
2. MFInstSeg / MFCAD++ test as meshes — cross-domain, exact GT.
3. MM-CAD:A geometry-only sources (MCB, CADNET, ESB) — qualitative clustering and per-class reporting (from the 9 Dec plan).
4. Robustness: remeshing, decimation, noise, simulated scans — where B-rep tools cannot run.

**Baselines**
| Task | Baselines |
|---|---|
| Segmentation | P3-SAM, SAMPart3D, PartField, SegviGen (zero-shot, and fine-tuned where feasible); PTv3 trained on synthetic MFCAD++; B-rep upper bound: AAGNet / BRepFormer trained on our labels, lifted to volumes; history-free negative-space partition (MM-CAD appendix) |
| Description | template from rule-based Quiddity on the true B-rep (reference); VLM captioning of highlighted renders |
| Clustering | MM-CAD motif tokenizer; k-means / HDBSCAN on PartField or P3-SAM part features; MM-CAD joint encoder on cropped volume point clouds |

Licences: P3-SAM excludes EU/UK/South Korea **[check affiliation]**; PartField non-commercial.

**Ablations**: volumes vs surface-only; label filters on/off; contrastive vs text-aligned embedding; training-set size
(1k → 10k → 170k); synthetic vs real training data; dilation radius; grid resolution.

## 8. Timeline (12 weeks)

| Week | Dates | Work | Exit |
|---|---|---|---|
| 1 | 14–20 Dec | Task spec + 10 hand-worked examples (advisor sign-off); taxonomy; removed/added volumes on 100 dev models | spec signed off |
| 2 | 21–27 Dec | Engine on MFInstSeg/MFCAD++ → label precision; descriptions (L1–L3); 10k MM-CAD:B run | **G1** |
| 3 | 28 Dec–3 Jan | Human check of 300 models; dedup + splits; congruence classes | test set v1 |
| 4 | 4–10 Jan | Full MM-CAD:B run; zero-shot segmentation and clustering baselines | baseline tables |
| 5–6 | 11–24 Jan | Main model (10k → full): masks + sign + description heads + embedding | **G2** |
| 7 | 25–31 Jan | Clustering evaluation (NMI/ARI, P1–P3, d correlation); B-rep upper bound; cross-domain | |
| 8 | 1–7 Feb | Ablations, scaling curve, robustness, retrieval demo | all numbers |
| 9 | 8–14 Feb | Figures, failure analysis; start writing | |
| 10–11 | 15–28 Feb | Full draft; internal review | |
| 12 | 1–5 Mar | Polish, supplementary (dataset card, licences), submit | |

**Gates**
- **G1 (27 Dec)**: label precision ≥ ~90% on kept classes, volume checks pass on ≥95% of records. Else restrict to
  holes, pockets, slots, steps, bosses.
- **G2 (24 Jan)**: model beats zero-shot segmenters on volume AP and the motif-tokenizer / PartField-feature baselines on
  clustering NMI and P3. Else move to NeurIPS 2027.

## 9. Reviewer objections

| Objection | Answer |
|---|---|
| "The model just imitates Quiddity" | Works without a B-rep (Quiddity can't); scored on human labels and MFInstSeg GT; clustering is learned and scored on P1–P3, which Quiddity does not provide |
| "Rule-based generalises better" (Schütte et al.) | On B-rep input, agreed; we target inputs where rules can't run, and dataset-scale class discovery |
| "Descriptions are just templates" | Two kinds, named honestly: parametric (exact, scored by parameter error) and grounded free text from MM-CAD captions (scored by phrase → volume grounding) |
| "Clusters just recover your taxonomy" | Embedding never sees taxonomy or congruence labels; scored first on P1–P3, human same/different pairs and MM-CAD:A class labels; clusters that split or merge taxonomy classes are reported |
| "Volume decomposition is not unique" | Removed: maximal volumes; added: defeaturing rule with a closed-solid check; ambiguous cases excluded and counted; human check rates extent; added and removed scored separately |

## 10. Risks

| Risk | Mitigation |
|---|---|
| Quiddity precision low on some classes | per-class gate; drop/merge |
| Added volumes harder to close than removed ones | start with removed + bosses/pads; report coverage |
| MM-CAD encoders/history not usable per volume | fall back to own contrastive embedding and text-only alignment |
| Scooped (fast area: BRepFacetGen Dec 2026, TRELLIS.2 part models) | weekly arXiv check; descriptions + class discovery + volumes together are hard to copy |
| Disk, compute, holidays | data disk; gates; NeurIPS fallback |

## 10b. Week-1 decisions (unknowns, with fallbacks)

| Unknown | If available | If not |
|---|---|---|
| Operation history in MM-CAD:B | cross-check feature counts → high-confidence subset | rely on Quiddity + MFInstSeg precision + human check |
| MM-CAD encoder checkpoints usable on single volumes | text alignment in MM-CAD's space; clustering baseline | open sentence encoder for text; own geometry encoder |
| MM-CAD taxonomy tree structure | attach feature classes under it | own hierarchy, mapped to MFInstSeg |
| Captions mention features often enough for grounding | grounded free text as planned | VLM captions of highlighted renders as the free-text source |
| Advisor sign-off on task + 10 examples | proceed | adjust definitions before any large run |

## 11. Next steps (this week)
1. Write the one-page task spec with 10 hand-worked examples (volumes, descriptions, classes); advisor sign-off.
2. Resolve the §10b unknowns: operation history, encoder checkpoints, taxonomy tree; count how many captions mention
   features (holes, slots, bosses …) on 1k models to size the grounding data.
3. Taxonomy table and description templates; removed-volume script for holes on the dev models.
4. Download MFInstSeg; run Quiddity on its test split → first label-precision numbers.
5. Confirm the ICCV 2027 deadline and whether your affiliation can use P3-SAM.

## Sources
- MM-CAD paper https://ed.iitm.ac.in/~raman/agcl/MMCAD.pdf · project https://exanos.github.io/MMCAD · data https://huggingface.co/datasets/exanos/MMCAD
- ICCV 2027 https://iccv.thecvf.com/ · deadline trackers https://www.getpaperpilot.com/deadlines/iccv-2027.html , https://www.opencurious.com/ai-conference-deadlines/iccv-2027
- STEP-Parts https://arxiv.org/abs/2604.14927 · BRepFacetGen https://arxiv.org/abs/2612.03899 · FeatureFox https://arxiv.org/abs/2604.26770
- BRepMAE https://arxiv.org/abs/2602.22701 · UV-Net https://arxiv.org/abs/2006.10211 · Schütte et al. https://arxiv.org/abs/2610.13466
- Split-and-Fit https://arxiv.org/abs/2406.05261 · CADOps-Net https://arxiv.org/abs/2208.10555 · BRepNet https://arxiv.org/abs/2104.00706
- P3-SAM https://arxiv.org/abs/2509.06784 · SegviGen https://arxiv.org/abs/2603.16869 · Find3D (ICCV 2025) https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_Find_Any_Part_in_3D_ICCV_2025_paper.pdf
- Quiddity https://github.com/pzfreo/quiddity · MFInstSeg/AAGNet https://github.com/whjdark/AAGNet · ABC https://deep-geometry.github.io/abc-dataset/
