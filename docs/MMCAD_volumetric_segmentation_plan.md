# MM-CAD volumetric segmentation: project notes

Last updated: 2026-12-09
Target: ICCV 2027 (deadline projected around 8 March 2027; official call not yet published)

## 1. Goal

Given a CAD solid, recover the volumes that each construction feature added or removed
(for example a cube, plus the cylinder cut from it), each with:

- a sign: added or removed
- a type: extrude, revolve, cut, hole, and so on
- a cross-model class identity: the same kind of hole gets the same class in every model

Second paper, later: part correspondence across modalities (B-rep, point cloud, and others).

Status of this definition: proposed, not yet confirmed with advisor.

## 2. Why this is the right next step after MM-CAD

From Section 8 of the MM-CAD technical appendix ([MM-CAD paper](https://ed.iitm.ac.in/~raman/agcl/MMCAD.pdf), [project page](https://exanos.github.io/MMCAD)):

- A surface-based baseline already exists: the motif tokenizer covers 65.4% of faces
  across 177,514 models. Freeform-heavy models leave over 80% of faces untokenized.
- The authors' own lesson: a surface feature is the residue of a volumetric operation,
  so its boundary cannot be found from local surface evidence.
- "Volumetric decomposition" is listed as an untested candidate direction.
- Evaluation bar they set: rigid invariance (P1), arrangement sensitivity (P2),
  cross-model consistency (P3), judged by rank correlation with the congruence distance d.

## 3. Closest prior work

| Work | What it does | How we differ |
|---|---|---|
| [BRepNet](https://arxiv.org/abs/2104.00706) / Fusion 360 Gallery segmentation | Per-face labels by modeling operation, 35,858 models | Surface only, no volumes |
| [CADOps-Net](https://arxiv.org/abs/2208.10555) | Operation type and construction step per face | Surface only, small data |
| [STEP-Parts](https://arxiv.org/abs/2604.14927) (2026) | Deterministic geometric instance labels from STEP | No construction history |
| [Split-and-Fit](https://arxiv.org/abs/2406.05261) | Partition volume space, fit one primitive per cell | Aimed at B-rep reconstruction |
| MM-CAD motif tokenizer ([paper](https://ed.iitm.ac.in/~raman/agcl/MMCAD.pdf), [project](https://exanos.github.io/MMCAD)) | Recurring face groups, exact matching | Surface only, 65.4% coverage |
| [P3-SAM](https://arxiv.org/abs/2509.06784) (Tencent Hunyuan, 2025) | Native 3D point-promptable part segmentation, PTv3 backbone, trained on about 3.7M models | Generic surface parts, class-agnostic, not CAD features, no removed volumes |
| [SAMPart3D](https://arxiv.org/abs/2411.07184) (2024) | Zero-shot multi-granularity part segmentation distilled from 2D features | Same as above; slow per object |
| [quiddity](https://github.com/pzfreo/quiddity) | Rule-based feature recognition from STEP alone, 50+ feature families, JSON with faces per feature | Needs a clean B-rep; outputs face sets, not volumes; not learned |

Gap: volume-level, signed, feature-level segmentation of CAD shapes that works without a B-rep
(point cloud, mesh, scan), with cross-model class identity.

Positioning after adding these three: generic part segmenters (P3-SAM, SAMPart3D) do not know
CAD features, and CAD feature recognisers (quiddity) need the B-rep. The paper sits between them:
a promptable, native-3D segmenter for CAD feature volumes, trained on labels generated from MM-CAD.

### 3.1 quiddity as a label source

- Reads STEP directly, no CAD system or feature tree needed, so it avoids the Onshape replay risk.
- Reported on the 9,375-model MFInstSeg test split (v0.5.1): overall recall 77%, false positives 14%;
  holes 96% recall, fillets 87%, pockets 85%, chamfers 54%. About 73 ms per part.
- `face_accounting` marks unexplained faces, which gives a per-model confidence signal.
- Cross-check: feature counts from the Onshape operation sequence versus quiddity's records.
  Keep models where the two agree as high-confidence labels.
- Caveats: young project (v0.5.5, many open issues), benchmark is synthetic machining parts,
  real ABC parts will score lower. Apache-2.0 licence.

## 4. Data: what is amenable

### 4.1 MM-CAD:A by source

| Source | Models | Labelled classes | Design history | Use |
|---|---|---|---|---|
| DeepCAD | 3,557 | none | Yes | History-supervised |
| Fusion360 | 2,026 | none | Yes | History-supervised |
| CADParser | 1,561 | none | Yes | History-supervised |
| MCB | 14,399 | 68 | No | Geometry-only test, per-class reporting |
| CADNET | 943 | 40 | No | Geometry-only test |
| ESB | 862 | 45 | No | Geometry-only test |
| IFCNetCore | 1,678 | 20 | No | Skip (building elements) |
| ShapeNet | 2,200 | 55 | No | Skip (generic) |
| ModelNet | 1,399 | 40 | No | Skip (generic) |
| Thingi10K | 3,377 | none | No | Skip (generic or organic) |
| PSB | 1,814 | 161 | No | Skip (generic) |

Only 7,144 of 33,816 models (21%) carry history. MM-CAD:A is a test bed;
training signal comes from MM-CAD:B.

### 4.2 MM-CAD:B by feature type (the 12 parsed BTMFeature types)

| Feature type | Amenable | Treatment |
|---|---|---|
| Extrude, Revolve, Boolean | Yes | One signed volume each |
| Pattern, Mirror | Yes | Repeated instances of one volume |
| Sweep, Loft | Hard | Valid volumes, but freeform |
| Fillet, Chamfer | Modifier | Separate label or ignore |
| Shell | No | Not an add or remove volume |
| Import | No | No history to recover |
| Sketch | n/a | Input to other features |

Working rule: a model is amenable if it has at least two volume features
and no Shell, Import or Loft.

### 4.3 MM-CAD:B by application domain (10 of 46 shown in the appendix)

Judgement from keywords, to be replaced by real counts (see step 2 below).

- Best: Structural Brackets, Linear Motion, Robotics & Automation, Optical Components
- Mixed: Fluid Systems, Gears & Drives, Electronics Enclosures
- Poor: Fasteners & Spacers, Medical Devices, Additive Manufacturing

### 4.4 What the public release contains (exanos.github.io/MMCAD)

- Dataset: Hugging Face `exanos/MMCAD`, configs `mmcad_a` and `mmcad_b`, keyed by a global `uid`.
  Assets are located through `*_archive` and `*_member` columns; large modalities are tar shards.
- MM-CAD:B: STEP B-rep (192,625), point clouds with normals, three-level captions, ISO and top
  renders, contour sketches, 129,679 photoreal images. Split 173,363 train / 19,263 validation.
- MM-CAD:A: renders, point clouds, meshes, sketches, 22,684 human text annotations.
- Taxonomy tree: `mmcad_b/taxonomy` on Hugging Face. Checkpoints: `checkpoints` (joint model
  plus sketch and image encoders).
- Code: github.com/exanos/MMCAD (MIT), includes `taxonomy/` and `inference.py`.
- Licence: annotations CC BY-NC 4.0; geometry stays under ABC/Onshape and source-dataset terms.

Not confirmed on the project page (check the Hugging Face file list or ask the authors):

- FeatureScript YAML or parsed operation sequences
- Motif vocabulary, per-model token decompositions, 43-d descriptors
- The 46-domain YAML

```python
from datasets import load_dataset
b = load_dataset("exanos/MMCAD", "mmcad_b", split="train")
```

## 5. Process

| # | Step | Output | Target |
|---|---|---|---|
| 1 | Fix task definition, 10 hand-worked examples | One-page spec, advisor sign-off | This week |
| 2 | Count feature types per model and per domain from the FeatureScript YAML | Amenability table with real numbers | This week |
| 3 | Label pilot on 1,000 models: run quiddity on the STEP files, cross-check against operation sequences | Share of models with agreeing, mostly-explained labels (go/no-go) | Weeks 1-2 |
| 3b | Zero-shot P3-SAM and SAMPart3D on the same 1,000 models | Motivating comparison: do generic segmenters find holes, pockets, slots? | Weeks 1-2 |
| 4 | Build volumes from each feature's face set (close the removed or added region); Onshape replay only as a fallback | Signed, typed volumes | Weeks 1-2 |
| 5 | Canonicalise: merge split features, drop no-ops, order-independent labels | Stable labels | Weeks 3-5 |
| 6 | Hand-check about 200 models | Error rate under about 10% | Weeks 3-5 |
| 7 | Scale up; transfer labels to B-rep faces, point clouds, occupancy grid | Dataset and splits | Weeks 3-5 |
| 8 | Metrics and baselines | Numbers for baselines | Week 6 |
| 9 | Main model: existing encoders plus query-based volume-mask decoder | Trained model | Weeks 6-9 |
| 10 | Ablations, cross-dataset test, downstream experiment | Result tables | Weeks 10-12 |
| 11 | Writing (start figures in week 8) | Submission | Week 13 |

Go/no-go at step 3: if fewer than about half the models get agreeing labels,
restrict to the best feature families (holes, pockets, fillets) or move to a later deadline.

## 6. Baselines and metrics

Baselines:

- P3-SAM and SAMPart3D, zero-shot and fine-tuned on our labels
- quiddity on the B-rep (upper reference when a clean STEP exists)
- BRepNet and CADOps-Net face predictions lifted to volumes
- History-free negative-space partition (the appendix's own suggestion)
- MM-CAD motif tokenizer
- Simple point-cloud model

Metrics:

- Per-volume IoU
- Average precision over volumes
- Sign and type accuracy
- Rank correlation with congruence distance d, stratified by unit size

## 7. Model sketch

- Input: point cloud or mesh as the main setting (B-rep optional)
- Output: a set of volume masks over a 3D occupancy field, each with sign and type
- Training: Hungarian matching between predicted and ground-truth volumes
- Option to evaluate: start from the P3-SAM design (point prompt, PTv3 features, mask heads,
  IoU head) and adapt it to feature volumes instead of surface parts

## 8. Open risks

- Novelty: rule-based recognition already reaches 96% recall on holes from a clean B-rep.
  The learned method must win where no B-rep exists, or on volumes and cross-model identity.
- Label quality: quiddity labels are themselves imperfect (77% overall recall on MFInstSeg).
  Models trained on them inherit its blind spots unless cross-checked with the operation sequence.
- P3-SAM code and weights: availability and licence not yet verified.
- Replay (now a fallback): histories are ABC FeatureScript YAML (feature definitions, not
  per-step geometry). Extracting volumes that way needs the Onshape API or a re-implementation.
- Non-uniqueness: one shape can come from many feature trees; canonicalisation must handle it.
- Timeline: 13 weeks is tight for label pipeline plus model.
- Number to verify before citing: Flash-routed count is 81,503 in appendix Section 3.2
  but 81,451 in Table 9.

## 9. Status

| Item | Status |
|---|---|
| Task definition | Proposed, awaiting confirmation |
| Related-work positioning | First pass done |
| Class and amenability analysis | Done from paper and appendix; real counts pending |
| Feature-type counting script | Not started |
| Replay pilot | Not started |
| Label extraction, canonicalisation, model | Not started |

## 10. Next actions

- [ ] Confirm task definition with advisor
- [ ] Collect sample FeatureScript YAML files and the 46-domain YAML
- [ ] Write the feature-type counting script
- [ ] Install quiddity, run it on 20 MM-CAD:B STEP files, inspect records and face_accounting
- [ ] Check whether P3-SAM code and weights are released; run it on the same 20 models
- [ ] Compare the two outputs side by side (first motivating figure)

## Sources

- MM-CAD paper: https://ed.iitm.ac.in/~raman/agcl/MMCAD.pdf
- MM-CAD technical appendix (Additional materials PDF)
- P3-SAM: https://arxiv.org/abs/2509.06784
- SAMPart3D: https://arxiv.org/abs/2411.07184
- quiddity: https://github.com/pzfreo/quiddity
