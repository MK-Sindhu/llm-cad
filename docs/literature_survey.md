# Literature survey: volumetric feature segmentation of CAD shapes

Last updated: 2026-12-09
Companion to `MMCAD_volumetric_segmentation_plan.md`

## 0. Scope and status

Question the survey answers: what already exists for decomposing a CAD shape into the
volumes its construction features added or removed, and where is the gap?

Status: first pass, built from abstracts, project pages and search snippets, not from
full-text reading. About 50 works across seven areas. Before citing any of them in the
paper, read the full text and confirm venue and numbers.

Legend for the "Checked" column:

- `web`: found and read (abstract or page) during this pass; link given
- `mem`: listed from general knowledge of the field, not re-checked; verify before citing

## 1. Learned segmentation and feature recognition on B-reps

Input is a clean B-rep. Output is a label per face, sometimes grouped into instances.

| Work | Year, venue | What it does | Checked |
|---|---|---|---|
| UV-Net | 2021, CVPR | UV-grid face and edge features plus GNN; classification and face segmentation | mem |
| BRepNet | 2021, CVPR | Topological convolution on coedges; releases Fusion 360 Gallery segmentation set (35,858 models, labels by modeling operation, additive and cut variants) | web: https://arxiv.org/abs/2104.00706 |
| MFCAD / MFCAD++ and Hierarchical CADNet | 2020-22, CAD | Synthetic machining-feature sets; hierarchical graph network | mem |
| BRepGAT | 2023 | Graph attention network for machining-feature segmentation | mem |
| CADOps-Net | 2022, 3DV | Jointly predicts CAD operation type and construction step per face; CC3D-Ops dataset | web: https://arxiv.org/abs/2208.10555 |
| Self-supervised representation learning for CAD | 2023, CVPR | Pretraining on B-reps; few-shot construction-based segmentation on Fusion 360 | web: https://arxiv.org/abs/2210.10807 |
| AAGNet | 2024, RCIM | Attributed adjacency graph; semantic, instance and bottom-face heads; MFInstSeg dataset (24 classes) | web (via citing papers) |
| MFTReNet | 2024 | AAGNet-style, adds inter-feature topological relations; MFTRCAD dataset | web (via citing papers) |
| BRepFormer | 2025, ICMR | Transformer over B-rep geometry and topology; CBF dataset of 20,000 complex models; best reported on MFInstSeg, MFTRCAD, CBF | web: https://arxiv.org/abs/2504.07378 |
| FeatureFox | 2026, arXiv | Panoptic formulation, Panoptic Quality metric; PQ above 0.9 with about 250 training parts versus about 5,000 for AAGNet | web: https://arxiv.org/abs/2604.26770 |
| STEP-Parts | 2026, arXiv | Deterministic topology-aware instance labels from raw STEP, aimed at ABC scale | web: https://arxiv.org/abs/2604.14927 |
| Real-world CAD segmentation benchmark (hole detection) | 2026, arXiv | Human-annotated engineering parts; compares rule-based methods against UV-Net and AAGNet | web: https://arxiv.org/abs/2610.13466 |
| BRepA | 2026, arXiv | Graph-based B-rep pretraining; data-efficient segmentation | web: https://arxiv.org/abs/2611.22903 |
| Brep2Shape | 2026, arXiv | Self-supervised transformer on Bezier-decomposed B-rep entities | web: https://arxiv.org/abs/2602.07429 |
| Hierarchical graph transformer SSL for CAD | 2026, arXiv | Self-supervised B-rep representation for classification, feature recognition, segmentation | web: https://arxiv.org/abs/2603.14927 |
| MM-CAD motif tokenizer | 2026, SGP/CGF | Non-learned recurring face-group vocabulary; 65.4% face coverage | web (appendix) |
| Survey: Geometric Deep Learning for CAD | 2024 | Broad survey; good entry point for sections 1 and 3 | web: https://arxiv.org/abs/2402.17695 |

Takeaways:

- Everything here labels faces. None outputs a closed volume, and removed material is only
  implied by the faces that bound it.
- The field is moving toward instance and panoptic formulations (AAGNet, FeatureFox),
  and toward real-part benchmarks, which show a gap between synthetic and real data.
- Sample efficiency is now a selling point: FeatureFox argues thousands of labelled parts
  are unrealistic in industry. A method that needs 190K labelled models must justify it
  by generality (non-B-rep input, many feature families).

## 2. Rule-based and classical volumetric feature recognition

The idea of treating features as volumes is old in the CAD/CAM literature. This is the
conceptual ancestor of the project and must be cited.

| Work | Year | What it does | Checked |
|---|---|---|---|
| MRSEVs (Material Removal Shape Element Volumes), Regli and Nau | 1994 | Volumetric machining features tied to milling operations | web: https://www.cs.umd.edu/~nau/papers/regli1994feature.pdf |
| Convex-hull / alternating sum of volumes decomposition (Kim) | 1990s | Decompose solid into convex components, map to features | mem |
| Recognition of maximal features by volume decomposition (Woo) | 2002, CAD | Decompose the delta volume (stock minus part) into maximal volumes, then features | web: https://doi.org/10.1016/S0010-4485(01)00080-X |
| Feature-based volume decomposition for hex meshing (Lu, Gadh, Tautges) | 1999-2001 | Recognise decomposition features, cut B-rep into meshable volumes | web: https://www.osti.gov/biblio/751465 |
| Cylindrical-part volume decomposition (Zubair, Abu Mansor) | 2018 | Delta-volume decomposition for turned parts | web: https://link.springer.com/10.1007/s00366-018-0576-8 |
| quiddity | 2026, open source | Rule-based recognition from STEP alone; 50+ families; faces per feature; 77% recall on MFInstSeg test split | web: https://github.com/pzfreo/quiddity |

Takeaways:

- "Delta volume" and "maximal volume" are the established terms. Use them, and frame the
  paper as a learned, data-driven successor that also handles additive volumes.
- Classical methods need an exact B-rep, are restricted to machining, and are brittle on
  intersecting features. None gives cross-model class identity.

## 3. CAD reverse engineering from point clouds, voxels or meshes

Closest in spirit: these recover construction structure without a B-rep.

| Work | Year, venue | Output | Checked |
|---|---|---|---|
| DeepCAD | 2021, ICCV | Generative model over sketch-extrude sequences; dataset of about 178K models | mem |
| Fusion 360 Gallery reconstruction | 2021, SIGGRAPH | 8,625 human sketch-extrude sequences | web (ICLR submission page) |
| Point2Cyl | 2022, CVPR | Per-point extrusion-cylinder instance segmentation, base/barrel labels, then parameters | web: https://arxiv.org/abs/2112.09329 |
| ExtrudeNet | 2022, ECCV | Unsupervised sketch-extrude discovery | mem |
| SECAD-Net | 2023, CVPR | Self-supervised sketch-extrude reconstruction from voxels | web: https://www.arxiv.org/pdf/2303.10613 |
| Point2CAD | 2024, CVPR | Point cloud to surfaces, edges, corners (B-rep-like) | mem |
| Split-and-Fit | 2024, SIGGRAPH | Partition volume space into a Voronoi diagram of primitives, fit one per cell | web: https://arxiv.org/abs/2406.05261 |
| CAD-Recode | 2025, ICCV | Point cloud to CadQuery Python via a small LLM; trained on 1M procedural sequences | web: https://arxiv.org/abs/2412.14042 |
| Point2Primitive | 2025, arXiv | Segments points per extrusion primitive, predicts sketch curves directly | web: https://arxiv.org/abs/2505.02043 |
| Extrusion segmentation strategy for CAD reconstruction | 2026, ISPRS / arXiv | Decomposes CAD models into constituent extrusions to improve reconstruction; notes Point2Cyl cannot determine additive versus subtractive sign | web: https://arxiv.org/abs/2605.08971 |
| BrepGaussian | 2026, arXiv | B-rep from multi-view images via Gaussian splatting with patch segmentation | web: https://arxiv.org/abs/2602.21105 |
| ABRA-CAD | 2026, arXiv | Geometry-guided reconstruction of solids and construction programs | web: https://arxiv.org/abs/2611.37420 |
| cadrille, StepCAD, CADFit | 2025-26 | Multi-modal and mesh-to-CAD program generation | mem (seen in reference lists only) |

Takeaways:

- Point2Cyl is the nearest prior formulation: per-point segmentation into extrusion
  instances. Its limits are the opening for this project: extrusions only, small data
  (DeepCAD, Fusion 360), and the add/remove sign is not predicted.
- The 2026 extrusion-segmentation paper is the most direct competitor found. Read it in
  full first.
- Program-generation methods (CAD-Recode and successors) solve a different problem:
  they output code, not a segmentation of the given shape, and are evaluated by Chamfer
  distance. They are a comparison point only if we derive volumes by executing their code.

## 4. Neural CSG and primitive assembly

Unsupervised decompositions into primitives combined by boolean operations.

| Work | Year, venue | Notes | Checked |
|---|---|---|---|
| CSGNet | 2018, CVPR | Shape to CSG program | mem |
| BSP-Net, CvxNet | 2020, CVPR | Convex decompositions | mem |
| UCSG-Net, CSG-Stump | 2020-21 | Unsupervised CSG trees | mem |
| CAPRI-Net | 2022, CVPR | Quadric primitives assembled by CSG, self-supervised, from points or voxels | web: https://arxiv.org/abs/2104.05652 |
| D2CSG | 2023, NeurIPS | Adds a residual branch for the shape complement, so subtraction is modelled explicitly | web: https://arxiv.org/abs/2301.11497 |

Takeaways:

- These do produce signed volumes, but the primitives are whatever reconstructs the shape
  best. They carry no engineering meaning and no identity across models.
- D2CSG's cover-minus-residual design is the closest existing treatment of removed volume.
  Useful baseline and design reference.

## 5. Primitive surface segmentation of point clouds

| Work | Year, venue | Notes | Checked |
|---|---|---|---|
| SPFN | 2019, CVPR | Supervised primitive fitting, four canonical types | web: https://arxiv.org/abs/1811.08988 |
| ParSeNet | 2020, ECCV | Adds splines; ABCParts benchmark | web: https://arxiv.org/abs/2003.12181 |
| HPNet | 2021, ICCV | Hybrid descriptors plus mean-shift clustering | web: https://arxiv.org/abs/2105.10620 |
| BPNet | 2023, IJCAI | Bezier primitive segmentation, type-free | web: https://arxiv.org/abs/2307.04013 |

Takeaway: these segment surface patches (one plane, one cylinder). A hole is a cylinder
patch plus rims here, the same fragmentation the MM-CAD appendix describes. Useful as a
low-level baseline and as an input feature, not as a competitor.

## 6. Open-world 3D part segmentation

| Work | Year, venue | Notes | Checked |
|---|---|---|---|
| PartNet | 2019, CVPR | Hierarchical part labels on ShapeNet objects | mem |
| PartSLIP, SATR | 2023 | 2D vision-language models lifted to 3D | mem |
| SAMPart3D | 2024 | Zero-shot, multi-granularity, distilled from 2D; slow per object | web: https://arxiv.org/abs/2411.07184 |
| Find3D | 2024 | Text-queryable per-point features; data engine with SAM and Gemini | web: https://arxiv.org/abs/2411.13550 |
| Point-SAM | 2024-25 | Promptable SAM-style model on point clouds | mem |
| PartField | 2025, ICCV | Feed-forward triplane feature field; clustering gives hierarchical parts; features consistent across shapes, enabling co-segmentation and correspondence | web: https://arxiv.org/abs/2504.11451 |
| P3-SAM | 2025, arXiv | Native 3D, point-promptable, PTv3 backbone, about 3.7M training models | web: https://arxiv.org/abs/2509.06784 |
| PartSAM | 2025, arXiv | Promptable, trained on native 3D data; argues 2D-lifted methods are limited to the surface and miss interior structure | web: https://arxiv.org/abs/2509.21965 |

Takeaways:

- "Promptable native-3D part segmentation" is now a crowded idea (P3-SAM, PartSAM,
  Point-SAM). Our contribution cannot be the architecture; it has to be the task
  (CAD feature volumes, signed) and the supervision (MM-CAD labels).
- PartField is the one to watch for the second paper: its features are already consistent
  across shapes and it demonstrates correspondence. It also shows mechanical parts in its
  first figure, so test it on MM-CAD early.
- PartSAM's interior-structure argument is the same motivation as ours from a different
  community. Cite it.

## 7. Datasets

| Dataset | Size | Labels | History | Checked |
|---|---|---|---|---|
| ABC | about 1M | none | Onshape FeatureScript | mem |
| DeepCAD | about 178K | none | sketch-extrude | mem |
| Fusion 360 Gallery (reconstruction / segmentation) | 8,625 / 35,858 | operation per face | sketch-extrude | web |
| CC3D-Ops | tens of thousands | operation type and step per face | partial | mem |
| MFCAD / MFCAD++ | 15,488 / about 59K | machining feature per face, synthetic | no | web / mem |
| MFInstSeg | about 62K (test split 9,375) | 24 machining classes, instances | no | web |
| MFTRCAD, CBF | CBF 20,000 | complex feature labels | no | web |
| ABCParts | about 32K | primitive patch per point | no | web |
| partABC, mmABC | 300K / 1.35M | captions | no | web (MM-CAD appendix) |
| MM-CAD:A / MM-CAD:B | 33,816 / 192,626 | captions, taxonomy, sketches, images | A: 21% of models; B: Onshape | web |

Gap: no public dataset has volume-level, signed feature labels, and none pairs feature
labels with point clouds, sketches and images at this scale.

## 8. Capability matrix

| Family | Input without B-rep | Outputs volumes | Signed (add / remove) | Engineering meaning | Cross-model identity | Real CAD at 100K+ |
|---|---|---|---|---|---|---|
| B-rep face segmentation (sec. 1) | No | No | Partly (cut vs extrude labels) | Yes | Class labels only | Partly |
| Classical volume decomposition (sec. 2) | No | Yes | Remove only | Machining only | No | No |
| Extrusion decomposition (sec. 3) | Yes | Yes (extrusions) | No, or post-hoc | Extrude only | No | No |
| CAD program generation (sec. 3) | Yes | Indirectly | Yes | Sketch-extrude | No | Synthetic |
| Neural CSG (sec. 4) | Yes | Yes | Yes | No | No | No |
| Primitive patches (sec. 5) | Yes | No | No | No | Type only | Yes (ABC) |
| Open-world part segmentation (sec. 6) | Yes | No | No | No | PartField: emergent | Not CAD |
| Target of this project | Yes | Yes | Yes | Yes, many families | Yes | Yes (MM-CAD:B) |

No existing family fills every column. That row is the paper's claim; each "Yes" in it
needs an experiment.

## 9. Read these first

1. Extrusion segmentation strategy (2026): https://arxiv.org/abs/2605.08971
2. Point2Cyl: https://arxiv.org/abs/2112.09329
3. CADOps-Net: https://arxiv.org/abs/2208.10555
4. PartField: https://arxiv.org/abs/2504.11451
5. PartSAM: https://arxiv.org/abs/2509.21965
6. P3-SAM: https://arxiv.org/abs/2509.06784
7. D2CSG: https://arxiv.org/abs/2301.11497
8. FeatureFox: https://arxiv.org/abs/2604.26770
9. Real-world CAD segmentation benchmark: https://arxiv.org/abs/2610.13466
10. Woo, maximal features by volume decomposition: https://doi.org/10.1016/S0010-4485(01)00080-X
11. MM-CAD appendix, Section 8 (the open-problem statement)

## 10. What this changes in the plan

- Terminology: adopt "delta volume" and "maximal volume" from the CAD/CAM literature.
- Sign prediction is a concrete, documented weakness of the nearest method (Point2Cyl).
  Make signed prediction a headline result.
- Evaluate with a panoptic-style metric over volumes, following FeatureFox, alongside IoU.
- Add baselines: Point2Cyl, D2CSG, PartField (clustered), PartSAM if released.
- Include a real-part test, since recent benchmarks show synthetic-to-real gaps.
- Novelty must rest on task and supervision, not on a promptable architecture.

## 11. Not yet covered

- Shape and part correspondence literature (functional maps, co-segmentation), for paper 2
- Query-based 3D instance segmentation (Mask3D family) and occupancy networks, for the model
- B-rep generation (BrepGen and successors), only relevant as pretraining
- Assembly-level segmentation and mate prediction
- Full-text reading and number verification for every `mem` and snippet-level entry
- A citation-graph pass (papers citing Point2Cyl, CADOps-Net, AAGNet) for 2026 work missed here
