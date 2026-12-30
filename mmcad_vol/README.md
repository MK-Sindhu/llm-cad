# mmcad_vol: volumetric feature segmentation, descriptions and class discovery on MM-CAD

Research code for the plan in `../docs/PLAN_ICCV2027.md`. Separate from `../docs/Jyothish/` (that is only a viewer).

## Setup

```bash
python3 -m venv --without-pip .venv                      # this machine has no python3-venv/ensurepip
pip3 --python .venv/bin/python install quiddity huggingface_hub datasets trimesh rtree scikit-learn cadquery-ocp gdown
```

## Layout

```
data_engine/
  caption_features.py   feature mentions in MM-CAD:B captions (sizes the grounding data)
  run_quiddity.py       Quiddity over a folder of STEP files (parallel, timeout, resumable)
  taxonomy.py           Quiddity family -> class, sign (removed/added/modifier/...), MFInstSeg class
  removal_volumes.py    hole volumes built from the B-rep faces, with checks
  descriptions.py       L1/L2/L3 parametric descriptions
  records.py            resolve Quiddity records into clean feature instances (dedupe, aliases, ring grooves, abstain)
  eval_labels_mfinst.py label quality vs MFInstSeg ground truth
tools/
  make_examples.py      worked examples for the task spec (../docs/TASK_SPEC.md)
data/                   (not in git) mmcad_meta/, dev_step/ (MM-CAD:B shard 0, 2,475 STEP), raw/
out/                    (not in git) quiddity/, volumes/, caption_features/
```

## Week-1 commands (dev set = MM-CAD:B STEP shard 0)

```bash
.venv/bin/python data_engine/caption_features.py
.venv/bin/python data_engine/run_quiddity.py --step data/dev_step --out out/quiddity
.venv/bin/python data_engine/removal_volumes.py --step data/dev_step --quiddity out/quiddity/json --out out/volumes
.venv/bin/python data_engine/descriptions.py out/quiddity/json/1012.json
# MFInstSeg check (1,000 random test models in data/mfinst_step)
.venv/bin/python data_engine/run_quiddity.py --step data/mfinst_step --out out/quiddity_mfinst
.venv/bin/python data_engine/removal_volumes.py --step data/mfinst_step --quiddity out/quiddity_mfinst/json --out out/volumes_mfinst
.venv/bin/python data_engine/eval_labels_mfinst.py
.venv/bin/python tools/make_examples.py --uids 1657 1036 1238 1012 2442 1527 1043 2258 2388 1698
```

Licences: release labels/descriptions/scripts only. ABC geometry (Onshape terms) and MM-CAD derivatives (CC BY-NC 4.0)
are not redistributed.
