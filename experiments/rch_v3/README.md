# RCH v3 — Content-Realizable Collaborative Hierarchy

Source snapshot for multimodal semantic ID tokenization and generative recommendation.
This directory is **separate** from the repository's pre-existing v2 code and experiments.

## Structure

- `data/`, `embeddings/`: data preparation and content embedding loaders
- `teacher/`: content-realizable collaborative hierarchy construction
- `tokenizer/`, `sid/`: RQ tokenizer, alignment, and item SID generation
- `recommender/`: T5-based model, training, and evaluation
- `scripts/`: stage entry points
- `configs/`: run configurations
- `experiments/`: baselines, ablations, and analysis
- `results_summary/`: compact run reports (not training artifacts)

## Experiments

- `rch_musical_e300`: proposed full RCH
- `cid_style_musical_e300`: independent SVD + recursive K-means CID-style baseline (not exact paper reproduction)
- `pure_tree_musical_e300`: RCH teacher tree paths used directly as SIDs (ablation)
- `rq_only_musical_e300`: tokenizer with tree loss disabled (ablation)
- `rch_no_prefix_musical_e300`: tokenizer without hard-prefix conditioning (ablation)
- `rch_g1_guidance` and `rch_g2_guidance`: guidance-weight experiments

## Reproduction

From this `rch_v3` directory, install requirements and provide Amazon interactions
and aligned CLIP embeddings at the **project-relative** locations in `configs/`.
Data arrays, per-item SID files, fitted routers, checkpoints, and complete interaction
files are intentionally excluded from Git. Full reproduction requires those inputs.

Typical training sequence (select the GPU available on your machine):

    python scripts/prepare_data.py --config configs/musical_e300.yaml --gpu 0
    python scripts/build_teacher.py --config configs/musical_e300.yaml --gpu 0
    python scripts/train_tokenizer.py --config configs/musical_e300.yaml --gpu 0
    python scripts/generate_sid.py --config configs/musical_e300.yaml --gpu 0
    python scripts/train_recommender.py --config configs/musical_e300.yaml --gpu 0
    python scripts/evaluate.py --config configs/musical_e300.yaml --gpu 0

The stand-alone experiment scripts may use CLI `--root` and require prepared
RCH outputs. Check their `--help` output before running. Verify dependencies and
stage compatibility in a new environment; this is a source snapshot, not a full
containerized reproduction package.

## Experimental interpretation

Musical `cid_style` differs from RCH both in tree building and in identifier
construction; the direct RCH tree-as-SID test is a distinct internal ablation.
Results from distinct training environments may require additional reproduction checks.
