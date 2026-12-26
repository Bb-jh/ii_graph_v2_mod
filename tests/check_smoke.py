"""Verify the finished smoke artifacts against pipeline invariants."""
import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from recommender.evaluate import histories
from recommender.train import examples
from scripts._stage import STAGES, config, read, ready, write
from tokenizer.train import code_stats


def check_sids(out, cfg):
    assert ready(out, "generate_sid"), "generate_sid"
    data = read(out / "events.json")
    sids = read(out / "item2sid.json")
    assert set(sids) == set(data["items"])
    values = {tuple(value) for value in sids.values()}
    assert len(values) == len(sids) and all(len(value) == 5 for value in values)
    quality = code_stats(np.asarray(list(sids.values()))[:, :-1], cfg["tokenizer"]["codewords"])
    thresholds = cfg["smoke_checks"]
    assert quality["perplexity"][0] > thresholds["min_level1_perplexity"], quality
    assert quality["collision_rate"] < thresholds["max_collision_rate"], quality
    return sids, quality


def check(out, cfg):
    for stage in STAGES:
        assert ready(out, stage), stage
    data = read(out / "events.json")
    groups = [set(data[key]) for key in ("U1", "U2", "U3")]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 2000
    items = [set(data[key]) for key in ("fit", "item_val", "cold")]
    assert sum(map(len, items)) == len(set.union(*items)) == len(data["items"])
    train, valid, test = (set(map(tuple, data[key])) for key in ("train", "valid", "test"))
    assert len(train | valid | test) == len(train) + len(valid) + len(test)
    fit, item_val, cold = items
    assert {item for _, item, _ in train}.isdisjoint(cold)
    for group, users in zip(("U1", "U2"), groups):
        expected = len({(u, i) for u, i, _ in train if u in users})
        assert read(out / "teacher_summary.json")["train_event_counts"][group] == expected
    assert set(read(out / "item_paths.json")) == {data["items"][i] for i in fit}
    with np.load(out / "content.npz") as content:
        assert set(content.files) == {"text", "image"}
    log = read(out / "tokenizer_log.json")
    assert log["model_inputs"] == ["text", "image"]
    assert log["interaction_rows_used"] == log["cold_reconstruction_items"] == 0
    assert log["warm_reconstruction_items"] == len(fit | item_val)
    assert len(log["epochs"]) == 2 and all(math.isfinite(epoch["tree_loss"]) for epoch in log["epochs"])
    recommender = read(out / "recommender_log.json")
    assert recommender["cold_training_events"] == 0
    assert recommender["train_examples"] == len(examples(histories(data)))
    sids, quality = check_sids(out, cfg)
    thresholds = cfg["smoke_checks"]
    metrics = read(out / "metrics.json")
    assert quality == {key: metrics["collisions"][key] for key in quality}
    assert metrics["checkpoint_selection"]["warm_valid_targets"] == recommender["validation"]["sampled_warm_users"]
    assert metrics["seed"] == cfg["seed"]
    assert metrics["cold_test"]["count"] == sum(i in cold for _, i, _ in test)
    assert metrics["warm_test"]["count"] + metrics["cold_test"]["count"] == len(test)
    write(out / "smoke_checks.json", {
        "stages_complete": len(STAGES), "users": 2000, "items": len(sids),
        "split_intersections": 0, "heldout_training_events": 0, "cold_training_events": 0,
        "tokenizer_behavior_inputs": 0, "finite_tree_loss": True, "duplicate_sids": 0,
        "sid_token_count": 5, "sid_prefix_quality": quality, "quality_thresholds": thresholds,
        "valid_anchor_ratios": [e["valid_anchor_ratios"] for e in log["epochs"]],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "smoke.yaml")
    parser.add_argument("--sid-only", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    out = ROOT / cfg["results_dir"] / cfg["dataset"] / cfg["run"]
    if args.sid_only:
        sids, quality = check_sids(out, cfg)
        print(f"SID checks passed for {len(sids)} items: {quality}")
    else:
        check(out, cfg)
        print("Smoke artifact checks passed")
