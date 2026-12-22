"""Evaluate chronological holdouts against the eligible catalog."""
from collections import defaultdict
import math

import torch

from recommender.model import Catalog, PAD, Trie, beam_search, build_model, pad
from scripts._stage import read, write


def histories(data):
    by_user = defaultdict(list)
    for user, item, time in data["train"]:
        by_user[user].append((time, item))
    return {user: [item for _, item in sorted(rows)] for user, rows in by_user.items()}


@torch.inference_mode()
def ranks(model, catalog, trie, rows, warm_histories, cfg, device):
    model.eval()
    settings = cfg["recommender"]
    batch = settings["eval_batch_size"]
    length = cfg["tokenizer"]["levels"] + 1
    assigned = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        inputs = pad([catalog.history(warm_histories.get(u, []), settings["history"]) for u, _, _ in chunk],
                     PAD, device)
        predictions = beam_search(model, inputs, trie, settings["beam"], length)
        for prediction, (_, item, _) in zip(predictions, chunk):
            assigned.append((item, prediction.index(item) + 1 if item in prediction else None))
    return assigned


def metrics(rows, cutoffs):
    result = {"count": len(rows)}
    for cutoff in cutoffs:
        found = [rank for _, rank in rows if rank is not None and rank <= cutoff]
        result[f"HR@{cutoff}"] = result[f"Recall@{cutoff}"] = len(found) / len(rows) if rows else None
        result[f"NDCG@{cutoff}"] = sum(1 / math.log2(rank + 1) for rank in found) / len(rows) if rows else None
    return result


def execute(cfg, out, device):
    torch.set_num_threads(cfg["threads"])
    data = read(out / "events.json")
    catalog = Catalog.build(data["items"], read(out / "item2sid.json"), cfg)
    model = build_model(cfg, catalog).to(device)
    model.load_state_dict(torch.load(out / "recommender.pt", map_location=device, weights_only=True))
    predicted = ranks(model, catalog, Trie(catalog, range(len(data["items"]))), data["test"],
                      histories(data), cfg, device)
    cold = set(data["cold"])
    report = {
        "seed": cfg["seed"], "dataset": cfg["dataset"], "run": cfg["run"],
        **{name: metrics([(item, rank) for item, rank in predicted if (item in cold) == is_cold],
                          cfg["evaluation"]["cutoffs"])
           for name, is_cold in (("warm_test", False), ("cold_test", True))},
        "checkpoint_selection": read(out / "recommender_log.json")["best"],
        "teacher_summary": (
        read(out / "teacher_summary.json")
        if (out / "teacher_summary.json").exists()
        else None
    ),
        "collisions": (
        read(out / "collisions.json")
        if (out / "collisions.json").exists()
        else None
    ),
    }
    write(out / "metrics.json", report)
