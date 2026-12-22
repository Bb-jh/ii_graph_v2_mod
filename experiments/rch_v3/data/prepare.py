"""Temporal holdouts and content-only feature artifacts."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import DataConfig
from data_loader import load_category
from embeddings.precomputed import load_precomputed
from scripts._stage import ROOT, write


def inputs(cfg):
    category = cfg["dataset"]
    location = ROOT / cfg["data"]["interactions"].format(dataset=category)
    files = [location / f"{part}.jsonl" for part in ("train", "valid", "test")] if location.is_dir() else [location]
    for path in files:
        loader = DataConfig(raw_data_dir=path.parent, interaction_file_template=path.name)
        yield from load_category(category, loader)


def execute(cfg, out, device):
    settings = cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    first = {}
    grouped = defaultdict(set)
    last = None
    for event in inputs(cfg):
        item, time = event.item_id, event.timestamp
        first[item] = min(first.get(item, time), time)
        last = time if last is None else max(last, time)
        grouped[event.user_id].add((time, item))
    if not grouped:
        raise ValueError("No interactions found")
    start = min(first.values())
    threshold = last - settings["cold_fraction"] * (last - start)
    cold = {item for item, time in first.items() if time >= threshold}
    users = sorted(user for user, events in grouped.items() if len(events) >= 3)
    if settings["max_users"] is not None:
        users = sorted(rng.choice(users, min(len(users), settings["max_users"]), replace=False).tolist())

    items = sorted({item for user in users for _, item in grouped[user]})
    index = {item: i for i, item in enumerate(items)}
    cold_indices = [i for i, item in enumerate(items) if item in cold]
    warm_indices = [i for i, item in enumerate(items) if item not in cold]
    shuffled_items = rng.permutation(warm_indices)
    nfit = int(len(warm_indices) * settings["fit_fraction"])
    fit, item_val = (sorted(part.tolist()) for part in (shuffled_items[:nfit], shuffled_items[nfit:]))
    n1, n2 = (int(len(users) * fraction) for fraction in settings["user_fractions"][:2])
    user_groups = [sorted(group.tolist()) for group in np.split(rng.permutation(len(users)), [n1, n1 + n2])]

    splits = {part: [] for part in ("train", "valid", "test")}
    removed = 0
    for uid, user in enumerate(users):
        sequence = sorted(grouped[user])
        for position, (time, item) in enumerate(sequence):
            part = "test" if position == len(sequence) - 1 else "valid" if position == len(sequence) - 2 else "train"
            if part == "train" and item in cold:
                removed += 1
                continue
            splits[part].append([uid, index[item], time])
    assert sum(map(len, map(set, user_groups))) == len(set().union(*map(set, user_groups))) == len(users)
    assert len(fit) + len(item_val) + len(cold_indices) == len(set(fit + item_val + cold_indices)) == len(items)
    event_sets = [set(map(tuple, rows)) for rows in splits.values()]
    assert sum(map(len, event_sets)) == len(set.union(*event_sets))
    assert {i for _, i, _ in splits["train"]}.isdisjoint(cold_indices)

    embedding_path = ROOT / settings["embeddings"].format(dataset=cfg["dataset"])
    with embedding_path.open("rb") as source:
        if source.read(8) == b"version ":
            raise ValueError(f"{embedding_path} is a Git LFS pointer. Run git lfs pull.")
    text, image = load_precomputed(embedding_path, items)
    text_valid = (
        text.valid_mask
        & np.isfinite(text.values).all(axis=1)
        & np.any(text.values != 0, axis=1)
    )
    text.values[~text_valid] = 0

    image_valid = (
        image.valid_mask
        & np.isfinite(image.values).all(axis=1)
        & np.any(image.values != 0, axis=1)
    )
    image.values[~image_valid] = 0

    print(
        f"Content validity: text={text_valid.sum()}/{len(text_valid)}, "
        f"image={image_valid.sum()}/{len(image_valid)}",
        flush=True,
    )
    np.savez(out / "content.npz", text=text.values.astype("float32"), image=image.values.astype("float32"))
    write(out / "events.json", {
        "items": items, "users": users, "first": [first[item] for item in items],
        "cold": cold_indices, "fit": fit, "item_val": item_val,
        **dict(zip(("U1", "U2", "U3"), user_groups)), **splits,
    })
    audit = {
        "cold_cutoff": threshold, "users": len(users), "items": len(items),
        "split_counts": {part: len(rows) for part, rows in splits.items()},
        "cold_items": len(cold_indices), "cold_train_events_removed": removed,
        "missing_images": [item for item, valid in zip(items, image_valid) if not valid],
        "event_splits_disjoint": True, "user_splits_disjoint": True,
        "item_splits_disjoint": True, "train_cold_events": 0,
    }
    write(out / "data_audit.json", audit)
