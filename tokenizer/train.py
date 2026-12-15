"""Train the tokenizer on warm content with optional fit-item path guidance."""
from collections import defaultdict
import math

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn import functional as F

from scripts._stage import read, write
from tokenizer.model import Tokenizer, alignment, distances


def content_tensors(out, device):
    with np.load(out / "content.npz") as content:
        return tuple(
            F.normalize(torch.as_tensor(content[key], device=device), dim=1)
            for key in ("text", "image")
        )


def batches(item_indices, paths, parent_depth, size, rng, prefix_codes=None):
    """Group items by teacher parent and, when given, by the current hard prefix.

    Level l of the tree loss only compares items that share the depth-(l-1) parent AND the
    hard prefix c_<l, so grouping by both keeps those candidates in the same batch.
    """
    groups = defaultdict(list)
    for i in rng.permutation(item_indices):
        key = tuple(paths[i, :parent_depth])
        if prefix_codes is not None and parent_depth > 0:
            key = key + tuple(prefix_codes[i, :parent_depth])
        groups[key].append(i)
    order = list(groups)
    batch = []
    for position in rng.permutation(len(order)):
        group = groups[order[position]]
        # Keep a group whole when it fits; split only groups larger than a batch.
        if batch and len(batch) + len(group) > size:
            yield batch
            batch = []
        for start in range(0, len(group), size):
            chunk = group[start:start + size]
            if len(chunk) == size:
                yield chunk
            else:
                batch.extend(chunk)
    if batch:
        yield batch


@torch.no_grad()
def initialize(model, text, image, warm, rng, seed, cfg):
    sample = rng.choice(warm, min(len(warm), cfg["init_samples"]), replace=False)
    residual = model.encode(text[sample], image[sample]).cpu().numpy()
    for book in model.codebooks:
        k = min(len(sample), len(book))
        kmeans = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"], random_state=seed)
        labels = kmeans.fit_predict(residual)
        centers = kmeans.cluster_centers_
        book.copy_(torch.as_tensor(centers[np.arange(len(book)) % k], device=book.device))
        residual -= centers[labels]


@torch.no_grad()
def reset_dead_codes(model, text, image, warm, optimizer, rng, batch_size):
    """Refresh unused entries using current warm residuals and report both usages."""
    batches = [warm[start:start + batch_size] for start in range(0, len(warm), batch_size)]
    encoded = [model.encode(text[rows], image[rows]) for rows in batches]
    after, reset_counts = [], []
    state = optimizer.state.get(model.codebooks, {})
    residuals = encoded
    for level, book in enumerate(model.codebooks):
        assigned = [distances(residual, book).argmin(dim=1) for residual in residuals]
        codes = torch.cat(assigned)
        dead = (torch.bincount(codes, minlength=len(book)) == 0).nonzero().flatten()
        reset_counts.append(dead.numel())
        if dead.numel():
            pick = rng.choice(len(warm), dead.numel(), replace=dead.numel() > len(warm))
            book[dead] = torch.cat(residuals)[pick]
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key][level, dead] = 0
            assigned = [distances(residual, book).argmin(dim=1) for residual in residuals]
        after.append(torch.cat(assigned))
        # Later codebooks must use the residuals of the refreshed prefix.
        residuals = [residual - book[code] for residual, code in zip(residuals, assigned)]

    post_reset = torch.stack(after, dim=1).cpu().numpy()
    return post_reset, reset_counts


def code_stats(codes, k):
    frequencies = np.stack([np.bincount(column, minlength=k) for column in codes.T])
    probabilities = frequencies / len(codes)
    perplexity = [float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())) for p in probabilities]
    return {
        "perplexity": perplexity,
        "collision_rate": 1 - len(np.unique(codes, axis=0)) / len(codes),
    }


def execute(cfg, out, device):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    rng = np.random.default_rng(cfg["seed"])
    settings = cfg["tokenizer"]
    data = read(out / "events.json")
    teacher = read(out / "item_paths.json")
    assert set(teacher) == {data["items"][i] for i in data["fit"]}
    warm = sorted(data["fit"] + data["item_val"])
    assert warm and set(warm).isdisjoint(data["cold"])
    text, image = content_tensors(out, device)
    paths = np.full((len(text), len(settings["tree_weights"])), -1, dtype=np.int64)
    for i in data["fit"]:
        path = teacher[data["items"][i]]["path"]
        paths[i, :len(path)] = path
    target_paths = torch.as_tensor(paths, device=device)
    model = Tokenizer(text.shape[1], image.shape[1], settings).to(device)
    initialize(model, text, image, warm, rng, cfg["seed"], settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    warmup = math.ceil(settings["epochs"] * settings["warmup_fraction"])
    tree_depth = max([len(teacher[data["items"][i]]["path"]) for i in data["fit"]] + [1])
    tree_depth = min(tree_depth, len(settings["tree_weights"]))
    current_codes = np.full((len(text), settings["levels"]), -1, dtype=np.int64)
    logs = []
    for epoch in range(settings["epochs"]):
        totals = defaultdict(float)
        anchors = torch.zeros(len(settings["tree_weights"]), device=device)
        epoch_codes = []
        active = settings["use_tree_loss"] and epoch >= warmup
        parent_depth = (epoch - warmup) % tree_depth if active else 0
        prefix = current_codes if settings["prefix_condition"] else None
        for rows in batches(warm, paths, parent_depth, settings["batch_size"], rng, prefix):
            optimizer.zero_grad(set_to_none=True)
            rq, recon, entropy, residuals, codes = model(text[rows], image[rows])
            tree = rq.new_zeros(())
            if active:
                tree, counts = alignment(residuals, codes, target_paths[rows], settings)
                anchors += counts
            loss = rq + tree + settings["entropy_weight"] * entropy
            if not torch.isfinite(loss) or not torch.isfinite(tree):
                raise FloatingPointError(f"Tokenizer loss is non-finite in epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            epoch_codes.append(codes.detach().cpu().numpy())
            for name, value in (("loss", loss), ("recon_error", recon), ("tree_loss", tree)):
                totals[name] += value.item() * len(rows)
        final_codes, reset_counts = reset_dead_codes(
            model, text, image, warm, optimizer, rng, settings["batch_size"],
        )
        current_codes[warm] = final_codes
        report = {
            "epoch": epoch + 1, "tree_loss_active": active, "grouped_parent_depth": parent_depth,
            "valid_anchor_ratios": (anchors / len(warm)).cpu().tolist(),
            **{name: value / len(warm) for name, value in totals.items()},
            "during_training": code_stats(np.concatenate(epoch_codes), settings["codewords"]),
            "dead_codes_reset": reset_counts,
            **code_stats(final_codes, settings["codewords"]),
        }
        logs.append(report)
        print(report, flush=True)
    torch.save(model.state_dict(), out / "tokenizer.pt")
    write(out / "tokenizer_log.json", {
        "epochs": logs, "model_inputs": ["text"] if model.text_only else ["text", "image"],
        "warm_reconstruction_items": len(warm), "cold_reconstruction_items": 0,
        "fit_guidance_items": len(teacher), "interaction_rows_used": 0,
    })
