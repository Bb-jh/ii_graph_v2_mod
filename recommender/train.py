"""Train T5 on next-item examples built exclusively from warm training events."""
import numpy as np
import torch

from recommender.evaluate import histories, metrics, ranks
from recommender.model import Catalog, EOS, PAD, Trie, build_model, pad
from scripts._stage import read, write


def examples(sequences):
    return [(user, position) for user, items in sequences.items() for position in range(1, len(items))]


def execute(cfg, out, device):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    rng = np.random.default_rng(cfg["seed"])
    data = read(out / "events.json")
    catalog = Catalog.build(data["items"], read(out / "item2sid.json"), cfg)
    settings = cfg["recommender"]
    sequences = histories(data)
    entries = examples(sequences)
    if not entries:
        raise ValueError("No next-item training examples after filtering cold interactions")
    cold = set(data["cold"])
    assert all(item not in cold for items in sequences.values() for item in items)
    validation = [row for row in data["valid"] if row[1] not in cold]
    if not validation:
        raise ValueError("No warm validation targets for checkpoint selection")
    trie = Trie(catalog, sorted(data["fit"] + data["item_val"]))
    model = build_model(cfg, catalog).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    best = None
    logs = []
    batch_size = settings["batch_size"]
    for epoch in range(settings["epochs"]):
        model.train()
        order = rng.permutation(len(entries))
        total = 0
        for start in range(0, len(order), batch_size):
            batch = [entries[i] for i in order[start:start + batch_size]]
            xs, ys = [], []
            for user, position in batch:
                sequence = sequences[user]
                xs.append(catalog.history(sequence[max(0, position - settings["history"]):position], settings["history"]))
                ys.append((*catalog.tokens[sequence[position]], EOS))
            inputs = pad(xs, PAD, device)
            labels = pad(ys, -100, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=inputs, attention_mask=inputs.ne(PAD), labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"T5 training loss is non-finite in epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        validation_ranks = ranks(model, catalog, trie, validation, sequences, cfg, device)
        ndcg = metrics(validation_ranks, [10])["NDCG@10"]
        log = {"epoch": epoch + 1, "train_loss": total / len(entries),
               "valid_ndcg@10": ndcg, "warm_valid_targets": len(validation)}
        logs.append(log)
        print(log, flush=True)
        if best is None or ndcg > best["valid_ndcg@10"]:
            best = log
            torch.save(model.state_dict(), out / "recommender.pt")
    write(out / "recommender_log.json", {
        "epochs": logs, "best": best, "train_examples": len(entries),
        "source": "warm train only", "cold_training_events": 0,
    })
