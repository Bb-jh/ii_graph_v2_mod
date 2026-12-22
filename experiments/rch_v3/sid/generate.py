"""Export content-derived codes and chronological per-prefix collision IDs."""
from collections import defaultdict

import numpy as np
import torch

from scripts._stage import read, write
from tokenizer.model import Tokenizer
from tokenizer.train import code_stats, content_tensors


@torch.inference_mode()
def execute(cfg, out, device):
    torch.set_num_threads(cfg["threads"])
    data = read(out / "events.json")
    settings = cfg["tokenizer"]
    text, image = content_tensors(out, device)
    model = Tokenizer(text.shape[1], image.shape[1], settings).to(device)
    model.load_state_dict(torch.load(out / "tokenizer.pt", map_location=device, weights_only=True))
    model.eval()
    blocks = []
    for start in range(0, len(text), settings["batch_size"]):
        stop = start + settings["batch_size"]
        z = model.encode(text[start:stop], image[start:stop])
        blocks.append(model.quantize(z)[2].cpu().numpy())
    codes = np.concatenate(blocks)
    cold = set(data["cold"])
    order = sorted(range(len(codes)), key=lambda i: (i in cold, data["first"][i], data["items"][i]))
    counts = defaultdict(int)
    sids = {}
    for i in order:
        prefix = tuple(codes[i].tolist())
        sids[data["items"][i]] = [*prefix, counts[prefix]]
        counts[prefix] += 1
    assert len({tuple(sid) for sid in sids.values()}) == len(sids)
    assert all(len(sid) == 5 for sid in sids.values())
    write(out / "item2sid.json", sids)
    write(out / "collisions.json", {
        **code_stats(codes, settings["codewords"]), "items": len(codes),
        "colliding_prefixes": sum(n > 1 for n in counts.values()),
        "largest_prefix_group": max(counts.values()), "duplicate_sids": 0,
    })
