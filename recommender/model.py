"""T5 configured for numeric, position-specific SID tokens."""
from dataclasses import dataclass

import torch
from transformers import T5Config, T5ForConditionalGeneration

PAD, EOS = 0, 1


@dataclass
class Catalog:
    tokens: list
    vocabulary: int

    @classmethod
    def build(cls, items, sids, cfg):
        width = cfg["tokenizer"]["codewords"]
        tokens = [
            tuple(2 + level * width + code for level, code in enumerate(sids[item]))
            for item in items
        ]
        return cls(tokens, max(max(row) for row in tokens) + 1)

    def history(self, items, limit):
        return [token for item in items[-limit:] for token in self.tokens[item]] + [EOS]


def build_model(cfg, catalog):
    settings = cfg["recommender"]
    return T5ForConditionalGeneration(T5Config(
        vocab_size=catalog.vocabulary,
        d_model=settings["model_dim"],
        d_ff=settings["ff_dim"],
        d_kv=settings["model_dim"] // settings["heads"],
        num_layers=settings["layers"],
        num_decoder_layers=settings["layers"],
        num_heads=settings["heads"],
        dropout_rate=settings["dropout"],
        pad_token_id=PAD,
        eos_token_id=EOS,
        decoder_start_token_id=PAD,
    ))


def pad(rows, pad_id, device):
    longest = max(map(len, rows))
    return torch.as_tensor([list(row) + [pad_id] * (longest - len(row)) for row in rows], device=device)


class Trie:
    def __init__(self, catalog, items):
        self.children = [{}]
        self.items = {}
        for item in items:
            node = 0
            for token in (*catalog.tokens[item], EOS):
                if token not in self.children[node]:
                    self.children[node][token] = len(self.children)
                    self.children.append({})
                node = self.children[node][token]
            self.items[node] = item


@torch.inference_mode()
def beam_search(model, inputs, trie, width, sid_length):
    """Rank complete catalog paths using batched, trie-constrained beam search."""
    device = inputs.device
    mask = inputs.ne(PAD)
    encoder = model.encoder(input_ids=inputs, attention_mask=mask, return_dict=True)
    count = len(inputs)
    if not trie.items:
        return [[] for _ in range(count)]
    beams = [[(0, [PAD], 0.0)] for _ in range(count)]
    for _ in range(sid_length + 1):
        owners = [owner for owner, group in enumerate(beams) for _ in group]
        flat = [beam for group in beams for beam in group]
        owner_tensor = torch.as_tensor(owners, device=device)
        decoded = model.decoder(
            encoder_hidden_states=encoder.last_hidden_state[owner_tensor],
            encoder_attention_mask=mask[owner_tensor],
            input_ids=torch.as_tensor([seq for _, seq, _ in flat], device=device),
            use_cache=False,
            return_dict=True,
        )
        states = decoded.last_hidden_state[:, -1]
        if model.config.tie_word_embeddings:
            states = states * (model.model_dim ** -0.5)
        scores = model.lm_head(states).log_softmax(dim=-1)
        # Select valid trie edges before copying the candidate scores to the CPU.
        edges = [(row, token, child) for row, (node, _, _) in enumerate(flat)
                 for token, child in trie.children[node].items()]
        edge_rows = torch.as_tensor([edge[0] for edge in edges], device=device)
        edge_tokens = torch.as_tensor([edge[1] for edge in edges], device=device)
        additions = scores[edge_rows, edge_tokens].cpu().tolist()
        beams = [[] for _ in range(count)]
        for (row, token, child), addition in zip(edges, additions):
            _, sequence, score = flat[row]
            beams[owners[row]].append((child, [*sequence, token], score + addition))
        beams = [sorted(group, key=lambda entry: entry[2], reverse=True)[:width] for group in beams]
    return [[trie.items[node] for node, _, _ in group] for group in beams]
