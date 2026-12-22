"""Content-only residual quantizer and parent-local pre-quantization loss."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def distances(vectors, codes):
    return vectors.square().sum(1, keepdim=True) + codes.square().sum(1) - 2 * (vectors @ codes.T)


class Tokenizer(nn.Module):
    def __init__(self, text_dim, image_dim, cfg):
        super().__init__()
        self.cfg = cfg
        self.text_only = cfg["text_only"]
        width, hidden = cfg["branch_dim"], cfg["hidden"]
        latent = width if self.text_only else width * 2
        self.text_encoder = mlp(text_dim, hidden, width)
        self.text_decoder = mlp(latent, hidden, text_dim)
        if not self.text_only:
            self.image_encoder = mlp(image_dim, hidden, width)
            self.image_decoder = mlp(latent, hidden, image_dim)
        self.codebooks = nn.Parameter(torch.zeros(cfg["levels"], cfg["codewords"], latent))

    def encode(self, text, image):
        text_code = self.text_encoder(text)
        if self.text_only:
            return text_code
        return torch.cat((text_code, self.image_encoder(image)), dim=1)

    def quantize(self, z):
        prior = torch.zeros_like(z)
        residuals, codes, vectors, soft = [], [], [], []
        for book in self.codebooks:
            residual = z - prior
            distance = distances(residual, book)
            code = distance.argmin(dim=1)
            vector = book[code]
            residuals.append(residual)
            codes.append(code)
            vectors.append(vector)
            soft.append((-distance / self.cfg["entropy_temperature"]).softmax(dim=1))
            prior = prior + vector.detach()
        return prior, residuals, torch.stack(codes, dim=1), vectors, soft

    def forward(self, text, image):
        z = self.encode(text, image)
        quantized, residuals, codes, vectors, soft = self.quantize(z)
        ste = z + (quantized - z).detach()
        recon = F.mse_loss(self.text_decoder(ste), text)
        if not self.text_only:
            recon = recon + F.mse_loss(self.image_decoder(ste), image)
        codebook = sum(F.mse_loss(v, r.detach()) for r, v in zip(residuals, vectors))
        commitment = sum(F.mse_loss(r, v.detach()) for r, v in zip(residuals, vectors))
        entropy_penalty = sum((p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum() for p in (
            assignment.mean(dim=0) for assignment in soft
        ))
        rq = recon + codebook + self.cfg["commitment"] * commitment
        return rq, recon, entropy_penalty, residuals, codes


def alignment(residuals, codes, paths, cfg):
    loss = residuals[0].sum() * 0.0
    anchor_counts = []
    off_diagonal = ~torch.eye(len(paths), device=paths.device, dtype=torch.bool)
    same_parent, same_prefix = off_diagonal, off_diagonal
    for level, weight in enumerate(cfg["tree_weights"]):
        has_child = paths[:, level] >= 0
        depth_mask = has_child[:, None] & has_child[None, :]
        child = paths[:, level]
        same_child = child[:, None] == child[None, :]
        candidates = depth_mask & off_diagonal
        if cfg["prefix_condition"]:
            candidates = candidates & same_prefix
        positives = candidates & same_parent & same_child
        negatives = candidates & ~ (same_parent & same_child)
        if not cfg["global_negative"]:
            negatives = negatives & same_parent
        anchors = positives.any(dim=1) & negatives.any(dim=1)
        anchor_counts.append(anchors.sum())
        if anchors.any():
            residual = residuals[level]
            unit = residual / (residual.norm(dim=1, keepdim=True) + cfg["norm_epsilon"])
            logits = (unit[anchors] @ unit.T) / cfg["temperature"]
            denominator = logits.masked_fill(~(positives | negatives)[anchors], -torch.inf).logsumexp(dim=1)
            pos = positives[anchors]
            pos_mean = (logits * pos).sum(dim=1) / pos.sum(dim=1)
            loss = loss + weight * (denominator - pos_mean).sum() / anchors.sum().clamp_min(cfg["min_anchors"])
        same_parent = same_parent & same_child
        hard = codes[:, level]
        same_prefix = same_prefix & (hard[:, None] == hard[None, :])
    return loss, torch.stack(anchor_counts)
