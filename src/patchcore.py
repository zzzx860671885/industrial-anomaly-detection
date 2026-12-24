import numpy as np
import torch
import torch.nn.functional as F
from features import to_batch


class PatchCore:
    """Nearest-neighbour distance to a greedy-coreset memory bank of normal patches.

    Patches are randomly subsampled before the coreset search to bound memory
    and runtime on a 2GB GPU; patch-level neighbourhood averaging (3x3) follows
    the original PatchCore design.
    """

    def __init__(self, extractor, coreset_ratio=0.01, max_patches=20000, seed=0):
        self.extractor = extractor
        self.coreset_ratio = coreset_ratio
        self.max_patches = max_patches
        self.seed = seed
        self.bank = None
        self.grid = None

    @torch.no_grad()
    def _patches(self, images):
        chunks = []
        for i in range(0, len(images), 8):
            batch = to_batch(images[i:i + 8])
            feats = self.extractor(batch)                       # (B,384,h,w)
            feats = F.avg_pool2d(feats, 3, stride=1, padding=1)  # neighbourhood averaging
            b, c, h, w = feats.shape
            chunks.append(feats.permute(0, 2, 3, 1).reshape(b * h * w, c))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def fit(self, images):
        patches = self._patches(images)
        total = patches.shape[0]
        g = torch.Generator().manual_seed(self.seed)
        if total > self.max_patches:
            sel = torch.randperm(total, generator=g)[: self.max_patches]
            patches = patches[sel]

        k = max(10, int(round(total * self.coreset_ratio)))
        k = min(k, patches.shape[0])

        gidx = torch.randperm(patches.shape[0], generator=g)[0].item()
        selected = [gidx]
        min_dist = torch.cdist(patches, patches[gidx].view(1, -1)).view(-1)
        for _ in range(k - 1):
            idx = int(torch.argmax(min_dist).item())
            selected.append(idx)
            d = torch.cdist(patches, patches[idx].view(1, -1)).view(-1)
            min_dist = torch.minimum(min_dist, d)
        self.bank = patches[torch.tensor(selected)].contiguous()
        self.grid = None

    @torch.no_grad()
    def anomaly_map(self, image):
        feats = self.extractor(to_batch([image]))
        feats = F.avg_pool2d(feats, 3, stride=1, padding=1)
        b, c, h, w = feats.shape
        self.grid = (h, w)
        patch = feats.permute(0, 2, 3, 1).reshape(h * w, c)
        d = torch.cdist(patch, self.bank)
        score = d.min(dim=1).values.reshape(h, w)
        return score.cpu().numpy()

    @property
    def bank_size(self):
        return 0 if self.bank is None else int(self.bank.shape[0])
