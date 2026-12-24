import numpy as np
import torch
from features import to_batch


class PaDiM:
    """Per-position Gaussian modelling on reduced pretrained features."""

    def __init__(self, extractor, n_features=100, seed=0, eps=0.01):
        self.extractor = extractor
        self.n_features = n_features
        self.seed = seed
        self.eps = eps
        self.mu = None
        self.prec = None
        self.grid = None

    def _reduce(self, feats):
        # feats: (B,C,h,w) -> (B,h,w,d)
        b, c, h, w = feats.shape
        idx = torch.randperm(c, generator=torch.Generator(device="cpu").manual_seed(self.seed))
        idx = idx[: self.n_features].to(feats.device)
        return feats[:, idx].permute(0, 2, 3, 1).contiguous()

    @torch.no_grad()
    def fit(self, images):
        chunks = []
        for i in range(0, len(images), 8):
            batch = to_batch(images[i:i + 8])
            feats = self.extractor(batch)
            chunks.append(self._reduce(feats).cpu().numpy())
        feats = np.concatenate(chunks, axis=0)          # (N,h,w,d)
        n, h, w, d = feats.shape
        self.grid = (h, w)
        flat = feats.reshape(n, h * w, d)

        mu = flat.mean(axis=0)                           # (P,d)
        centered = flat - mu
        denom = max(n - 1, 1)
        cov = np.einsum("npd,npe->pde", centered, centered) / denom
        cov += self.eps * np.eye(d)
        self.mu = mu.astype(np.float32)
        self.prec = np.linalg.pinv(cov).astype(np.float32)

    @torch.no_grad()
    def anomaly_map(self, image):
        feats = self.extractor(to_batch([image]))
        f = self._reduce(feats)[0].cpu().numpy()        # (h,w,d)
        h, w, d = f.shape
        diff = f.reshape(h * w, d) - self.mu
        tmp = np.einsum("pd,pde->pe", diff, self.prec)
        dist = np.sqrt((tmp * diff).sum(axis=1))
        return dist.reshape(h, w)
