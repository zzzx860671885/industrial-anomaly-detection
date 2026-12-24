import numpy as np
import torch
import torch.nn as nn


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),      # 128
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),     # 64
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),   # 32
            nn.Conv2d(128, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),  # 16
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def train_autoencoder(images, device, epochs=30, batch_size=8, lr=1e-3, seed=0):
    """images: list of HWC float32 arrays in [0,1]. Returns trained model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ConvAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    n = data.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            batch = data[perm[i:i + batch_size]]
            if torch.rand(1).item() < 0.5:
                batch = torch.flip(batch, dims=[3])
            batch = batch.to(device)
            recon = model(batch)
            loss = loss_fn(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def anomaly_map_ae(model, image, device):
    """image: HWC float32 [0,1] -> anomaly map (H,W) as numpy array."""
    x = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    recon = model(x)
    err = ((x - recon) ** 2).mean(dim=1)[0]
    return err.cpu().numpy()


def gaussian_smooth(m, sigma=4.0):
    """Separable Gaussian smoothing of a 2D anomaly map (size preserved)."""
    t = torch.from_numpy(np.asarray(m, dtype=np.float32))[None, None]
    k = int(4 * sigma) | 1
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    w = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    w = (w / w.sum()).view(1, 1, 1, -1)
    t = nn.functional.pad(t, (k // 2, k // 2, 0, 0), mode="reflect")
    t = nn.functional.conv2d(t, w)
    t = nn.functional.pad(t, (0, 0, k // 2, k // 2), mode="reflect")
    t = nn.functional.conv2d(t, w.transpose(2, 3))
    return t[0, 0].numpy()
