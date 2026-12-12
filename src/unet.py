"""Small class-conditional U-Net for 28x28 grayscale images."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        scale = math.log(10000) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -scale)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=1)
        return F.pad(emb, (0, self.dim - emb.shape[1]))

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch); self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch); self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.cond = nn.Linear(cond_dim, out_ch); self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond(F.silu(cond))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, time_dim=128, num_classes=3):
        super().__init__()
        self.time = nn.Sequential(SinusoidalTimeEmbedding(time_dim), nn.Linear(time_dim, time_dim*4), nn.SiLU(), nn.Linear(time_dim*4, time_dim))
        self.classes = nn.Embedding(num_classes + 1, time_dim)  # last index is the null condition
        c = base_channels
        self.in_conv = nn.Conv2d(in_channels, c, 3, padding=1)
        self.down1 = ResBlock(c, c, time_dim); self.downsample1 = nn.Conv2d(c, 2*c, 4, stride=2, padding=1)
        self.down2 = ResBlock(2*c, 2*c, time_dim); self.downsample2 = nn.Conv2d(2*c, 4*c, 4, stride=2, padding=1)
        self.mid1 = ResBlock(4*c, 4*c, time_dim); self.mid2 = ResBlock(4*c, 4*c, time_dim)
        # Input channels are concatenated skip + decoder features: 4c+2c, then 2c+c.
        self.up2 = ResBlock(6*c, 2*c, time_dim); self.upsample2 = nn.ConvTranspose2d(2*c, 2*c, 4, stride=2, padding=1)
        self.up1 = ResBlock(3*c, c, time_dim); self.upsample1 = nn.ConvTranspose2d(c, c, 4, stride=2, padding=1)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, in_channels, 3, padding=1))
    def forward(self, x, t, labels):
        cond = self.time(t) + self.classes(labels)
        x0 = self.in_conv(x); x1 = self.down1(x0, cond)
        x2 = self.down2(self.downsample1(x1), cond)
        h = self.mid2(self.mid1(self.downsample2(x2), cond), cond)
        h = self.up2(torch.cat([F.interpolate(h, size=x2.shape[-2:]), x2], dim=1), cond)
        h = F.interpolate(h, size=x1.shape[-2:], mode="nearest")
        h = self.up1(torch.cat([h, x1], dim=1), cond)
        return self.out(h)
