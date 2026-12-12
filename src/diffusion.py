"""DDPM forward process and noise-prediction objective."""
import torch
from torch import nn

class Diffusion:
    def __init__(self, timesteps=100, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
    def to(self, device):
        self.betas = self.betas.to(device); self.alphas = self.alphas.to(device); self.alpha_bars = self.alpha_bars.to(device); return self
    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        a = self.alpha_bars[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1-a).sqrt() * noise, noise
    def loss(self, model, x0, labels, class_dropout=0.1):
        b = x0.shape[0]; device = x0.device
        t = torch.randint(0, self.timesteps, (b,), device=device)
        xt, noise = self.q_sample(x0, t)
        cond = labels.clone()
        cond[torch.rand(b, device=device) < class_dropout] = model.classes.num_embeddings - 1
        return nn.functional.mse_loss(model(xt, t, cond), noise)
