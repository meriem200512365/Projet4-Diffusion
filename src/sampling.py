"""Ancestral DDPM and accelerated DDIM samplers."""
import torch

def _guided_noise(model, x, t, labels, guidance_scale):
    if guidance_scale == 1.0:
        return model(x, t, labels)
    null = torch.full_like(labels, model.classes.num_embeddings - 1)
    eps0 = model(x, t, null); epsc = model(x, t, labels)
    return eps0 + guidance_scale * (epsc - eps0)

@torch.no_grad()
def sample_ddpm(model, diffusion, labels, guidance_scale=1.0, intermediates=False):
    device = labels.device; x = torch.randn(labels.shape[0], 1, 28, 28, device=device); frames=[]
    for i in reversed(range(diffusion.timesteps)):
        t = torch.full((len(labels),), i, device=device, dtype=torch.long)
        eps = _guided_noise(model, x, t, labels, guidance_scale)
        beta, alpha, abar = diffusion.betas[i], diffusion.alphas[i], diffusion.alpha_bars[i]
        mean = (x - beta / torch.sqrt(1-abar) * eps) / torch.sqrt(alpha)
        x = mean if i == 0 else mean + torch.sqrt(beta * (1-diffusion.alpha_bars[i-1])/(1-abar)) * torch.randn_like(x)
        if intermediates and (i % max(1, diffusion.timesteps//10) == 0 or i == 0): frames.append(x.clamp(-1,1).cpu())
    return (x.clamp(-1,1), frames) if intermediates else x.clamp(-1,1)

@torch.no_grad()
def sample_ddim(model, diffusion, labels, steps=20, guidance_scale=1.0, eta=0.0, intermediates=False):
    if not 1 <= steps <= diffusion.timesteps: raise ValueError("steps must be between 1 and training timesteps")
    device=labels.device; x=torch.randn(labels.shape[0],1,28,28,device=device); frames=[]
    times=torch.linspace(diffusion.timesteps-1,0,steps,device=device).round().long().unique_consecutive()
    for j, ti in enumerate(times):
        i=int(ti.item()); prev=int(times[j+1].item()) if j+1 < len(times) else -1
        t=torch.full((len(labels),),i,device=device,dtype=torch.long)
        eps=_guided_noise(model,x,t,labels,guidance_scale); abar=diffusion.alpha_bars[i]
        x0=(x-torch.sqrt(1-abar)*eps)/torch.sqrt(abar)
        if prev < 0: x=x0
        else:
            abar_prev=diffusion.alpha_bars[prev]
            sigma=eta*torch.sqrt((1-abar_prev)/(1-abar)*(1-abar/abar_prev))
            x=torch.sqrt(abar_prev)*x0+torch.sqrt(torch.clamp(1-abar_prev-sigma**2,min=0))*eps+sigma*torch.randn_like(x)
        if intermediates: frames.append(x.clamp(-1,1).cpu())
    return (x.clamp(-1,1), frames) if intermediates else x.clamp(-1,1)
