import torch
from src.unet import UNet
from src.diffusion import Diffusion
from src.sampling import sample_ddim, sample_ddpm

def test_unet_shapes_and_conditioning():
    model=UNet(base_channels=16,time_dim=64)
    x=torch.randn(2,1,28,28); t=torch.tensor([0,99]); y=torch.tensor([0,2])
    assert model(x,t,y).shape==x.shape

def test_forward_diffusion_endpoints_and_loss():
    d=Diffusion(timesteps=8); x=torch.randn(2,1,28,28); noise=torch.randn_like(x); t=torch.tensor([0,7])
    xt,actual=d.q_sample(x,t,noise); assert xt.shape==x.shape and torch.equal(actual,noise)
    model=UNet(base_channels=16,time_dim=64); loss=d.loss(model,x,torch.tensor([0,1]),class_dropout=0)
    assert torch.isfinite(loss) and loss.ndim==0

def test_samplers_shape_and_step_validation():
    model=UNet(base_channels=16,time_dim=64).eval(); d=Diffusion(timesteps=8); labels=torch.tensor([1])
    assert sample_ddpm(model,d,labels).shape==(1,1,28,28)
    assert sample_ddim(model,d,labels,steps=3).shape==(1,1,28,28)
    try: sample_ddim(model,d,labels,steps=9)
    except ValueError: pass
    else: raise AssertionError("invalid number of steps should fail")
