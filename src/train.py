"""Training entry point used by Colab notebook."""
import os, time
import torch
import yaml
from .dataset import make_loaders
from .diffusion import Diffusion
from .unet import UNet
from .utils import seed_everything, save_checkpoint

def train(config_path="configs/config.yaml", drive_dir=None):
    with open(config_path,encoding="utf-8") as f: cfg=yaml.safe_load(f)
    seed_everything(cfg["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The YAML may also document fields such as `classes` and `image_size`;
    # only pass options supported by the DataLoader builder.
    data_cfg = dict(cfg["data"])
    data_cfg.pop("classes", None)
    data_cfg.pop("image_size", None)
    train_loader,val_loader,_=make_loaders(**data_cfg)
    model=UNet(base_channels=cfg["model"]["base_channels"],time_dim=cfg["model"]["time_dim"]).to(device)
    diffusion=Diffusion(**cfg["diffusion"],device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["training"]["learning_rate"],weight_decay=cfg["training"]["weight_decay"])
    outdir=drive_dir or cfg["training"]["drive_dir"]
    os.makedirs(outdir,exist_ok=True); best=float("inf"); history=[]; start=time.perf_counter()
    for epoch in range(cfg["training"]["epochs"]):
        model.train(); losses=[]
        for x,y in train_loader:
            x=x.to(device,non_blocking=True); y=torch.tensor([{0:0,1:1,7:2}[int(v)] for v in y],device=device)
            opt.zero_grad(set_to_none=True); loss=diffusion.loss(model,x,y,cfg["model"]["class_dropout"])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(loss.item())
        model.eval(); vals=[]
        with torch.no_grad():
            for x,y in val_loader:
                x=x.to(device); y=torch.tensor([{0:0,1:1,7:2}[int(v)] for v in y],device=device)
                vals.append(diffusion.loss(model,x,y,0.0).item())
        tr=sum(losses)/len(losses); va=sum(vals)/len(vals); history.append({"epoch":epoch+1,"train_loss":tr,"val_loss":va,"elapsed_seconds":time.perf_counter()-start})
        print(f"epoch {epoch+1}/{cfg['training']['epochs']} train={tr:.5f} val={va:.5f}")
        payload_cfg={**cfg,"class_mapping":{"0":0,"1":1,"7":2}}
        save_checkpoint(os.path.join(outdir,"latest.pt"),model,opt,epoch+1,payload_cfg,va)
        if va<best:
            best=va; save_checkpoint(os.path.join(outdir,"best.pt"),model,opt,epoch+1,payload_cfg,va)
    import pandas as pd
    pd.DataFrame(history).to_csv(os.path.join(outdir,"training_history.csv"),index=False)
    if device.type=="cuda": print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated(device)/1024**3:.2f} GiB")
    print(f"Training time: {time.perf_counter()-start:.1f}s; artifacts: {outdir}")
    return model,diffusion,pd.DataFrame(history)
