"""Reproducibility, safe checkpointing and image utilities."""
import os, random, tempfile
import numpy as np
import torch

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_checkpoint(path, model, optimizer=None, epoch=0, config=None, metric=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload={"model":model.state_dict(),"epoch":epoch,"config":config or {},"metric":metric}
    if optimizer is not None: payload["optimizer"]=optimizer.state_dict()
    fd,tmp=tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),suffix=".tmp"); os.close(fd)
    try: torch.save(payload,tmp); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    payload=torch.load(path,map_location=map_location,weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload: optimizer.load_state_dict(payload["optimizer"])
    return payload
