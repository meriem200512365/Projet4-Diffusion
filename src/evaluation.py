"""Measured sampler benchmarks; timings are never synthesized."""
import time
import torch
import pandas as pd
from .sampling import sample_ddpm, sample_ddim

def benchmark(model, diffusion, labels, ddim_steps=(100,50,20,10), repeats=5, guidance_scale=1.0):
    device=labels.device; rows=[]
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    methods=[("DDPM", diffusion.timesteps, lambda: sample_ddpm(model,diffusion,labels,guidance_scale))]
    methods += [("DDIM",s,lambda s=s:sample_ddim(model,diffusion,labels,steps=s,guidance_scale=guidance_scale)) for s in ddim_steps]
    for name,steps,fn in methods:
        for _ in range(2): fn()
        vals=[]
        if device.type=="cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            if device.type=="cuda": torch.cuda.synchronize()
            start=time.perf_counter(); fn()
            if device.type=="cuda": torch.cuda.synchronize()
            vals.append(time.perf_counter()-start)
        rows.append({"model_timesteps":diffusion.timesteps,"method":name,"steps":steps,
                     "batch_size":len(labels),"repeats":repeats,"device":device_name,
                     "guidance_scale":guidance_scale,
                     "seconds_per_batch_median":float(pd.Series(vals).median()),
                     "seconds_per_image_median":float(pd.Series(vals).median()/len(labels)),
                     "peak_gpu_bytes":int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else None})
    return pd.DataFrame(rows)
