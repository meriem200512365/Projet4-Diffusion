"""Gradio UI; requires a trained checkpoint."""
import argparse, time
import torch
import gradio as gr
from src.unet import UNet
from src.diffusion import Diffusion
from src.sampling import sample_ddpm, sample_ddim

NAMES={"T-shirt/top":0,"Trouser":1,"Sneaker":2}

def build_generator(checkpoint_path, device=None):
    device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload=torch.load(checkpoint_path,map_location=device,weights_only=False); cfg=payload.get("config",{})
    mcfg=cfg.get("model",{}); dcfg=cfg.get("diffusion",{})
    model=UNet(base_channels=mcfg.get("base_channels",32),time_dim=mcfg.get("time_dim",128))
    model.load_state_dict(payload["model"]); model.to(device).eval()
    diffusion=Diffusion(dcfg.get("timesteps",100),dcfg.get("beta_start",1e-4),dcfg.get("beta_end",.02),device)
    def generate(category, method, steps, count, guidance):
        labels=torch.full((int(count),),NAMES[category],device=device,dtype=torch.long)
        start=time.perf_counter()
        with torch.inference_mode():
            out=sample_ddpm(model,diffusion,labels,guidance) if method=="DDPM" else sample_ddim(model,diffusion,labels,int(steps),guidance)
        if device.type=="cuda": torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        images=[(im.squeeze().cpu().numpy()*127.5+127.5).clip(0,255).astype("uint8") for im in out]
        return images,f"{method}, {steps if method=='DDIM' else diffusion.timesteps} pas, lot {count}; {elapsed:.2f} s ({elapsed/count:.3f} s/image)"
    return generate

def make_demo(generator):
    with gr.Blocks(title="Fashion Diffusion — DDPM / DDIM",theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Fashion Diffusion\nGénération conditionnelle sur Fashion-MNIST. DDIM permet de sauter des pas du calendrier appris.")
        with gr.Row():
            category=gr.Dropdown(list(NAMES),value="Sneaker",label="Catégorie")
            method=gr.Radio(["DDPM","DDIM"],value="DDIM",label="Sampler")
            steps=gr.Slider(1,1000,100,step=1,label="Pas DDIM (DDPM utilise tous les pas)")
            count=gr.Slider(1,16,4,step=1,label="Nombre d'images")
            guidance=gr.Slider(1,3,1.5,step=.1,label="Guidance")
        button=gr.Button("Générer",variant="primary"); gallery=gr.Gallery(label="Échantillons",columns=4); info=gr.Textbox(label="Mesure")
        button.click(generator,[category,method,steps,count,guidance],[gallery,info])
        gr.Markdown("**Lecture:** les images sont générées à partir de bruit gaussien par le U-Net entraîné. Les mesures dépendent de l'appareil et du lot; elles ne sont pas comparables entre machines différentes.")
    return demo

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--share",action="store_true"); a=p.parse_args()
    make_demo(build_generator(a.checkpoint)).launch(share=a.share)
