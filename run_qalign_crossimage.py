import sys
from typing import List

import numpy as np
import pyrallis
import torch
from PIL import Image
from diffusers.training_utils import set_seed

sys.path.append(".")
sys.path.append("..")

from appearance_transfer_qalign import AppearanceTransferModel as Q_Align
from appearance_transfer_cross_image import AppearanceTransferModel as Cross_Image

from config import RunConfig, Range
from utils import latent_utils
from utils.latent_utils import load_latents_or_invert_images


@pyrallis.wrap()
def main(cfg: RunConfig):
    # Run both models sequentially
    run(cfg, model_type="q_align")
    run(cfg, model_type="cross_image")


def run(cfg: RunConfig, model_type: str) -> List[Image.Image]:
    """
    Run the appearance transfer for the specified model type and save results.
    """
    output_dir = cfg.output_path / model_type
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pyrallis.dump(cfg, open(output_dir / 'config.yaml', 'w'))
    set_seed(cfg.seed)

    # Select the model based on the specified type
    if model_type == "q_align":
        model = Q_Align(cfg)
    elif model_type == "cross_image":
        model = Cross_Image(cfg)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Load latents and noises
    latents_app, latents_struct, noise_app, noise_struct = load_latents_or_invert_images(model=model, cfg=cfg)
    model.set_latents(latents_app, latents_struct)
    model.set_noise(noise_app, noise_struct)

    print(f"Running appearance transfer for {model_type}...")
    images = run_appearance_transfer(model=model, cfg=cfg, output_dir=output_dir)
    print(f"Done with {model_type}.")
    return images


def run_appearance_transfer(model, cfg: RunConfig, output_dir) -> List[Image.Image]:
    """
    Run the appearance transfer and save images to the specified output directory.
    """
    init_latents, init_zs = latent_utils.get_init_latents_and_noises(model=model, cfg=cfg)
    model.pipe.scheduler.set_timesteps(cfg.num_timesteps)
    model.enable_edit = True
    start_step = min(cfg.swap_attn_32_range.start, cfg.swap_attn_64_range.start)
    end_step = max(cfg.swap_attn_32_range.end, cfg.swap_attn_64_range.end)

    images = model.pipe(
        prompt=[cfg.prompt] * 3,
        latents=init_latents,
        guidance_scale=1.0,
        num_inference_steps=cfg.num_timesteps,
        swap_guidance_scale=cfg.swap_guidance_scale,
        callback=model.get_adain_callback(),
        eta=1,
        zs=init_zs,
        generator=torch.Generator('cuda').manual_seed(cfg.seed),
        swap_attention_range=Range(start=start_step, end=end_step),
    ).images

    # Save images to the output directory
    images[0].save(output_dir / f"out_transfer---seed_{cfg.seed}.png")
    images[1].save(output_dir / f"out_style---seed_{cfg.seed}.png")
    images[2].save(output_dir / f"out_struct---seed_{cfg.seed}.png")
    joined_images = np.concatenate(images[::-1], axis=1)
    Image.fromarray(joined_images).save(output_dir / f"out_joined---seed_{cfg.seed}.png")
    
    return images


if __name__ == '__main__':
    main()
