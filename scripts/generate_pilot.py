"""Local SDXL inpainting trial. Outputs require visual review before training."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

MODEL = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'
PROMPTS = {
    'puncture': 'Real photograph of a damaged cardboard shipping box with a visible jagged puncture hole in its front cardboard wall. A dark open cavity through the cardboard, surrounded by ripped brown cardboard flaps, rough torn edges and exposed corrugated paper fibers. The hole is clearly open and has depth. Realistic cardboard texture, natural lighting, original camera perspective.',
    'tape': 'Close-up photograph of a flat continuous brown corrugated cardboard surface with one short rectangular strip of matte black adhesive tape stuck flush against the surface. Thin black tape with straight cut edges and subtle paper texture. The surrounding cardboard is flat, intact and unbroken. Natural lighting, realistic photograph.',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--kind', choices=PROMPTS, default='puncture')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--crop-padding', type=int, default=None,
                    help='Generate a close-up of the mask with this context margin in pixels.')
    ap.add_argument('--feather', type=int, default=0,
                    help='Inward blend width in pixels; pixels outside the mask stay unchanged.')
    ap.add_argument('--negative-prompt', default='', help='Features to discourage during generation.')
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    if not 0 <= args.feather <= 64:
        ap.error('--feather must be between 0 and 64 pixels.')
    if args.crop_padding is not None and args.crop_padding < 0:
        ap.error('--crop-padding must be nonnegative.')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config['purpose'] != 'training_development_only':
        raise ValueError('Source must be reserved for training/development.')
    source = Path(config['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['sha256']:
        raise ValueError('Source hash changed; review the source again.')
    if args.output.exists():
        raise FileExistsError('Use a new output folder; existing trials are preserved.')
    with Image.open(source) as im:
        base = ImageOps.exif_transpose(im).convert('RGB')
    if base.width != base.height:
        raise ValueError('This initial config requires a square source image.')
    base = base.resize((1024, 1024), Image.Resampling.LANCZOS)
    mask = Image.new('L', base.size, 0)
    box = config['mask_xyxy_normalized']
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError('Invalid mask coordinates.')
    ImageDraw.Draw(mask).rectangle(tuple(round(v * 1024) for v in box), fill=255)
    args.output.mkdir(parents=True)
    base.save(args.output / 'source.png')
    mask.save(args.output / 'mask.png')
    blend_mask = mask
    if args.feather:
        inset = mask.filter(ImageFilter.MinFilter(2 * args.feather + 1))
        blend_mask = ImageChops.multiply(
            inset.filter(ImageFilter.GaussianBlur(args.feather / 2)), mask)
    blend_mask.save(args.output / 'blend_mask.png')
    metadata = dict(config, model=MODEL, kind=args.kind, seed=args.seed,
                    prompt=PROMPTS[args.kind], steps=25, strength=0.99,
                    guidance_scale=7.5, acceptance='pending_manual_review',
                    generated=False)
    metadata['padding_mask_crop'] = args.crop_padding
    metadata['feather_pixels'] = args.feather
    metadata['negative_prompt'] = args.negative_prompt
    meta_path = args.output / 'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    if args.prepare_only:
        print('Prepared source, mask and metadata. No model loaded or image generated.')
        return
    import torch
    from diffusers import AutoPipelineForInpainting
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use the existing GPU Python environment.')
    pipe = AutoPipelineForInpainting.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant='fp16', use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    result = pipe(prompt=metadata['prompt'], image=base, mask_image=mask,
                  negative_prompt=args.negative_prompt or None,
                  padding_mask_crop=args.crop_padding,
                  num_inference_steps=25, strength=0.99, guidance_scale=7.5,
                  generator=torch.Generator(device='cpu').manual_seed(args.seed)).images[0]
    result.save(args.output / 'raw_output.png')
    # Preserve the unmasked input exactly; inspect boundary seams during review.
    Image.composite(result, base, blend_mask).save(args.output / 'candidate.png')
    metadata.update(generated=True,
                    packages={p: importlib.metadata.version(p) for p in
                              ['torch', 'diffusers', 'transformers', 'accelerate', 'Pillow']},
                    model_config=dict(pipe.config))
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
    print('Generated candidate.png. This is NOT an accepted training image yet.')


if __name__ == '__main__':
    main()
