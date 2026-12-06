"""Generate matched training-only SDXL edits from visually inspected mask plans.

Candidates remain unapproved until human review. Resume verifies existing hashes.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoPipelineForInpainting
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

MODEL = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'
COMMON = 'Documentary photograph of the same cardboard shipping box. Flat continuous cardboard surface, matching natural lighting, paper texture and perspective. '
GENERIC = COMMON + 'Ordinary brown cardboard paper fibers, subtle natural variations in the paper color and faint superficial wear. Unbroken closed cardboard surface.'
TARGETS = [
    COMMON + 'A bold black angular shipping logo printed flat directly on the cardboard, thick geometric matte ink lines with paper texture showing through.',
    COMMON + 'Three thick dark black diagonal shipping stripes printed flat on the cardboard surface. Matte worn ink, realistic paper texture showing through.',
    COMMON + 'A dark black circular shipping inspection stamp printed flat on the cardboard. A ring and small geometric marks in matte ink, paper texture showing through.',
]
NEGATIVE = 'hole, puncture, tear, torn paper, cavity, opening, ripped cardboard, illustration, cartoon, miniature box, raised object, embossed, glossy, plastic, metallic, 3D symbol'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    manifest = {r['id']: r for r in csv.DictReader(args.manifest.open(encoding='utf-8'))}
    # Validate all sources and masks before allocating the model or generating anything.
    for row in plan:
        current = manifest[row['id']]
        assert current['split'] == 'train'
        assert all(current[k] == row[k] for k in ['sha256', 'label', 'physical_group', 'path'])
        assert sha(args.dataset / row['path']) == row['sha256']
        x1, y1, x2, y2 = row['edit_box']
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
        if row['protected_box']:
            a, b, c, d = row['protected_box']
            assert x2 < a or c < x1 or y2 < b or d < y1, row['id']
    assert torch.cuda.is_available(), 'CUDA required for this batch'
    args.output.mkdir(parents=True, exist_ok=True)
    revision = (Path(HF_HUB_CACHE) / ('models--' + MODEL.replace('/', '--')) / 'refs/main').read_text().strip()
    snapshot = Path(HF_HUB_CACHE) / ('models--' + MODEL.replace('/', '--')) / 'snapshots' / revision
    pipe = AutoPipelineForInpainting.from_pretrained(str(snapshot), torch_dtype=torch.float16, variant='fp16', use_safetensors=True, local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    packages = {p: importlib.metadata.version(p) for p in ['torch', 'diffusers', 'transformers', 'accelerate', 'Pillow', 'numpy']}
    fingerprint = sha(args.manifest)
    for i, row in enumerate(plan):
        pair = args.output / row['pair_id']
        pair.mkdir(exist_ok=True)
        with Image.open(args.dataset / row['path']) as im:
            base = ImageOps.exif_transpose(im).convert('RGB')
            base = ImageOps.pad(base, (1024, 1024), method=Image.Resampling.LANCZOS, color=(127, 127, 127))
        base.save(pair / 'source.png')
        mask = Image.new('L', base.size, 0)
        box = tuple(round(v * 1024) for v in row['edit_box'])
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        blend = ImageChops.multiply(mask.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.GaussianBlur(2)), mask)
        mask.save(pair / 'mask.png')
        protected = tuple(round(v * 1024) for v in row['protected_box']) if row['protected_box'] else None
        for arm, prompt in [('generic', GENERIC), ('targeted', TARGETS[i % 3])]:
            target = pair / (arm + '.png')
            meta_path = pair / (arm + '.json')
            if target.exists() and meta_path.exists():
                previous = json.loads(meta_path.read_text())
                assert previous['output_sha256'] == sha(target)
                assert previous['manifest_sha256'] == fingerprint
                assert previous['prompt'] == prompt and previous['seed'] == row['seed']
                continue
            result = pipe(prompt=prompt, negative_prompt=NEGATIVE, image=base, mask_image=mask,
                          padding_mask_crop=64, num_inference_steps=30, guidance_scale=7.5,
                          strength=.99, generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]
            final = Image.composite(result, base, blend)
            outside = np.asarray(mask) == 0
            assert np.array_equal(np.asarray(final)[outside], np.asarray(base)[outside])
            if protected:
                assert np.array_equal(np.asarray(final.crop(protected)), np.asarray(base.crop(protected)))
            final.save(target)
            metadata = dict(pair_id=row['pair_id'], arm=arm, source_id=row['id'], source_sha256=row['sha256'],
                            physical_group=row['physical_group'], source_split='train', intended_label=int(row['label']),
                            manifest_sha256=fingerprint, model=MODEL, revision=revision, seed=row['seed'], prompt=prompt,
                            negative_prompt=NEGATIVE, steps=30, guidance=7.5, strength=.99, crop_padding=64,
                            source_transform='pad_to_square_resize_1024', edit_box=row['edit_box'], protected_box=row['protected_box'],
                            outside_mask_unchanged=True, protected_damage_unchanged=True if protected else None,
                            output_sha256=sha(target), acceptance='pending_human_review', training_eligible=False,
                            packages=packages, scheduler=type(pipe.scheduler).__name__, scheduler_config=dict(pipe.scheduler.config))
            meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
            print(f'Completed {row["pair_id"]} {arm}', flush=True)
    print('Generation complete. All candidates require human review.', flush=True)


if __name__ == '__main__':
    main()
