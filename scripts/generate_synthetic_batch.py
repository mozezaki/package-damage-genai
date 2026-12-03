"""Small paired SDXL feasibility batch; outputs require visual review.

Usage: python scripts/generate_synthetic_batch.py --manifest MANIFEST --source-id 24
       --predictions PREDICTIONS --output outputs/synthetic_feasibility_v1
This experiment defines masks for the reviewed source photograph with ID 24.
Do not reuse the masks for another source without visual review.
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
SOURCE_SHA = 'eaf7d321038f439424b99cd367f329ad06122ad11ace28f1d37a73ff4b1c9f7e'
PROMPTS = {
    1: 'Close-up documentary photograph of a small irregular puncture through a corrugated cardboard box wall. Torn fibrous brown paper edges, bent thin cardboard flaps, exposed corrugated layers, an uneven dark opening into the box. Subtle realistic damage, same worn cardboard texture and existing printed ink, natural lighting, original perspective.',
    0: 'Close-up documentary photograph of an intact worn cardboard box wall. Continuous solid brown cardboard surface, subtle paper fibers and shallow scuffs, existing printed black ink preserved where present, natural lighting, original perspective. The cardboard surface is closed and unbroken.',
}
NEGATIVE = 'illustration, cartoon, rendering, plastic, smooth beveled edges, metallic, miniature box, raised geometric frame, glossy, perfectly circular hole'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--predictions', type=Path)
    ap.add_argument('--source-config', type=Path, help='Reviewed external source and normalized masks; development only.')
    ap.add_argument('--source-id', type=int, default=24)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--labels', type=int, choices=[0, 1], nargs='+', default=[0, 1])
    ap.add_argument('--seeds', type=int, nargs='+', default=[101, 102])
    ap.add_argument('--crop-padding', type=int, default=128)
    ap.add_argument('--guidance', type=float, default=5.0)
    ap.add_argument('--puncture-prompt', default=PROMPTS[1])
    args = ap.parse_args()
    if args.crop_padding < 0 or args.guidance <= 0:
        ap.error('Crop padding must be nonnegative and guidance positive.')
    if args.output.exists():
        raise FileExistsError('Use a fresh directory to preserve all trials.')
    config = {}
    if args.source_config:
        config = json.loads(args.source_config.read_text(encoding='utf-8'))
        assert config['purpose'] == 'development_feasibility_only'
        row = config['source']
        prohibited_fold = 'all_until_source_audit'
    else:
        if not args.manifest or not args.predictions:
            ap.error('Provide --source-config or both --manifest and --predictions.')
        rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
        row = next(r for r in rows if int(r['id']) == args.source_id)
        assert row['decision'] == 'keep' and row['label'] == '0'
        assert row['sha256'] == SOURCE_SHA, 'Masks were reviewed for a different photograph'
        predictions = list(csv.DictReader(args.predictions.open(encoding='utf-8-sig')))
        source_folds = {int(r['fold']) for r in predictions if r['physical_group'] == row['physical_group']}
        assert len(source_folds) == 1
        prohibited_fold = source_folds.pop()
    source = Path(row['path'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == row['sha256']
    assert torch.cuda.is_available()
    args.output.mkdir(parents=True)
    with Image.open(source) as im:
        base = ImageOps.exif_transpose(im).convert('RGB')
        source_dimensions = list(base.size)
        if base.width != base.height:
            side = max(base.size)
            base = ImageOps.pad(base, (side, side), color=(127, 127, 127))
        base = base.resize((1024, 1024), Image.Resampling.LANCZOS)
    base.save(args.output / 'source.png')
    cache = Path(HF_HUB_CACHE) / ('models--' + MODEL.replace('/', '--'))
    revision = (cache / 'refs/main').read_text().strip()
    snapshot = cache / 'snapshots' / revision
    pipe = AutoPipelineForInpainting.from_pretrained(str(snapshot), torch_dtype=torch.float16,
                                                     variant='fp16', use_safetensors=True, local_files_only=True)
    pipe.enable_model_cpu_offload(); pipe.vae.enable_tiling()
    packages = {p: importlib.metadata.version(p) for p in ['torch', 'diffusers', 'transformers', 'accelerate', 'Pillow', 'numpy']}
    masks = config.get('masks', {'plain': [0.16, 0.55, 0.34, 0.73], 'near_graphic': [0.36, 0.43, 0.54, 0.61]})
    # Same irregular outline and size in both locations. This is an edit mask,
    # not ground-truth damage segmentation.
    outline = [(0.07,0.32),(0.20,0.12),(0.44,0.04),(0.65,0.15),(0.88,0.22),
               (0.97,0.48),(0.85,0.68),(0.74,0.91),(0.48,0.96),(0.27,0.83),(0.06,0.65)]
    for location, box in masks.items():
        assert 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
        mask = Image.new('L', base.size, 0)
        polygon = [(round((box[0]+u*(box[2]-box[0]))*1024), round((box[1]+v*(box[3]-box[1]))*1024)) for u,v in outline]
        ImageDraw.Draw(mask).polygon(polygon, fill=255)
        protected_box = config.get('protected_damage_xyxy_normalized')
        if protected_box:
            protected_pixels = tuple(round(v*1024) for v in protected_box)
            assert not np.asarray(mask.crop(protected_pixels)).any(), 'Edit overlaps protected damage'
        blend = ImageChops.multiply(mask.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.GaussianBlur(2)), mask)
        for label in args.labels:
            for seed in args.seeds:
                folder = args.output / f'{location}_label{label}_seed{seed}'
                folder.mkdir(); mask.save(folder/'mask.png'); blend.save(folder/'blend_mask.png')
                negative = NEGATIVE + (', hole, puncture, tear, open cavity, ripped paper' if label == 0 else '')
                prompt = args.puncture_prompt if label == 1 else PROMPTS[0]
                prompt = config.get('prompts', {}).get(str(label), prompt)
                negative += config.get('extra_negative', '')
                metadata = dict(source_sha256=row['sha256'], source_id=row.get('id', args.source_id), physical_group=row['physical_group'],
                                source_dimensions=source_dimensions, source_transform='pad_to_square_then_resize_1024',
                                edit_strategy=config.get('edit_strategy', 'generate_puncture_or_intact_control'),
                                protected_damage_xyxy_normalized=protected_box,
                                prohibited_evaluation_fold=prohibited_fold, purpose='development_feasibility_only',
                                intended_label=label, location=location, seed=seed, model=MODEL, revision=revision,
                                prompt=prompt, negative_prompt=negative, mask_xyxy_normalized=box,
                                mask_polygon_pixels=polygon, steps=30, guidance_scale=args.guidance, strength=0.99,
                                padding_mask_crop=args.crop_padding, feather_pixels=4, generated=False,
                                acceptance='pending_visual_review', packages=packages,
                                scheduler=type(pipe.scheduler).__name__, scheduler_config=dict(pipe.scheduler.config))
                meta_path=folder/'metadata.json'
                meta_path.write_text(json.dumps(metadata,indent=2,default=str))
                result = pipe(prompt=prompt, negative_prompt=negative, image=base, mask_image=mask,
                              padding_mask_crop=args.crop_padding, num_inference_steps=30, guidance_scale=args.guidance, strength=0.99,
                              generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]
                result.save(folder/'raw_output.png')
                final=Image.composite(result,base,blend); final.save(folder/'candidate.png')
                outside=np.asarray(mask)==0
                assert np.array_equal(np.asarray(final)[outside],np.asarray(base)[outside])
                if protected_box:
                    assert np.array_equal(np.asarray(final.crop(protected_pixels)),np.asarray(base.crop(protected_pixels)))
                    metadata['protected_damage_unchanged'] = True
                metadata.update(generated=True, outside_mask_unchanged=True,
                                output_sha256=hashlib.sha256((folder/'candidate.png').read_bytes()).hexdigest())
                meta_path.write_text(json.dumps(metadata,indent=2,default=str))
                print('Finished '+folder.name,flush=True)
    print('Batch complete; no candidates accepted automatically.',flush=True)


if __name__ == '__main__':
    main()
