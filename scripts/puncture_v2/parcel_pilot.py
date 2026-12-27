"""Separate Parcel3D feasibility study, local FLUX 3 Klein. No training or test changes."""
from pathlib import Path
import json,sys,urllib.request as u,urllib.error
p=Path('parcel_pilot')
def node(kind,**inputs):
    return dict(class_type=kind,inputs=inputs)
def graph(i,positive):
    effect=('one clearly visible accidental puncture through the cardboard, an irregular rounded opening with short torn paper fibers and a dark hollow interior' if positive else 'one shallow scuffed compression mark on the cardboard, with the cardboard still solid and continuous, a small light surface abrasion only')
    prompt=('In <ref_image_0>, add '+effect+' near the center of the largest visible face of the cardboard parcel. The mark spans about twelve percent of that panel width. Keep the exact same floating box position, size, rotation, existing deformations, printing, light, colors, camera, background and framing. Change only the small marked area.')
    return {
        '2':node('CLIPLoader',clip_name='qwen3vl_4b_int8_convrot.safetensors',type='flux3',device='default'),
        '3':node('VAELoader',vae_name='flux2-vae.safetensors'),
        '4':node('CLIPTextEncode',clip=['2',0],text=prompt),
        '5':node('CLIPTextEncode',clip=['2',0],text='V-shaped cut, triangular cut, arrowhead, handle, extra objects, missing corner, open flaps, changed background, text overlay'+('' if positive else ', hole, opening, puncture')),
        '6':node('EmptyFlux2LatentImage',width=1056,height=704,batch_size=1),
        '7':node('KSampler',model=['59',0],positive=['17',0],negative=['17',1],latent_image=['6',0],seed=27120+i,steps=50,cfg=3.5,sampler_name='euler',scheduler='simple',denoise=1.0),
        '8':node('VAEDecode',samples=['7',0],vae=['3',0]),
        '9':node('SaveImage',images=['8',0],filename_prefix=f'P{i}_'+('hole' if positive else 'control')),
        '17':node('ReferenceMultiLatent',positive=['4',0],negative=['5',0],vae=['3',0],resolution='resize',**{'resolution.megapixels':0.709,'images.image0':['54',0]}),
        '54':node('LoadImage',image=f'P{i}.png'),
        '59':node('UNETLoader',unet_name='flux3-image-klein-base-int8-convrot.safetensors',weight_dtype='default')}
if __name__=='__main__':
    op=u.build_opener(u.ProxyHandler({}))
    for i in map(int,sys.argv[1:]):
        for pos in (True,False):
            g=graph(i,pos)
            job=p/(g['9']['inputs']['filename_prefix']+'.json')
            if job.exists():continue
            try:
                req=u.Request('http://127.0.0.1:18287/prompt',json.dumps(dict(prompt=g)).encode(),{'Content-Type':'application/json'})
                result=json.load(op.open(req,timeout=20))
            except urllib.error.HTTPError as e:
                print(e.read()[:1000])
                raise
            print(result)
            job.write_text(json.dumps(dict(graph=g,result=result),indent=2))
