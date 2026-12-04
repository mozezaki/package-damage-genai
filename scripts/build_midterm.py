"""Build the midterm slides and evidence figures from saved experiment results."""
import csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path('outputs/presentation_deps').resolve()))
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/midterm';LOCAL=ROOT/'outputs/midterm';SLIDES=ROOT/'slides'
NAVY='142536';TEAL='49C6B7';WHITE='F6F8FB';MUTED='B8C7D6';ORANGE='F2AA6B'

def main():
    OUT.mkdir(exist_ok=True);LOCAL.mkdir(exist_ok=True);SLIDES.mkdir(exist_ok=True)
    base=json.loads((ROOT/'reports/pilot_baseline_metrics.json').read_text())
    fine=json.loads((OUT/'finetuned_metrics.json').read_text())
    pred=list(csv.DictReader((ROOT/'outputs/pilot_baseline/run_01/predictions.csv').open()))
    fpred=list(csv.DictReader((OUT/'finetuned_predictions.csv').open()))
    assert [r['sha256'] for r in pred]==[r['sha256'] for r in fpred]
    names=['Majority','Frozen + LR','Fine-tuned']
    m=[base['majority_baseline'],base['pooled'],fine['pooled']]
    y=np.array([int(r['label']) for r in pred]);bp=np.array([int(r['prediction']) for r in pred]);fp=np.array([int(r['prediction']) for r in fpred])
    groups=np.array([r['physical_group'] for r in pred]);ug=np.unique(groups);rng=np.random.default_rng(42)
    deltas=[]
    for _ in range(2000):
        ids=np.concatenate([np.where(groups==g)[0] for g in rng.choice(ug,len(ug),replace=True)])
        deltas.append(np.mean(fp[ids]==y[ids])-np.mean(bp[ids]==y[ids]))
    comparison=dict(models=[dict(name=n,**v) for n,v in zip(names,m)],baseline_average_precision=average_precision_score(y,[float(r['probability_punctured']) for r in pred]),
                    finetuned_average_precision=fine['average_precision'],accuracy_delta=float(np.mean(fp==y)-np.mean(bp==y)),
                    paired_group_bootstrap_95_interval=np.quantile(deltas,[.025,.975]).tolist(),
                    caveat='Descriptive bootstrap of fixed out-of-fold predictions; not independent retraining or final-test inference.')
    (OUT/'comparison.json').write_text(json.dumps(comparison,indent=2))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(11,3.5));xx=np.arange(3)
    axs[0].bar(xx-.17,[r['accuracy']*100 for r in m],.34,label='Accuracy',color='#248f91');axs[0].bar(xx+.17,[r['balanced_accuracy']*100 for r in m],.34,label='Balanced accuracy',color='#ee874d');axs[0].set_xticks(xx,names);axs[0].set_ylim(0,100);axs[0].legend(fontsize=9);axs[0].set_ylabel('%')
    axs[1].bar(xx-.17,[r['confusion_matrix'][0][1] for r in m],.34,label='False alarms',color='#248f91');axs[1].bar(xx+.17,[r['confusion_matrix'][1][0] for r in m],.34,label='Missed punctures',color='#ee874d');axs[1].set_xticks(xx,names);axs[1].legend(fontsize=9);axs[1].set_ylabel('Images');fig.tight_layout();fig.savefig(OUT/'model_comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.6))
    for ax,name,result in zip(axs,names[1:],m[1:]):
        cm=np.array(result['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=53)
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',fontsize=22,color='white' if v>25 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No hole','Hole/tear'],yticklabels=['No hole','Hole/tear'],xlabel='Predicted',ylabel='True',title=name)
    fig.tight_layout();fig.savefig(OUT/'confusion_matrices.png',dpi=160);plt.close(fig)
    idmap={r['id']:r for r in pred}
    # Two non-identifying representative photographs; preserve source watermarks.
    def photo(identity,target,size=600):
        with Image.open(idmap[str(identity)]['path']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((size,size));im.save(target)
    photo(24,LOCAL/'negative.jpg');photo(79,LOCAL/'positive.jpg')
    with Image.open(idmap['79']['path']) as im:
        im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR).save(LOCAL/'input_224.png')
    for i in [0,3,69,79]:photo(i,LOCAL/f'error_{i}.jpg')
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    outline=[]
    def text(s,x,y,w,h,value,size=24,color=WHITE,bold=False):
        shape=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=shape.text_frame;tf.word_wrap=True
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        for k,line in enumerate(value.split('\n')):
            p=tf.paragraphs[0] if k==0 else tf.add_paragraph();p.text=line;p.font.size=Pt(size);p.font.name='Aptos';p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(8)
        tf.paragraphs[-1].space_after=Pt(0)
        return shape
    def slide(title,notes,section='MIDTERM'):
        s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor.from_string(NAVY)
        text(s,.55,.25,11.9,.35,section,12,TEAL,True);text(s,.55,.82,12.1,.85,title,32,WHITE,True)
        text(s,.55,7.08,11.5,.23,'Daniel | Package GenAI | Development results, not a final test',10,MUTED)
        text(s,12.1,7.05,.6,.3,str(len(prs.slides)),11,MUTED)
        s.notes_slide.notes_text_frame.text=notes
        outline.append({'slide':len(prs.slides),'title':title,'speaker_notes':notes})
        return s
    def image(s,path,x,y,w,h):
        with Image.open(path) as im:iw,ih=im.size
        scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale
        s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
    def table(s,headers,rows,y=1.9,widths=None,font=17):
        shape=s.shapes.add_table(len(rows)+1,len(headers),Inches(.55),Inches(y),Inches(12.2),Inches(4.4)).table
        if widths:
            for col,w in zip(shape.columns,widths):col.width=Inches(w)
        for i,row in enumerate([headers]+rows):
            for j,value in enumerate(row):
                cell=shape.cell(i,j);cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string('244154' if i==0 else '1D3447')
                cell.text=str(value)
                for p in cell.text_frame.paragraphs:p.font.name='Aptos';p.font.size=Pt(font);p.font.color.rgb=RGBColor.from_string(TEAL if i==0 else WHITE);p.font.bold=i==0
        return shape
    s=slide('Punctures or printed graphics?', 'Opening, 30 seconds. The goal is to detect visible holes and through-tears even when box appearance is distracting. We have measured real-image baselines and tested generation; synthetic benefit remains unproven.','PACKAGE GENAI / 04 DEC 2026')
    text(s,.65,2,7,1.5,'Targeted synthetic data for\nvisible package inspection',34,TEAL,True)
    text(s,.65,4.1,7,1.3,'82 reviewed images · 66 source groups\nTwo trained approaches · Traced generation trials',23)
    image(s,LOCAL/'positive.jpg',8.1,1.8,4.4,4.8)
    s=slide('A narrow target with a practical cost','40 seconds. Users are parcel-inspection operators. False positives cause extra inspections; false negatives miss visible defects. Neither prediction proves contents safety. A dent without a hole is negative for this task. Explicitly distinguish physical damage from our target label.')
    text(s,.65,1.95,7.5,3.7,'Input: one RGB photograph of a cardboard box\nOutput: visible puncture / through-tear, or no visible target defect\nFalse alarm → extra manual inspection\nMiss → visible defect passes inspection',25)
    text(s,8.45,2.1,4.2,3.7,'Not predicted:\ncontents damage\nhidden surfaces\nshipping safety',25,ORANGE)
    text(s,.65,6.3,11.8,.4,'Motivation: damage-like graphics are documented by Amazon Science (2022); this is not proof of causation in our model.',14,MUTED)
    s=slide('The proposal changed because the evidence changed','40 seconds. We narrowed all package damage to visible holes and tears. Prompted holes often failed, so the current promising route preserves real damage and generates nearby appearance. The contribution is the controlled comparison, not inventing synthetic data or logos.')
    table(s,['Original proposal','Evidence','Current direction'],[
        ['All visible damage','Crushing and tears need different labels','Punctures and through-tears'],
        ['Generate convincing damage','No holes, halos and miniature-box artifacts','Preserve real defects; edit surface context'],
        ['Does synthetic data help?','Already studied in parcel inspection','Targeted vs equal-budget generic edits']],font=20)
    s=slide('Three papers shaped the method','50 seconds. These are scientific papers, not the industry motivation article. Kim and Lee directly address parcels; Parcel3D shows simulation and existing logo randomization; DefectFill shows that domain-specific defect synthesis needs more than a prompt. Full eight-field comparison is in the midterm report.','PREVIOUS WORK / METHODS & DATA')
    table(s,['Paper / year','Task and method','Dataset'],[
        ['Kim & Lee / 2024','YOLOv5m + StyleGAN3/ADA\nParcel damage types','Conveyor images\n10,987 real + 2,776 generated'],
        ['Parcel3D / 2023','CubeRefine R-CNN\n3D shape reconstruction','13k+ simulated scenes\nReal cuboid parcel benchmark'],
        ['DefectFill / 2025','SD2 inpainting + LoRA\nDefect/object/attention losses','MVTec AD\n10 objects quantified']],widths=[2.7,5,4.5],font=18)
    s=slide('Reuse the methods; do not overclaim novelty','50 seconds. The results use different metrics and datasets and cannot be ranked against ours. Parcel3D already adds logos and labels. Our proposed contribution is an empirical targeted-versus-generic experiment on real photographs. Novelty is still a carefully bounded hypothesis.','PREVIOUS WORK / FINDINGS & DECISIONS')
    table(s,['Paper','Metric / reported result','Limitation → our decision'],[
        ['Kim & Lee','mAP: 0.94 → 0.98 with staged appearance/status detection','Private controlled-setting data → evaluate real photographs and error types'],
        ['Parcel3D','Mesh AP50: 70.7 synthetic damaged; 32.3 real intact (different subsets)','Domain gap; real damaged labels absent → no sim-to-real or logo novelty claim'],
        ['DefectFill','Bottle localization AP: 0.96 vs reproduced AnoDiff 0.91','Needs defect references/masks → review outputs; preserve observed damage']],widths=[2,4.8,5.4],font=16)
    s=slide('The dataset is small, imbalanced and auditable','45 seconds. 139 hand-sorted candidates from the 3972-file BoxCondition export. All 139 match source hashes and decode; 33 uncertain plus 24 additional exclusions leave 82. Every candidate is 640x640. Publisher metadata declares CC BY 4.0; upstream stock-photo ownership is not independently verified. Do not call it 82 independent boxes.','DATA / EDA')
    image(s,OUT/'data_overview.png',.6,1.8,12.1,3.8)
    text(s,.65,5.85,12,1.05,'64.6% positives → class weighting + balanced accuracy\nAlternate views → group-aware folds; 66 groups, not 82 independent boxes',22)
    s=slide('The model sees pixels, not our folder names','35 seconds. Original broad damage labels were replaced by the reviewed puncture labels. Images are resized to 224 without cropping away edge damage, then normalized. Score values are not calibrated probabilities. All example images shown here are from the published development collection.','CONCRETE INPUT / OUTPUT')
    image(s,LOCAL/'negative.jpg',.65,1.95,3.7,3.7);image(s,LOCAL/'positive.jpg',4.8,1.95,3.7,3.7);image(s,LOCAL/'input_224.png',9.2,2.4,2.7,2.7)
    text(s,.7,5.85,3.8,.8,'ID 24: no visible puncture',19,TEAL)
    bp79=float(idmap['79']['probability_punctured']);fp79=float(next(r for r in fpred if r['id']=='79')['probability_punctured'])
    text(s,4.85,5.75,3.85,1.05,f'ID 79: true label 1\nFrozen: 0 (score {bp79:.2f})\nFine-tuned: 1 (score {fp79:.2f})',16,ORANGE)
    text(s,9.0,5.55,3.5,1,'640×640 → 224×224\nImageNet normalization',18)
    s=slide('Two trained approaches, the same evaluation folds','45 seconds. The first classifier is genuinely trained logistic regression on frozen pretrained features. The alternative adapts the last residual block and head. Each held-out fold is predicted by a model trained on the other two. No validation-based checkpoint selection; eight fixed epochs. This is development CV with no final test.','BASELINE / INITIAL ALTERNATIVE')
    table(s,['Reference','Frozen features + LR','Fine-tuned ResNet18'],[
        ['Training-fold majority','ImageNet ResNet18 → 512 features','ImageNet initialization'],
        ['No image learning','Scaler + balanced logistic regression\nC=1; threshold=0.5','Last block + head; 8 epochs\nAdamW 1e-4; batch 16'],
        ['Same evaluation images','3 fixed grouped folds\n82 images / 66 groups','Same folds; mild flip/brightness\nNo checkpoint tuning']],font=18)
    s=slide('A small gain, with a real tradeoff','50 seconds. Read the counts, not just accuracy. Fine-tuning gains one correct image, reducing false alarms by three but adding two misses. This is not compelling evidence of superiority. No generated image trained either model. Bootstrap interval is descriptive, and no deployment claim is justified.','INITIAL MEASURABLE RESULTS')
    image(s,OUT/'model_comparison.png',.65,1.8,12,3.9)
    text(s,.7,5.9,12,.9,'Fine-tuning: 79.3% accuracy · 75.4% balanced accuracy\nThree fewer false alarms, but two additional missed punctures',23,TEAL)
    s=slide('Errors point to experiments, not proven causes','45 seconds. These are baseline errors; the category counts total 18. Crushed negatives dominate false alarms. Printed/taped and edge damage appear among misses. These are visible contexts and suspected mechanisms, not proof of model attention or evidence that graphics caused the mistake.','ERROR ANALYSIS')
    for j,i in enumerate([0,3,69,79]):image(s,LOCAL/f'error_{i}.jpg',.65+j*3.1,1.9,2.85,2.85)
    for j,caption in enumerate(['Crushed negative\nFalse alarm','Taped negative\nFalse alarm','Corner tear\nMissed defect','Side tear\nMissed defect']):text(s,.7+j*3.1,4.9,2.9,1,caption,18)
    text(s,.7,6.1,12,.65,'14 false alarms: deformation 8 · tape/creases 4 · scene scale 1 · graphic/source 1\n4 misses: printed/taped damage 2 · corner/side tear 2',16,MUTED)
    s=slide('Generate the distraction; preserve the real defect','45 seconds. Eighteen candidates across four traced batches. The hole-generation route failed in several ways. The promising alternative adds printed graphics to a real punctured source. The edit mask is above the protected tear; pixel equality is checked. Two variants share one source and are not training evidence.','GENAI / CONTROLLED ITERATION')
    image(s,LOCAL/'positive.jpg',.65,1.8,3.8,3.8)
    image(s,ROOT/'outputs/synthetic_feasibility_v4/graphic_above_damage_label1_seed43/mask.png',4.75,1.8,3.8,3.8)
    image(s,ROOT/'outputs/synthetic_feasibility_v4/graphic_above_damage_label1_seed43/candidate.png',8.85,1.8,3.8,3.8)
    text(s,.7,5.8,3.8,.7,'Real puncture',21);text(s,4.8,5.8,3.8,.7,'Editable region',21);text(s,8.9,5.8,3.8,.7,'Synthetic printed symbol',21,TEAL)
    s=slide('Rejected outputs are part of the result','35 seconds. Four early positives had no hole. Some outputs looked like a miniature box; sharper source images still caused halos and changed lettering. We preserve failed trials and do not trust a prompt as a label. Counts cover the four reviewed batches only, not every historical attempt.','GENERATION / QUALITY CONTROL')
    image(s,ROOT/'outputs/synthetic_feasibility_v2/review_crops_00.jpg',.65,1.85,8.1,4.5)
    text(s,9,2,3.7,4.4,'18 traced candidates\n5 valid-label controls\n9 rejected\n2 hole prototypes\n2 visual pilot variants\n0 used in training',22)
    s=slide('A completion plan based on the current evidence','45 seconds. These are internal dates, not an official final deadline. Daniel owns each task. First strengthen the data and reserve untouched real evaluation data. Then generate matched edits on both classes and compare equal budgets. Negative results are valid. The final task is the presentation and repository submission.','COMPLETION PLAN')
    table(s,['Task / owner: Daniel','Target','Output','Risk → fallback'],[
        ['Data, groups, untouched test','7 Dec','Locked manifest','Too few designs → development CV only'],
        ['Matched generic / targeted edits','9 Dec','20–30 reviewed per method','Artifacts → restrict edit types'],
        ['Controlled comparison','12 Dec','Metrics / seeds / errors','Unstable gain → report uncertainty'],
        ['Frozen final evaluation','15 Dec','Real-test report if valid','Leakage → defer final claims'],
        ['Final PPT + repository submission','18 Dec','Aligned deliverables','Date change → revise internal targets']],widths=[4.1,1.1,2.8,4.2],font=15)
    s=slide('Detailed metrics and uncertainty','Appendix. Do not interpret confidence intervals as full training uncertainty. This bootstrap resamples known groups from fixed out-of-fold predictions. The interval includes the uncertainty of sampling this collection, not new seeds or domain shift.','APPENDIX / RESULTS')
    image(s,OUT/'confusion_matrices.png',.65,1.8,7.7,4.6)
    lo,hi=comparison['paired_group_bootstrap_95_interval']
    text(s,8.7,2,3.95,4.5,f"Puncture recall\n92.5% → 88.7%\nPrecision\n77.8% → 81.0%\nAccuracy change: +1.2 pp\nGroup bootstrap: {lo*100:.1f} to {hi*100:.1f} pp",21)
    s=slide('Scope, reproducibility and remaining limits','Appendix. Main results are reproducible with the original source files, reviewed manifest, fixed folds and scripts. Exact package versions are recorded. Remaining issues include source ownership, subjective labels, unknown physical identities, small sample size and lack of untouched test data. Do not imply synthetic improvement has been established.','APPENDIX / HONEST LIMITS')
    text(s,.7,1.9,11.9,4.8,'Published: reviewed hashes/groups/folds, scripts, metrics and generation logs\nSource: BoxCondition v1; local export declares CC BY 4.0\nUpstream stock-photo provenance is not independently verified\nNo untouched final test set; groups are a conservative approximation\nNo measured synthetic-data benefit; no calibrated confidence scores\nOne small collection is not a deployment benchmark',24)
    s=slide('Sources and artifact map','Appendix. All paper results are attributed and not directly compared to our metrics. The midterm report contains the full comparison, error counts and dated plan. Slide images are illustrative excerpts from the attributed development dataset; source files are not packaged separately.','APPENDIX / REFERENCES')
    text(s,.65,1.85,12.1,4.95,'Kim & Lee (2024), CMC 80(1), 195–215. doi:10.32604/cmc.2024.052070\nNaumann et al. (2023), Parcel3D, CVPR Workshops. arXiv:2304.08994\nSong et al. (2025), DefectFill, CVPR. arXiv:2503.13985\nData: ttttt / BoxCondition v1, Roboflow; publisher declares CC BY 4.0\nGuide: apartsin.com/teaching/guides/midterm-presentation.html\nRepository: github.com/mozezaki/package-damage-genai\nFull evidence: docs/MIDTERM_REVIEW.md; reports/midterm/',19)
    prs.save(SLIDES/'Package_GenAI_Midterm.pptx')
    (SLIDES/'midterm_outline.json').write_text(json.dumps(outline,indent=2))
    (SLIDES/'midterm_speaker_notes.md').write_text('# Midterm speaker notes\n\n'+'\n\n'.join(f"## {r['slide']}. {r['title']}\n\n{r['speaker_notes']}" for r in outline),encoding='utf-8')
    print(json.dumps({'slides':len(prs.slides),'comparison':comparison},indent=2))

if __name__=='__main__':main()
