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
        text(s,.55,7.08,11.5,.23,'Daniel | Package GenAI | Validation results',10,MUTED)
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
    s=slide('Punctures or printed graphics?', 'Opening, 30 seconds. The goal is to detect visible holes and through-tears even when box appearance is distracting. We have measured real-image baselines and tested generation; synthetic benefit remains unproven.','PACKAGE GENAI / 13 DEC 2026')
    text(s,.65,2,7,1.5,'Targeted synthetic data for\nvisible package inspection',34,TEAL,True)
    text(s,.65,4.1,7,1.3,'219 images / 163 conservative groups\n200 edits reviewed / 32 matched pairs',23)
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
    s=slide('How prior work shaped the experiment','50 seconds. The results use different metrics and datasets and cannot be ranked against ours. Parcel3D already adds logos and labels. Our proposed contribution is an empirical targeted-versus-generic experiment on real photographs. Novelty is still a carefully bounded hypothesis.','PREVIOUS WORK / FINDINGS & DECISIONS')
    table(s,['Paper','Metric / reported result','Limitation → our decision'],[
        ['Kim & Lee','mAP: 0.94 → 0.98 with staged appearance/status detection','Private controlled-setting data → evaluate real photographs and error types'],
        ['Parcel3D','Mesh AP50: 70.7 synthetic damaged; 32.3 real intact (different subsets)','Domain gap; real damaged labels absent → no sim-to-real or logo novelty claim'],
        ['DefectFill','Bottle localization AP: 0.96 vs reproduced AnoDiff 0.91','Needs defect references/masks → review outputs; preserve observed damage']],widths=[2,4.8,5.4],font=16)
    s=slide('Main dataset v1: 219 accepted real images','45 seconds. 419 images were reviewed across the pilot and two new batches. 117 were held or uncertain; 83 of the remaining 302 were excluded during screening. This leaves 219 accepted images, 107 positives and 112 negatives. All decode and match source hashes; all are 640 by 640. The 300-image target was aspirational, not a course requirement.','DATA / EDA')
    table(s,['Stage','Images','Meaning'],[
        ['Reviewed','419','Pilot + two new human-reviewed batches'],
        ['Held / uncertain','117','Excluded before decisive-label screening'],
        ['Further exclusions','83','Scope, ambiguity or photographic provenance'],
        ['Accepted v1','219','107 punctured / 112 not punctured']],widths=[3.3,1.4,7.5],font=19)
    s=slide('Reserve real test data; keep related images together','40 seconds. Splits were fixed before model results. Conservative filename, perceptual and visual links approximate related boxes. They do not prove physical independence. All 75 retained pilot images and identified relatives stay in training. No recorded group crosses splits. Test images were labeled and screened but never evaluated by the model.','DATA / LEAKAGE CONTROL')
    table(s,['Split','Images','Negative / positive','Groups'],[
        ['Training','133','56 / 77','82'],['Validation','43','28 / 15','43'],['Reserved test','43','28 / 15','38'],
        ['Total','219','112 / 107','163 conservative groups']],font=20)
    text(s,.6,6.45,12,.42,'No exact duplicates. Related photos stay together to prevent leakage across splits.',16,TEAL)
    s=slide('From a real photo to a prediction','40 seconds. These are the first two validation rows in manifest order. The 640-square photographs are resized without cropping and normalized with ImageNet statistics. The scores are uncalibrated.','BASELINE / EXAMPLES')
    import os
    raw=Path(os.getenv('BOX_DATA',str(ROOT/'data/raw/boxcondition_v1')))
    manifest=list(csv.DictReader((ROOT/'reports/main_dataset/v1/manifest.csv').open()))
    validation=[r for r in manifest if r['split']=='validation']
    for i,r in enumerate(validation[:2]):
        x=.65+i*6.2
        path=raw/r['path']
        image(s,path,x,1.82,3.45,3.45)
        thumb=LOCAL/f'val{i}.png'
        with Image.open(path) as im:
            ImageOps.exif_transpose(im).convert('RGB').resize((224,224),Image.Resampling.BILINEAR).save(thumb)
        image(s,thumb,x+3.58,2.36,2.25,2.25)
        text(s,x,5.43,5.9,.45,['Puncture detected   /   score 0.913','No puncture detected   /   score 0.0004'][i],18,TEAL,True)
    text(s,.65,6.18,12,.7,'Both predictions are correct. Each example shows the 640 × 640 source and its 224 × 224 input.',16)
    s=slide('How the baseline learns from 133 photos','35 seconds. A frozen pretrained feature extractor reduces what we need to learn from a small sample. Fit the scaler only on training features. Class weights address the unequal training counts. No test features are extracted.','BASELINE / PROTOCOL')
    text(s,.7,1.9,12,4.9,'Resize the full RGB photo to 224 × 224 and normalize\nFrozen ImageNet ResNet18 extracts 512 features\nStandardize using training data only\nFit class-balanced logistic regression with C = 1 and seed 42\nFlag a puncture when the score reaches 0.5\nEvaluate on 43 real validation photos',23)
    s=slide('41 of 43 validation images classified correctly','50 seconds. Accuracy is 95.35 percent and balanced accuracy 94.88 percent. There is one false alarm and one missed puncture. A constant negative rule would get 65.12 percent. This is one small validation set, not final-test performance. It cannot be compared as a controlled improvement over the old 82-image pilot. The matched comparison follows.','INITIAL MEASURABLE RESULTS')
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    ax.barh(['Punctures','No puncture'],[100*14/15,100*27/28],color='#157572')
    for i,t in enumerate(['14 of 15 detected   (93.3%)','27 of 28 cleared   (96.4%)']):
        ax.text(4,i,t,color='white',weight='bold',va='center')
    ax.set(xlim=(0,100),xlabel='Correct predictions within each class (%)')
    fig.tight_layout()
    fig.savefig(OUT/'validation_recall.png',dpi=150)
    plt.close(fig)
    image(s,OUT/'validation_recall.png',.6,1.9,7.1,4.45)
    text(s,8.1,2.05,4.65,4.3,'Accuracy  95.35%\\nBalanced accuracy  94.88%\\nPuncture precision, recall and F1 each reached 93.33%.\\nOne false alarm and one missed puncture.',20)
    s=slide('The model missed a tear and flagged a printed box','45 seconds. The miss shows a tear with tape and a complex scene. The false alarm shows printing and a folded or crushed corner. These contexts do not reveal where the model looked. Fourteen validation images have graphics, with one false alarm; the other 29 have one miss. Graphics are not established as the dominant problem. Do not change labels or discard errors after observing predictions.','ERROR ANALYSIS')
    image(s,ROOT/'outputs/main_dataset/final_audit/main_validation_errors.jpg',.7,1.8,11.9,4.6)
    text(s,.7,6.5,12,.35,'Test a closer crop for small tears and more intact printed boxes for false alarms.',18,TEAL)
    batch=ROOT/'outputs/flux_main_200_v1'
    report=json.loads((ROOT/'reports/main_dataset/flux_comparison/results.json').read_text())
    s=slide('One real puncture, two training edits','40 seconds. Early SDXL attempts sometimes produced no hole or an artificial edge. Instead I used FLUX.2 klein 4B to edit the context of real training photos. Pair 091 passed manual review. FLUX can redraw the whole image, so checking the label is essential.','SYNTHETIC DATA / PAIR 091')
    for i,(file,caption) in enumerate([('source','Original photo'),('generic','Generic surface wear'),('targeted','Targeted printed graphic')]):
        image(s,batch/'pair_091'/(file+'.png'),.6+i*4.1,1.8,3.85,3.85)
        text(s,.6+i*4.1,5.8,4,.5,caption,17,TEAL,True)
    text(s,.6,6.42,12,.5,'FLUX.2 klein 4B   /   50 training photos × 2 pairs × 2 edits   /   200 candidates',17)
    s=slide('109 of 200 edits passed human review','40 seconds. Reject implausible wraps, hidden or invented damage and edits with no visible change. The review judged realism and label preservation. Acceptance is not accuracy. Of 109 accepted edits, 45 lack an accepted partner. We kept 64 for the comparison.','GENERATION / QUALITY CONTROL')
    fig,ax=plt.subplots(figsize=(7.2,3.35))
    labels=['Straps','Generic wear','Tape','Graphics']
    ax.barh(labels,[30,39,72.5,87.5],color=['#bb6030','#bb6030','#147672','#147672'])
    for i,n in enumerate(['6 / 20','39 / 100','29 / 40','35 / 40']):ax.text(2,i,n,va='center',color='white',weight='bold')
    ax.set(xlim=(0,100),xlabel='Accepted edits (%)')
    fig.tight_layout()
    fig.savefig(OUT/'flux_acceptance.png',dpi=155)
    plt.close(fig)
    image(s,OUT/'flux_acceptance.png',.6,1.95,7.7,4.05)
    image(s,batch/'pair_005/targeted.png',8.6,1.9,3.8,3.8)
    text(s,8.52,5.85,4.25,.85,'Rejected strap edit\nPair 005 • implausible wrapping',15,ORANGE)
    text(s,.6,6.15,7.8,.65,'91 rejected. Only 32 pairs passed on both sides.',18,TEAL)
    s=slide('All three models made the same two errors','55 seconds. The 32 pairs came from 25 source photos. Each method added 23 negatives and nine positives. The same classifier was refitted for each run. Average precision reflects the ranking over thresholds. Small shifts in scores did not change any decisions. With only 15 positives, each miss changes recall by 6.7 percentage points.','MATCHED EXPERIMENT / 43 REAL VALIDATION PHOTOS')
    results=report['validation']
    table(s,['Training data','Images','Accuracy','Balanced acc.','Recall','Avg. precision'],[[name,str(r['training_images']),f"{r['accuracy']:.2%}",f"{r['balanced_accuracy']:.2%}",f"{r['recall']:.2%}",f"{r['average_precision']:.4f}"] for name,r in zip(['Real only','Real + generic','Real + targeted'],[results[k] for k in ['real','generic','targeted']])],y=1.7,widths=[2.65,1.3,1.9,2.25,1.65,2.45],font=16)
    text(s,.6,6.29,12,.6,'32 extra images per method from the same 25 sources. No gain at the fixed threshold.',16,TEAL)
    s=slide('What remains before final submission','40 seconds. I own every task. These dates are internal planning targets. The test split stays locked until the protocol is frozen. Even a null result is useful if reported accurately.','COMPLETION PLAN / DANIEL / DECEMBER 2026')
    table(s,['Task','Due','Deliverable','Risk and fallback'],[
        ['Check groups and edit balance','15 Dec','Source audit','Uncertain identities → keep related groups together'],
        ['Repeat with several training seeds','18 Dec','Fine-tuning comparison','Unstable training → retain linear reference'],
        ['Review errors and freeze protocol','20 Dec','Metrics and decision rule','Few subgroup cases → report counts'],
        ['Evaluate once on real test photos','22 Dec','Test table and uncertainty','Leakage → defer test claims'],
        ['Prepare final slides and submit repository','24 Dec','Deck and runnable code','Setup fails → include saved outputs']],widths=[3.75,1.35,3,4.1],font=14)
    s=slide('Historical pilot: a different dataset and protocol','Appendix. These results are historical: 82 images in three grouped folds, before main v1. They are not a second model on the new split. Do not interpret confidence intervals as full training uncertainty. This bootstrap resamples known groups from fixed out-of-fold predictions. The interval includes the uncertainty of sampling this collection, not new seeds or domain shift.','APPENDIX / HISTORICAL 82-IMAGE PILOT')
    image(s,OUT/'confusion_matrices.png',.65,1.8,7.7,4.6)
    lo,hi=comparison['paired_group_bootstrap_95_interval']
    text(s,8.7,2,3.95,4.5,f"Puncture recall\n92.5% → 88.7%\nPrecision\n77.8% → 81.0%\nAccuracy change: +1.2 pp\nGroup bootstrap: {lo*100:.1f} to {hi*100:.1f} pp",21)
    s=slide('Scope, reproducibility and remaining limits','Appendix. Main results are reproducible with the original source files, reviewed manifest, fixed folds and scripts. Exact package versions are recorded. Remaining issues include source ownership, subjective labels, unknown physical identities, small sample size and only 43 reserved test images. Do not imply synthetic improvement has been established.','APPENDIX / HONEST LIMITS')
    text(s,.7,1.9,11.9,4.8,'Project files include reviewed hashes/groups/folds, scripts, metrics and generation logs\nSource: BoxCondition v1; local export declares CC BY 4.0\nUpstream stock-photo provenance is not independently verified\n43 real test images reserved; groups are a conservative approximation\nNo validation gain at threshold 0.5. Scores are uncalibrated.\nOne small collection is not a deployment benchmark',24)
    s=slide('Sources and artifact map','Appendix. All paper results are attributed and not directly compared to our metrics. The midterm report contains the full comparison, error counts and dated plan. Slide images are illustrative excerpts from the attributed development dataset; source files are not packaged separately.','APPENDIX / REFERENCES')
    text(s,.65,1.85,12.1,4.95,'Kim & Lee (2024), CMC 80(1), 195–215. doi:10.32604/cmc.2024.052070\nNaumann et al. (2023), Parcel3D, CVPR Workshops. arXiv:2304.08994\nSong et al. (2025), DefectFill, CVPR. arXiv:2503.13985\nData: ttttt / BoxCondition v1, Roboflow; publisher declares CC BY 4.0\nGuide: apartsin.com/teaching/guides/midterm-presentation.html\nRepository: github.com/mozezaki/package-damage-genai\nEvidence in docs/MIDTERM_REVIEW.md and reports/main_dataset/flux_comparison/',19)
    for row in outline:
        if row['slide']==6:
            text(prs.slides[5],.6,6.45,12,.45,'BoxCondition v1  /  All labels present. 75 missing surface tags per attribute remain unknown.',15,TEAL)
    prs.save(SLIDES/'Package_GenAI_Midterm.pptx')
    (SLIDES/'midterm_outline.json').write_text(json.dumps(outline,indent=2))
    (SLIDES/'midterm_speaker_notes.md').write_text('# Midterm speaker notes\n\n'+'\n\n'.join(f"## {r['slide']}. {r['title']}\n\n{r['speaker_notes']}" for r in outline),encoding='utf-8')
    print(json.dumps({'slides':len(prs.slides),'comparison':comparison},indent=2))

if __name__=='__main__':main()
