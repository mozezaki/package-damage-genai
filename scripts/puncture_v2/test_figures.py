from pathlib import Path
from collect_cohort import read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

dest=Path('../../reports/puncture_v2')
summary=read(dest/'test_summary.csv')
stats={(s['method'],s['domain']):s for s in summary}
names={'convnext':'ConvNeXt V2','dino':'DINOv2','siglip':'SigLIP 2'}
arms={'control':'300 real','real':'600 real','mixed':'300 real + 300 FLUX','synthetic':'600 FLUX','tune':'Mixed, last block tuned','zero':'Text only','real5':'5 real per class','real10':'10 real per class','mixed10':'5 real + 5 FLUX per class','synthetic10':'10 FLUX per class'}
def fmt(r):
    return f"{float(r['ba'])*100:.2f}" + (f" ± {100*float(r['ba_sd']):.2f}" if r['ba_sd'] else '')
lines=['# Visible punctures | Held-out results','',
'**The data do not establish a consistent augmentation benefit.** Adding 300 FLUX images to the same 300 real photos increased frozen SigLIP 2 balanced accuracy from 88.16% to 89.17%. The paired difference was +1.02 percentage points before rounding. Its 95% interval ranged from −1.55 to +3.74 points. The larger run also used 375 optimizer steps versus 190.','',
'On 94 punctured and 90 unpunctured real photos the mixed model caught four more holes and raised two more false alarms. At equal training size, replacing 300 of 600 real examples with FLUX changed balanced accuracy from 89.24% to 89.17%. Only 250 real photos overlapped between those draws.','',
'**The proposed fine-tuned SigLIP 2 had the highest observed real balanced accuracy, 93.57%.** Its matched seed 42 result exceeded frozen mixed training by 4.40 points. No fine-tuned real-only control was run, so this does not isolate a synthetic-data effect. DINOv2 trained on 600 real photos was the strongest frozen result at 92.48%.','',
'## Test comparison across all methods','',
'Balanced accuracy (BA) is the mean of recall and specificity. Higher is better except for the false-positive rate (FPR). The last three columns use real photos. The real and FLUX sets contain 184 and 135 images, respectively.','',
'| Encoder | Training or support | Runs | Real BA (%) | FLUX BA (%) | Recall (%) | FPR (%) | F1 (%) |',
'|---|---|---:|---:|---:|---:|---:|---:|']
for k,d in stats:
    if d!='real':continue
    r=stats[k,d]
    name,a=k.split('_',1)
    tag={'siglip_control':' (baseline)','siglip_mixed':' (augmentation)','siglip_tune':' (proposed, best)'}.get(k,'')
    lines.append(f"| {names[name]} | {arms[a]}{tag} | {r['runs']} | {fmt(r)} | {fmt(stats[k,'synthetic'])} | {100*float(r['recall']):.2f} | {100*float(r['fpr']):.2f} | {100*float(r['f1']):.2f} |")
lines+=['','Each row shows a single run or the mean across all runs. ± gives the sample SD in points across three training seeds or ten support draws. Zero observed seed variation in BA does not imply certainty on new photos. The primary interval separately resampled 146 real image groups 5,000 times, with no draws skipped.','',
'![Real test confusion matrices](TestErrors.png)','',
'Counts use the matched seed 42 runs. Rows give reviewed truth and columns give predictions. A missed hole is in the bottom left.','',
'## Crushed boxes and generalization','',
'In the real test set, the fine-tuned seed 42 model flagged 1 of 10 confirmed crushed negatives and 0 of 17 confirmed intact negatives. The other 63 negatives have unknown crush status. Both frozen control and mixed models flagged 2 of 10 crushed negatives and 1 of 17 intact negatives. The small annotated subgroup limits conclusions about deformation. On FLUX the tuned model flagged 0 of 31 crushed and 0 of 39 intact negatives.','',
'For SigLIP 2, training only on generated images reached 100% on FLUX but 82.60% on real images. This gap is consistent with easier generated examples or source-specific cues. It does not identify a cause.','',
'## Verification','',
'The evaluator reproduced all 56 validation configurations with zero score difference. The initial loader failed before any test inference and was corrected to match the training layer lookup. All 17,864 final scores were checked for roster coverage, labels and decision thresholds. No test results were used to select checkpoints.','',
'[Protocol](../../docs/FinalEvaluation.md) · [Per-run metrics](test_metrics.csv) · [Means and variation](test_summary.csv) · [Audit](test_audit.json)']
lines+=['','## Real test errors by source','',
'The seed 42 fine-tuned model missed 7 of 23 BoxCondition punctures, 1 of 69 Apizee punctures and both PackageV2 punctures. Both false alarms came from the 35 BoxCondition negatives. There were no false alarms among 37 Apizee or 18 PackageV2 negatives. Two PackageV2 positives cannot support a stable recall estimate.','',
'Visual inspection of all 12 errors found narrow edge tears, partially covered openings and heavily folded corners. Some examples with raised flaps may conflict with the closed-carton policy. These observations suggest possible failure modes, not established causes. Original labels and all test results were retained.']
(dest/'TestResults.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
fig,axs=plt.subplots(1,3,figsize=(12,4.5))
fig.subplots_adjust(top=.75,bottom=.19,wspace=.42,left=.09,right=.98)
fig.suptitle('SigLIP 2 on 184 real test photos',fontsize=18,weight='bold',color='#163849')
for ax,key,title in zip(axs,['siglip_control','siglip_mixed','siglip_tune'],['300 real','300 real + 300 FLUX','Mixed + fine-tuning']):
    row=stats[key,'real']
    a=np.array([int(float(row[k])) for k in ('tn','fp','fn','tp')]).reshape(2,2)
    ax.imshow([[1,0],[0,1]],cmap=matplotlib.colors.ListedColormap(['#fce6d7','#12675f']))
    ax.set_title(title,pad=10,weight='bold')
    for i,j in np.ndindex(2,2):
        ax.text(j,i,str(a[i,j]),ha='center',va='center',fontsize=23,weight='bold',color='white' if i==j else '#842d11')
    ax.set_xticks([0,1],['No hole','Hole'])
    ax.set_yticks([0,1],['No hole','Hole'])
    ax.set_xlabel('Prediction')
    ax.tick_params(length=0,pad=7)
    for s in ax.spines.values():s.set_visible(False)
axs[0].set_ylabel('Reviewed label')
fig.text(.5,.03,'Seed 42   •   Counts of images   •   Green = correct     Peach = error',ha='center')
fig.savefig(dest/'TestErrors.png',dpi=150)
