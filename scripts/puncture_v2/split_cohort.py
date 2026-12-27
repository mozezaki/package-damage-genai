from collections import Counter, defaultdict
import random, re
from collect_cohort import read, write, root

rows = read(root/'inventory.csv')
parent = list(range(len(rows)))
def find(i):
    while parent[i]!=i:
        parent[i]=parent[parent[i]]
        i=parent[i]
    return i
def link(i,j):
    parent[find(i)]=find(j)

seen={}
pairs=[]
hashes=[]
for i,r in enumerate(rows):
    name=re.split(r'-(?:jpg|jpeg|png)(?:__|[-_])',r['original'],maxsplit=1)[0]
    key=(r['source'],r['scene'] or name)
    # Group likely camera bursts across exports when parcel IDs are unavailable.
    frame=re.match(r'IMG_(\d{4})_',name)
    timestamp=re.match(r'(\d{8}_\d{4})\d{2}',name)
    if frame:
        key=('camera',int(frame[1])//10)
    if timestamp:
        key=('minute',timestamp[1])
    link(i,seen.setdefault(key,i))
    hs=[int(h,16) for h in r['phash'].split()]
    for j,h in enumerate(hashes):
        d=min((h ^ x).bit_count() for x in hs)
        if d<=8:
            link(i,j)
            pairs.append(dict(a=r['original'],b=rows[j]['original'],distance=d,
                              disagreement=r['label']!=rows[j]['label'],i=i,j=j))
    hashes.append(hs[0])
if pairs:
    write(root/'similar.csv',pairs)
groups=defaultdict(list)
for i,r in enumerate(rows):
    groups[find(i)].append(r)
print('groups',len(groups),'largest',sorted(map(len,groups.values()))[-10:],
      'pairs',len(pairs),'disagree',sum(x['disagreement'] for x in pairs))
print('identical pixels',len(rows)-len(set(r['pixels'] for r in rows)))
assert len(rows)==len(set(r['pixels'] for r in rows))
splits={'train':.70,'validation':.15,'test':.15}
def strata(r):
    return (r['source'],r['label'])
total=Counter(map(strata,rows))
counts=Counter()
def assign(g,s):
    for r in g:
        r.update(split=s,review='approved')
        counts[s,strata(r)]+=1
free=[]
for i,g in groups.items():
    for r in g:
        r['group']=f'g{i:04}'
    locked={r['prior'] for r in g}-{'unassigned'}
    if len(locked)>1:
        raise ValueError('Conflicting previous split assignments')
    if locked:
        assign(g,next(s for s in splits if s in locked))
    else:
        free.append(g)
random.Random(42).shuffle(free)
for g in sorted(free,key=len,reverse=True):
    c=Counter(map(strata,g))
    def cost(s):
        return sum(n*(2*(counts[s,k]-total[k]*splits[s])+n)/total[k] for k,n in c.items())
    assign(g,min(splits,key=cost))
assert all(len({r['split'] for r in g})==1 for g in groups.values())
# Manually confirmed re-encoding of the same torn carton in two BoxCondition files.
duplicate=[r for r in rows if r['sha256']=='23ec713a511b0daf77a5d4646d07b27d98eaa0d94d6368054ea4fe838326675f']
assert len(duplicate)==1
assert any(r['sha256']=='812c7b5f130471e31bd1ffcde92f7b79ddc9a26758dfb7369b81b5db183cd60f' and r['group']==duplicate[0]['group'] for r in rows)
write(root/'excluded_duplicate.csv',duplicate)
final=[r for r in rows if r not in duplicate]
print(Counter((r['domain'],r['split'],r['label']) for r in final))
target=root/'manifest.csv'
if target.exists() and read(target)!=final:
    raise ValueError('Existing split differs. Use a new cohort before changing assignments.')
write(target,final)
