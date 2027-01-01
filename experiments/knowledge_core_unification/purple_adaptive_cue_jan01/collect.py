import json
from pathlib import Path
from collections import defaultdict,Counter
p=Path(__file__).parent
files=lambda glob:[json.loads(f.read_text())for f in sorted(p.glob(glob))]
held=files('held_*.json');width=files('width_234*.json');heap=files('heap_*.json')
tot={}
for label,z in held[0]['results']['flat'].items():
    tot[label]={}
    for m in z:
        a={k:sum(x['results']['flat'][label][m][k]for x in held)for k in ('correct','wrong','false','clone_false','positive','negative','selected','identifiable_errors')}
        fam=defaultdict(Counter)
        for x in held:
            for k,v in x['results']['flat'][label][m]['families'].items():fam[k].update(v)
        a['families']=dict(fam);tot[label][m]=a
out=dict(metrics=tot,candidate_features=sum(x['comparison']['eligible_slot_scores']for x in held),mutation_features=sum(y['comparison']['eligible_slot_scores']for x in held for y in x['revisions']),held=[{k:v for k,v in x.items()if k not in ('flat','geo')}for x in held],width=width,heap=heap,reference_uncertainty={k:v['uncertainty']for k,v in json.loads((p/'width_uncertainty.json').read_text()).items()})
assert all(x['candidates']==heap[0]['candidates']for x in heap)
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
