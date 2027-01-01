import json
from pathlib import Path
from collections import defaultdict,Counter
p=Path(__file__).parent
files=lambda glob:[json.loads(f.read_text())for f in sorted(p.glob(glob))]
held=files('held_*.json');stage=files('staged_*.json');screen=files('screen_*.json');heap=files('heap_*.json')
metrics=held[0]['results']['flat'];tot={m:{k:sum(x['results']['flat'][m][k]for x in held)for k in ('correct','wrong','false_negative_target','positive','negative','selected')}for m in metrics}
by=defaultdict(Counter)
for x in held:
    for r in x['flat']:
        for m,g in x['frozen'].items():
            z=r['metrics'][m];select=z['best']is not None and z['best']+1e-8<g['maximum']and (z['gap']is None or z['gap']>g['margin']+2e-8)
            by[r['kind']][m+'_correct']+=int(select and z['correct']);by[r['kind']][m+'_false']+=int(select and not z['correct']);by[r['kind']][m+'_n']+=1
out=dict(metrics=tot,cue_families=dict(by),candidate_scores=sum(x['comparison']['eligible_slot_scores']for x in held),mutation_scores=sum(y['comparison']['eligible_slot_scores']for x in held for y in x['revisions']),held=[{k:v for k,v in x.items()if k not in ('flat','geo')}for x in held],staged=[{k:v for k,v in x.items()if k!='rows'}|dict(counts={m:{z:sum(r[z]for r in rr)for z in ('eligible','decoded','pages')}for m,rr in x['rows'].items()})for x in stage],screen=[{k:v for k,v in x.items()if k!='rows'}|dict(counts={m:{z:sum(r['modes'][m][z]for r in x['rows'])for z in ('pruned','total','pages','remaining_pages')}for m in metrics})for x in screen],heap=heap)
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
