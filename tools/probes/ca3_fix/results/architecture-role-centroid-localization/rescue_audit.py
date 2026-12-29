"""Read-only Stage30 actual retry addendum, no native execution or output changes."""
import contextlib,io,runpy,gzip,json
from pathlib import Path
import numpy as np
root=Path(__file__).parent
with contextlib.redirect_stdout(io.StringIO()):
 ns=runpy.run_path(str(root/'audit.py'))
evaluate=ns['evaluate']
p=root.parent/'architecture-role-bilinear-physiology/2069-intact-results/2069-intact-main.jsonl.gz'
n=[json.loads(l)for l in gzip.open(p,'rt')]
rows=[z['row']for z in n if z['stage']=='free' and z['label']=='after_A720' and z['row']['contrast']=='active']
assert len(rows)==24
train=[z for z in rows if z['split']=='train'];cross=[z for z in rows if z['pair'].split('-')[1].endswith(('_p2','_p3'))];new=[z for z in rows if z['split']=='heldout'and z not in cross]
assert len(train)==len(cross)==len(new)==8
out={}
for mode in ('quiet2','ado75','theta2'):
 q=[z['row']for z in n if z['stage']=='free' and z['label']=='after_A720_'+mode]
 assert len(q)==8 and all(x['exact_eos']and x['full_rank'][0]['eventful']for x in q)
 r={z['case_id']:z for z in q};hybrid=[r.get(x['case_id'],x)for x in train]
 assert sum(x['full_rank'][0]['eventful']for x in hybrid)==8
 out[mode]={'train_recovered':len([z for z in train if z['case_id']in r]),
             'crossed':evaluate(hybrid,cross,'read'),'new_object':evaluate(hybrid,new,'read'),
             'retry_read_sha':[z['distributions'][0]['read']['sha']for z in q]}
# leave unchanged crossed measurements; do not infer unconditional treated crossed outcomes.
a,b,c=[out[m]['retry_read_sha']for m in ('quiet2','ado75','theta2')]
out['retry_hash_equality']={'quiet_vs_ado':sum(x==y for x,y in zip(a,b)),'quiet_vs_theta':sum(x==y for x,y in zip(a,c)),'ado_vs_theta':sum(x==y for x,y in zip(b,c))}
print(json.dumps(out,indent=2,allow_nan=False))
