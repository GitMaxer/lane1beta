"""Cross-check compact donor Y43 summary with three qualified audit JSONs, not raw owner replay."""
from pathlib import Path
import json,sys,hashlib
D=Path(sys.argv[1]);root=D/'yellow/y43';x=json.loads((root/'summary_3761.json').read_text());missing=x['missing_STOP'];out=[]
for a in x['arms']:
 p=root/'evidence'/('3761-'+a['arm']+'.audit.json');assert json.loads(p.read_bytes())==a
 assert a['seed']==3761 and a['training_ticks']==2520 and a['actual_rehearsals']==36 and a['actual_acquisitions']==252 and a['eventful']==72
 assert a['phases'][-1]['post_exact']==a['final_exact'] and all(z['new_after']+z['old_after']==z['post_exact'] and z['new_before']+z['old_before']==z['pre_exact']for z in a['phases'])
 for j,ids in a['selections'].items():
  assert len(ids)==len(set(ids))==12
  contexts=[int(i.split('-')[1])for i in ids];assert all(c<2*(int(j)-1)for c in contexts)
  assert len(set(contexts))==2*(int(j)-1) and len(set(contexts.count(c)for c in contexts))==1
 out.append(dict(arm=a['arm'],summary_audit_exact=True,audit_sha=hashlib.sha256(p.read_bytes()).hexdigest(),raw_sha=a['raw_sha256'],final=a['final_exact'],learned_EOS=a['learned_EOS'],retained_prior=a['phases'][-1]['retained_prior'],raw_replayed=False))
assert len(set(a['initial_baseline_sha']for a in x['arms']))==1
r=dict(scope='compact donor receipt internal consistency, not independent raw replay',arms=out,missing_STOP=missing)
(D/'compact_y43_check.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
