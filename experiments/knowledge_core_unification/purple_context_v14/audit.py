"""Detached exact no-learning registration stage audit."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v10'/'audit.py'
spec=importlib.util.spec_from_file_location('p10audit',src);a10=importlib.util.module_from_spec(spec);spec.loader.exec_module(a10)
a5=a10.a5;a5.NAMES=a10.NAMES[4091]
STEPS=('declaration','encode','sensory','proposal')
def verify(d,prior,vocab):
 assert d['seed']==4091 and d['mode']=='profile'and d['verified_A_replay']and d['source_only_bank']
 p=d['panels'];a=d['lessons'];assert len(a)==16 and a==prior['lessons']and prior['gate']
 names={'initial','L1','L2','L4','A2','A4'}
 for n in names:assert p[n]==prior['panels'][n]
 assert set(p)==names|{'A_'+k for k in STEPS}
 assert all(x['exact']for x in p['A4']['rows'])and set(d['changes'])==set(STEPS)
 for k,q in d['changes'].items():
  assert q['chemistry_ticks']==q['cortex_ticks']==q['sll_updates']==0 and q['cache_added']>=0
  assert q['changed_branches']==sorted(set(q['changed_branches']))and q['changed_core_fields']==sorted(set(q['changed_core_fields']))
 calls=a+sum([q['rows']for q in p.values()],[])
 for x in a:a5.verify_call(x,True,vocab)
 for q in p.values():
  assert {x['key']for x in q['rows']}=={f'held-{j}-{i}-giver'for j in (0,1)for i in (0,1)}and len(q['rows'])==4
  for x in q['rows']:a5.verify_call(x,False,vocab)
 return dict(seed=4091,verified_A_replay=True,changes=d['changes'],old_equality={k:a10.paired(p['A4'],p['A_'+k])for k in STEPS},panels={k:a5.summarize(q)for k,q in p.items()},updates=sum(x['updates']for x in a),ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());z=verify(json.loads(a.raw.read_text()),json.loads(a.prior.read_text()),vocab)
 out=dict(status='EXPOSED_ACTUAL_SOURCE_ENROLLMENT_STAGE_PROFILE',release=False,physical_ticks=z['ticks'],sll_updates=z['updates'],native_free_calls=z['free_calls'],result=z)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls']);print(z['changes']);print(z['old_equality'])
if __name__=='__main__':main()
