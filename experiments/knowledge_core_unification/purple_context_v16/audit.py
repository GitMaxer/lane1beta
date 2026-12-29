"""Detached audit of exposed actual B2 leaf-state interventions."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v13'/'audit.py'
spec=importlib.util.spec_from_file_location('p13audit',src);a13=importlib.util.module_from_spec(spec);spec.loader.exec_module(a13)
a3=a13.a3;SEED=4103;GROUPS=('chem','metabolic','intrinsic','membrane','mesh','all')
def verify(d,prior,vocab):
 assert d['seed']==SEED and d['verified_prior']and d['source_only_bank']
 assert set(d['restored_B'])==set(GROUPS)and all(d['restored_B'].values())
 assert set(d['changed_counts'])==set(GROUPS[:-1])
 for k,n in zip(GROUPS[:-1],(11,6,36,20,1)):assert 0<=d['changed_counts'][k]<=n
 p=d['panels'];a=d['lessons'];b=d['B_lessons'];assert len(a)==32 and a==prior['lessons']and len(b)==4 and b==prior['B_lessons'][:4]
 names={'initial','A2','A4','A8','B0','A_after_B2','B2'}
 for k in names:assert p[k]==prior['panels'][k]
 assert set(p)==names|{n+'_'+s for n in GROUPS for s in ('A','B')}
 ac={f'{i}:{j}:held'for i,j in ((0,0),(0,1),(1,0),(1,1))};bc={'0:2:held','1:2:held'}
 for n,q in p.items():
  is_b=n in ('B0','B2')or n.endswith('_B');assert {x['key']for x in q['rows']}==(bc if is_b else ac)and len(q['rows'])==(2 if is_b else 4)
  for x in q['rows']:a3.verify_call(x,False,SEED,vocab)
 for x in a+b:a3.verify_call(x,True,SEED,vocab)
 calls=a+b+sum([q['rows']for q in p.values()],[])
 return dict(seed=SEED,verified_prior=True,B_restorations=len(d['restored_B']),changed_counts=d['changed_counts'],panels={k:a3.summarize_panel(q,not(k in ('B0','B2')or k.endswith('_B')))for k,q in p.items()},cross_equalities={k:dict(vs_A8=a13.eq(p['A8'],p[k+'_A']),vs_B2=a13.eq(p['A_after_B2'],p[k+'_A']))for k in GROUPS},ticks=sum(x['ticks']for x in calls),updates=sum(x['updates']for x in a+b),free_calls=sum(len(q['rows'])for q in p.values()))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());z=verify(json.loads(a.raw.read_text()),json.loads(a.prior.read_text()),vocab)
 out=dict(status='EXPOSED_ACTUAL_NATIVE_LEAF_STATE_DIAGNOSTIC',release=False,physical_ticks=z['ticks'],sll_updates=z['updates'],native_free_calls=z['free_calls'],result=z)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls']);print(z['changed_counts']);print([(k,v['exact'],v['first'],v['eventful'],v['eventful_true_prefix_stops'])for k,v in z['panels'].items()]);print(z['cross_equalities'])
if __name__=='__main__':main()
