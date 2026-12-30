"""Paired actual replay and crossed tick-state / projector outcome audit."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v8'/'audit.py'
spec=importlib.util.spec_from_file_location('p08audit',src);a8=importlib.util.module_from_spec(spec);spec.loader.exec_module(a8)
a3=a8.a3;SEED=4103
CROSS=('Bbody_AW','Abody_BW','Abody_AW','Bbody_recover')
def eq(a,b):
 x={z['key']:z for z in a['rows']};y={z['key']:z for z in b['rows']};assert set(x)==set(y);r=[]
 for k in sorted(x):
  i,j=x[k],y[k];assert i['prep']['selected']==j['prep']['selected']and i['prep']['row']==j['prep']['row']
  p,q=i['reads'][0],j['reads'][0];d={n:int(p['capture'][n]==q['capture'][n])for n in ('before','mixed','encoded')}
  d.update(read=int(p['read']==q['read']),scores=int(p['logits']==q['logits']),winner=int(p['winner']==q['winner']),onset_eventful=int(p['eventful']==q['eventful']))
  r.append(d)
 return {k:sum(z[k]for z in r)for k in r[0]}
def verify(d,prior,vocab):
 assert d['seed']==SEED and d['verified_prior']and d['source_only_bank']
 assert set(d['restored_B'])==set(CROSS[:3])and all(d['restored_B'].values())
 p=d['panels'];a=d['lessons'];b=d['B_lessons'];assert len(a)==32 and a==prior['lessons']and len(b)==4 and b==prior['B_lessons'][:4]
 names={'initial','A2','A4','A8','B0','A_after_B2','B2'}
 for k in names:assert p[k]==prior['panels'][k]
 assert set(p)==names|{n+'_'+s for n in CROSS for s in ('A','B')}
 ac={f'{i}:{j}:held'for i,j in ((0,0),(0,1),(1,0),(1,1))};bc={'0:2:held','1:2:held'}
 for n,q in p.items():
  is_b=n in ('B0','B2')or n.endswith('_B');assert {x['key']for x in q['rows']}==(bc if is_b else ac)and len(q['rows'])==(2 if is_b else 4)
  for x in q['rows']:a3.verify_call(x,False,SEED,vocab)
 for x in a+b:a3.verify_call(x,True,SEED,vocab)
 assert len(d['recovery'])==6 and all(0<=q['extra']<=2 and 0<=q['ticks']<=4*q['extra']for q in d['recovery'])
 calls=a+b+sum([q['rows']for q in p.values()],[])
 return dict(seed=SEED,verified_prior=True,B_restorations=len(d['restored_B']),panels={k:a3.summarize_panel(q,not(k in ('B0','B2')or k.endswith('_B')))for k,q in p.items()},A8_vs_B2=eq(p['A8'],p['A_after_B2']),cross_equalities={k:dict(vs_A8=eq(p['A8'],p[k+'_A']),vs_B2=eq(p['A_after_B2'],p[k+'_A']))for k in CROSS},recovery=dict(extra=sum(q['extra']for q in d['recovery']),ticks=sum(q['ticks']for q in d['recovery'])),ticks=sum(x['ticks']for x in calls),updates=sum(x['updates']for x in a+b),free_calls=sum(len(q['rows'])for q in p.values()))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());z=verify(json.loads(a.raw.read_text()),json.loads(a.prior.read_text()),vocab)
 out=dict(status='EXPOSED_CROSS_TICK_ROOTS_PROJECTOR_DIAGNOSTIC',release=False,physical_ticks=z['ticks'],sll_updates=z['updates'],native_free_calls=z['free_calls'],result=z)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls']);print([(k,v['exact'],v['first'],v['eventful'],v['eventful_true_prefix_stops'])for k,v in z['panels'].items()]);print(z['cross_equalities'],z['recovery'])
if __name__=='__main__':main()
