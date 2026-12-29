"""Independent scalar/chronology receipt audit; publishes no raw model state."""
import argparse,collections,hashlib,json,math
from pathlib import Path
SEEDS=(4021,4023)
MODES=('off','context','sham')
ATTR={4021:(('amber','violet','silver'),('green','orange','black')),4023:(('yellow','blue','white'),('purple','red','brown'))}
EOS=50256
def target(seed,key,vocab):
 i,j,_=key.split(':');return vocab['Ġ'+ATTR[seed][int(i)][int(j)]]
def verify_call(x,mode,train):
 assert x['ticks']>=0 and x['prep']['row']==int(x['key'].split(':')[0])
 assert x['prep']['status']=='exact_same_lease_row_candidate'
 assert all(r['vocab']==50257 and r['applied']==(mode!='off') and r['capture']['applied']==r['applied']for r in x['reads'])
 fs=[f[0]for r in x['reads']for f in r['frames']]
 assert len(fs)<=x['ticks']
 # Free decoding branch restore can repeat frame IDs if it explores, but
 # greedy single beam here should keep the actual native token chronology.
 assert all(a<b for a,b in zip(fs,fs[1:]))
 if train:
  assert sum(r['updates']for r in x['learn'])==x['updates'];assert len(x['learn'])<=2
  for r,q in zip(x['learn'],x['reads']):
   assert r['pos']==q['pos'] and r['eventful']==q['eventful']
   assert math.isfinite(r['loss']) and r['readout_delta']>=0 and r['mesh_encoder_delta']>=0
 else:assert not x['learn'] and x['restored']
def pairs(panel):
 result=[]
 for k in (0,1):
  a,b=[next(x for x in panel if x['key']==f'{k}:{j}:held')for j in (0,1)]
  assert a['prep']['selected']==b['prep']['selected'] and a['prep']['row']==b['prep']['row']
  x,y=a['reads'][0],b['reads'][0]
  assert x['pos']==y['pos']==0
  z={name: x['capture'][name]!=y['capture'][name]for name in ('before','mixed','encoded')}
  for idx,name in ((1,'router'),(2,'mesh'),(3,'spikes')):z[name]=[f[idx]for f in x['frames']]!=[f[idx]for f in y['frames']]
  z.update(read=x['read']!=y['read'],scores=x['logits']!=y['logits'],winner=x['winner']!=y['winner'],both_eventful=x['eventful']and y['eventful'],both_exact=a['exact']and b['exact'])
  result.append(z)
 return {k:sum(r[k]for r in result)for k in result[0]}
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank'] and d['training_module']=='spiking'
 p=d['panels'];lessons=d['lessons'];b=d['B_lessons'];assert len(lessons)==48
 assert set(p)>=set(('initial','A4','A8','A12'))
 for rnd in range(1,13):
  z=[r for r in lessons if r['wave']==rnd];assert len(z)==4 and {r['key']for r in z}=={f'{i}:{j}:train'for i in (0,1)for j in (0,1)}
 akeys={f'{i}:{j}:held'for i in (0,1)for j in (0,1)}
 for name in ('initial','A4','A8','A12'):
  assert {x['key']for x in p[name]}==akeys and len(p[name])==4
 gate=not any(x['exact']for x in p['initial'])and all(x['eventful']for x in p['initial'])and all(x['exact']for x in p['A12'])
 assert d['gate']==gate
 if gate:
  assert set(p)=={'initial','A4','A8','A12','B0','A_after_B','B4'}and len(b)==8
  assert {x['key']for x in p['B0']}=={x['key']for x in p['B4']}=={'0:2:held','1:2:held'}
  assert {x['key']for x in p['A_after_B']}==akeys
  for r in range(13,17):assert {x['key']for x in b if x['wave']==r}=={'0:2:train','1:2:train'}
 else:assert not b and set(p)=={'initial','A4','A8','A12'}
 rows=lessons+b;allcalls=rows+sum(p.values(),[])
 stable={}
 for x in allcalls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in rows:verify_call(x,mode,True)
 for xs in p.values():
  for x in xs:
   verify_call(x,mode,False)
   t=target(seed,x['key'],vocab)
   exact=x['emitted']==[t]and x['decisions']==[t,EOS]and x['eventful']and x['eos']
   assert x['exact']==exact and x['first']==(bool(x['decisions'])and x['decisions'][0]==t)
 assert all(d['negative'].values())
 panels={name:dict(n=len(xs),first=sum(x['first']for x in xs),exact=sum(x['exact']for x in xs),eos=sum(x['eos']for x in xs),eventful=sum(x['eventful']for x in xs),ticks=sum(x['ticks']for x in xs),premature_eos=sum(bool(x['decisions'])and x['decisions'][0]==EOS for x in xs),no_decision=sum(not x['decisions']for x in xs),correct_content_wrong_finish=sum(x['first']and not x['exact']for x in xs),wrong_content=sum(bool(x['decisions'])and x['decisions'][0]!=EOS and not x['first']for x in xs),stable_partner_pairs=pairs(xs)if name in ('initial','A4','A8','A12','A_after_B')else None)for name,xs in p.items()}
 # Classwise counts, no actual output/token IDs nor per-case model state.
 stats=lambda rr:dict(lessons=len(rr),updates=sum(x['updates']for x in rr),positions=sum(len(x['learn'])for x in rr),eventful=sum(y['eventful']for x in rr for y in x['learn']),scored=sum(y['loss_status']=='scored'for x in rr for y in x['learn']),blocked=sum(x['blocked']for x in rr),ticks=sum(x['ticks']for x in rr),mean_loss=sum(y['loss']for x in rr for y in x['learn'])/max(1,sum(len(x['learn'])for x in rr)))
 rounds={str(i):stats([x for x in rows if x['wave']==i])for i in sorted({x['wave']for x in rows})}
 positions={}
 for pos in (0,1):
  zs=[z for x in lessons for z in x['learn']if z['pos']==pos]
  scored=[z for z in zs if z['loss_status']=='scored']
  positions[str(pos)]=dict(attempted=len(zs),scored=len(scored),updates=sum(z['updates']for z in zs),mean_scored_loss=sum(z['loss']for z in scored)/max(1,len(scored)),mean_readout_delta=sum(z['readout_delta']for z in scored)/max(1,len(scored)),mean_mesh_encoder_delta=sum(z['mesh_encoder_delta']for z in scored)/max(1,len(scored)))
 return dict(seed=seed,mode=mode,gate=gate,panels=panels,A=stats(lessons),B=stats(b),rounds=rounds,positions=positions,ticks=sum(x['ticks']for x in allcalls),native_free_calls=sum(len(xs)for xs in p.values()),negatives_passed=sum(d['negative'].values()),stable_rows=len(stable))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   d=json.loads((a.raw/f'{seed}_{mode}.json').read_text());z=verify(d,vocab);r.append(z)
 result=dict(status='NATIVE_SLL_SCOPED_ACQUISITION',source_only_bank=True,release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A']['updates']+z['B']['updates']for z in r),native_free_calls=sum(z['native_free_calls']for z in r))
 a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result['physical_ticks'],result['sll_updates'],result['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['A'])
if __name__=='__main__':main()
