"""Independent audit of native P03 receipts; exports scalar aggregates only."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
SEEDS=(4031,4033);MODES=('legacy','context','position','joint','sham')
ATTR={4031:(('pink','gray','gold'),('cream','navy','coral')),4033:(('bronze','olive','tan'),('cyan','plum','rust'))}
EOS=50256
def target(seed,key,vocab):
 i,j,_=key.split(':');return vocab['Ġ'+ATTR[seed][int(i)][int(j)]]
def mean(x):return statistics.mean(x)if x else None
def verify_call(x,train,seed,vocab):
 assert x['ticks']>=0 and x['prep']['row']==int(x['key'].split(':')[0])
 assert x['prep']['status']=='exact_same_lease_row_candidate' and len(x['reads'])==len(x['metrics'])
 frames=[f[0]for z in x['reads']for f in z['frames']];assert len(frames)<=x['ticks'] and all(a<b for a,b in zip(frames,frames[1:]))
 for r,m in zip(x['reads'],x['metrics']):
  assert r['vocab']==50257 and r['applied'] and r['capture']['applied']
  assert r['pos']==m['position'] and r['eventful']==m['eventful']
  assert m['correct_prefix']==(not r['prefix'] if r['pos']==0 else r['prefix']==[target(seed,x['key'],vocab)])
  assert all(math.isfinite(m[k])for k in ('content_minus_eos','content_minus_other','eos_minus_other','eos_minus_content'))
  assert abs(m['content_minus_eos']+m['eos_minus_content'])<1e-10
  assert abs((m['content_minus_other']-m['eos_minus_other'])-m['content_minus_eos'])<1e-9
  assert 1<=m['target_rank']<=50257
 if x['phase_cos']is not None:
  assert len(x['reads'])==2 and all(r['eventful']for r in x['reads'])and abs(x['phase_cos'])<=1.00001
 if train:
  assert sum(q['updates']for q in x['learn'])==x['updates'];assert len(x['learn'])<=2
  for a,b in zip(x['learn'],x['reads']):assert a['pos']==b['pos']and a['eventful']==b['eventful']
 else:
  assert x['restored']and not x['learn'];t=target(seed,x['key'],vocab)
  exact=x['emitted']==[t]and x['decisions']==[t,EOS]and x['eventful']and x['eos']
  assert x['exact']==exact and x['first']==(bool(x['decisions'])and x['decisions'][0]==t)

def pair_counts(xs):
 z=[]
 for k in (0,1):
  a,b=[next(x for x in xs if x['key']==f'{k}:{j}:held')for j in (0,1)]
  assert a['prep']['selected']==b['prep']['selected']and a['prep']['row']==b['prep']['row']
  x,y=a['reads'][0],b['reads'][0];assert x['pos']==y['pos']==0
  r={n:x['capture'][n]!=y['capture'][n]for n in ('before','mixed','encoded')}
  for idx,n in ((1,'router'),(2,'mesh'),(3,'spikes')):r[n]=[f[idx]for f in x['frames']]!=[f[idx]for f in y['frames']]
  r.update(read=x['read']!=y['read'],scores=x['logits']!=y['logits'],winner=x['winner']!=y['winner'],both_eventful=x['eventful']and y['eventful'],both_exact=a['exact']and b['exact']);z.append(r)
 return {k:sum(r[k]for r in z)for k in z[0]}
def summarize_panel(p,fully):
 xs=p['rows'];on=[x['metrics'][0]for x in xs if x['metrics']and x['metrics'][0]['eventful']]
 stop=[m for x in xs for m in x['metrics']if m['position']==1 and m['eventful']and m['correct_prefix']]
 out=dict(n=len(xs),first=sum(x['first']for x in xs),exact=sum(x['exact']for x in xs),eventful=sum(x['eventful']for x in xs),eos=sum(x['eos']for x in xs),premature_eos=sum(bool(x['decisions'])and x['decisions'][0]==EOS for x in xs),wrong_content=sum(bool(x['decisions'])and x['decisions'][0]!=EOS and not x['first']for x in xs),no_decision=sum(not x['decisions']for x in xs),ticks=sum(x['ticks']for x in xs),partner_cosine_mean=mean(p['partner_cosines']),partner_cosine_n=len(p['partner_cosines']),eventful_onsets=len(on),mean_content_vs_eos=mean([x['content_minus_eos']for x in on]),mean_content_vs_other=mean([x['content_minus_other']for x in on]),content_beats_eos=sum(x['content_minus_eos']>0 for x in on),content_beats_other=sum(x['content_minus_other']>0 for x in on),eventful_true_prefix_stops=len(stop),stop_beats_both=sum(x['eos_minus_other']>0 and x['eos_minus_content']>0 for x in stop))
 if fully:out['partner_pairs']=pair_counts(xs)
 if 'native_release_applied'in p:out['native_release_applied']=p['native_release_applied']
 return out

def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank'];p=d['panels'];lessons=d['lessons'];b=d['B_lessons']
 assert len(lessons)==16
 for rnd in range(1,5):
  z=[r for r in lessons if r['wave']==rnd];assert len(z)==4 and {r['key']for r in z}=={f'{i}:{j}:train'for i in (0,1)for j in (0,1)}
 assert lessons[0]['key']=='0:0:train'and lessons[1]['key']=='0:1:train'
 akeys={f'{i}:{j}:held'for i in (0,1)for j in (0,1)}
 names={'initial','L1','L2','L4','A4'};assert set(p)>=names
 if mode in ('legacy','joint'):assert 'A4_release'in p;names.add('A4_release')
 for n in names:assert {x['key']for x in p[n]['rows']}==akeys and len(p[n]['rows'])==4
 gate=not any(x['exact']for x in p['initial']['rows'])and all(x['eventful']for x in p['initial']['rows'])and all(x['exact']for x in p['A4']['rows'])
 assert gate==d['gate']
 if gate:
  assert len(b)==4;names.update(('B0','A_after_B','B2'))
  assert {x['key']for x in p['B0']['rows']}=={x['key']for x in p['B2']['rows']}=={'0:2:held','1:2:held'}
  assert {x['key']for x in p['A_after_B']['rows']}==akeys
 else:assert not b
 assert set(p)==names
 allcalls=lessons+b+sum([q['rows']for q in p.values()],[]);stable={}
 for x in allcalls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in lessons+b:verify_call(x,True,seed,vocab)
 for k,q in p.items():
  for x in q['rows']:verify_call(x,False,seed,vocab)
 assert all(d['negative'].values())
 panels={k:summarize_panel(q,k not in ('B0','B2'))for k,q in p.items()}
 def find(name,key):return next(x for x in p[name]['rows']if x['key']==key)
 old1,old2=find('L1','0:0:held'),find('L2','0:0:held');new2=find('L2','0:1:held')
 early=dict(old_was_acquired=not find('initial','0:0:held')['exact']and bool(old1['exact']),old_after_other=bool(old2['exact']),new_after_other=bool(new2['exact']),old_after_other_eventful=bool(old2['eventful']),old_after_other_rank=old2['metrics'][0]['target_rank']if old2['metrics'][0]['eventful']else None,old_before_other_margin_eos=old1['metrics'][0]['content_minus_eos']if old1['metrics'][0]['eventful']else None,old_after_other_margin_eos=old2['metrics'][0]['content_minus_eos']if old2['metrics'][0]['eventful']else None,old_after_other_margin_other=old2['metrics'][0]['content_minus_other']if old2['metrics'][0]['eventful']else None)
 def stats(rr):
  cos=[x['phase_cos']for x in rr if x['phase_cos']is not None]
  return dict(lessons=len(rr),updates=sum(x['updates']for x in rr),positions=sum(len(x['learn'])for x in rr),eventful=sum(y['eventful']for x in rr for y in x['learn']),scored=sum(y['loss_status']=='scored'for x in rr for y in x['learn']),blocked=sum(x['blocked']for x in rr),ticks=sum(x['ticks']for x in rr),phase_cos_first_lesson=rr[0]['phase_cos']if rr else None,phase_cos_mean=mean(cos),phase_cos_n=len(cos))
 return dict(seed=seed,mode=mode,gate=gate,panels=panels,A=stats(lessons),B=stats(b),early=early,stable_rows=len(stable),ticks=sum(x['ticks']for x in allcalls),native_free_calls=sum(len(q['rows'])for q in p.values()),negatives_passed=sum(d['negative'].values()))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   d=json.loads((a.raw/f'{seed}_{mode}.json').read_text());z=verify(d,vocab);r.append(z)
 out=dict(status='NATIVE_PHASE_CONTEXT_FACTORIAL',source_only_bank=True,release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A']['updates']+z['B']['updates']for z in r),native_free_calls=sum(z['native_free_calls']for z in r))
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['A'],z['early'])
if __name__=='__main__':main()
