"""Same-source owner crowding with count-only receipt verifier."""
import argparse,collections,json,subprocess,time
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,core,capture,codes,receipt,gate
from ziwago.organism.trainer_handoff import runtime_source_sha256
SOURCES=('The record.','The object.','The reference.')
PAIRS=(('field mathematics','field crops'),('terminal computer','terminal airport'),('cell biology','cell prison'),('charge battery','charge legal'))
UNKNOWN=('strange purple trace','distant empty horizon')
def freeze(rec):return tuple(tuple(x) for x in rec) if rec is not None else None
def counts(owners):
 return collections.Counter(freeze(o['receipt']) for o in owners.values() if o['receipt'] is not None)
def count_gate(returned,owners,rows,multiplicity):
 q=freeze(receipt(rows))
 if q is None or multiplicity.get(q,0)!=1:return None
 match=[i for i in dict.fromkeys(returned) if i in owners and freeze(owners[i]['receipt'])==q and owners[i]['source']==rows[-1]['ids']]
 return match[0] if len(match)==1 else None
@torch.no_grad()
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ticks=0;results=[];snapshots=[];t0=time.monotonic()
 for seed in (73,74):
  h=core(a,seed).life.hippo.episodic
  banks={k:core(a,seed).life.hippo.episodic.vsa_dht for k in ('stock','anchor','pre','ordered')}
  owners={};targets={}
  # Rotate insertion order between source families.
  for i,source in enumerate(SOURCES):
   order=list(range(8));order=order[i:]+order[:i]
   for j in order:
    hist=list(PAIRS[j//2]);hist=hist if j%2==0 else hist[::-1]
    obs=capture(a,seed,hist,source,'central');ticks+=len(obs);cs=codes(h,obs)
    ep=[banks[k].store_composite_episode(v,salience=.5,ca1_mismatch=.1) for k,v in cs.items()]
    assert len(set(ep))==1
    owners[ep[0]]=dict(source=obs[-1]['ids'],receipt=receipt(obs),rows=obs,codes=cs)
    targets[i,j]=ep[0]
  multiplicity=counts(owners);assert len(multiplicity)==24 and set(multiplicity.values())=={1}
  snapshots.append(dict(seed=seed,owners=owners,counts=[[list(k),v] for k,v in multiplicity.items()]))
  for i,source in enumerate(SOURCES):
   for j in range(8):
    hist=list(PAIRS[j//2]);hist=hist if j%2==0 else hist[::-1]
    for variant,state,qhist,licensed in [('repeat','central',hist,True),('low','low',hist,True),('high','high',hist,True),('unknown','central',[UNKNOWN[j%2],hist[-1]],False)]:
     rows=capture(a,seed,qhist,source,state);ticks+=len(rows);cs=codes(h,rows)
     target=targets[i,j] if licensed else None
     same={n for n,o in owners.items() if o['source']==rows[-1]['ids']};assert len(same)==8
     record={}
     for k,v in cs.items():
      rs={}
      for top in (5,8,16,24):
       z=banks[k].retrieve_multiprobe(v,ca1_mismatch=.35,top_k=top);ret=z['top_episode_ids']
       rs[str(top)]=dict(returned=ret,scores=z['top_scores'],inspected=z['inspected_records'],full=gate(ret,owners,rows),count=count_gate(ret,owners,rows,multiplicity),all_same=same.issubset(ret))
      record[k]=rs
     results.append(dict(seed=seed,source=i,context=j,variant=variant,licensed=licensed,target=target,rows=rows,results=record))
   print(seed,i,ticks,'sec',round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=ticks,sll_updates=0,banks=snapshots,queries=results),f,separators=(',',':'),allow_nan=False);f.write('\n')
 print('done',ticks,len(results))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
