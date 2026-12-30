#!/usr/bin/env python3
"""R13 detached source-observation adverse-law stress; no held learning."""
import argparse,collections,gzip,itertools,json
from pathlib import Path
import numpy as np
import confirm_temporal_bridge as confirm
from temporal_bridge_benchmark import records,event,state,features,observed_transition,obj,render,law
from source_protocol_common import canonical,sha,require
SEEDS=(6413,6473);WORLDS=('sparse','dense_shared','dense_context','parity3','group_law','conflict')

def target(world,seed,r):
 rng=np.random.default_rng(seed+77031);z=state(event(r['first'].encode()));d=r['domain'];g=r['group']
 if world in ('sparse','conflict'):return np.array([z[i]*sgn for i,sgn in law(seed)[d]])
 if world in ('dense_shared','dense_context'):
  W=rng.normal(size=(8,8));W=W if world=='dense_shared'or d==0 else rng.normal(size=(8,8));return np.where(W@z>=0,1,-1)
 if world=='parity3':
  # Three-way products not present in the input chart's first or adjacent pair blocks.
  triples=list(itertools.combinations(range(8),3));idx=rng.choice(len(triples),8,replace=False);sign=rng.choice([-1,1],8);return np.array([np.prod(z[list(triples[i])])*sgn*(1 if d==0 else (-1 if j%2 else 1))for j,(i,sgn)in enumerate(zip(idx,sign))])
 if world=='group_law':
  rng=np.random.default_rng(seed+1000*g+19*d);return z[rng.permutation(8)]*rng.choice([-1,1],8)
 raise ValueError(world)
def render_second(r,y):
 a=event(r['first'].encode());s,t=a['sender'],a['recipient'];s,t=(s,t)if y[0]==1 else(t,s)
 return render(a['context'],'copper'if y[7]==1 else'bronze',obj(s['name'],s['ref'],y[1],y[3],y[5]),obj(t['name'],t['ref'],y[2],y[4],y[6]),r['template'])
def world_records(seed,world):
 rows=[];rng=np.random.default_rng(seed+991)
 for r in records(seed):
  y=target(world,seed,r);z=dict(r);z['second']=render_second(r,y);z['raw']=z['first']+'; '+z['second'];z['id']=sha(z['raw'].encode())[:32];z['y']=observed_transition(z['first'].encode(),z['second'].encode()).tolist();require(np.array_equal(z['y'],y),'actual observed second event exactly reconstructs hidden law');rows.append(z)
  if world=='conflict'and z['split']=='fit'and rng.random()<.30:
   alt=y.copy();alt[int(rng.integers(8))]*=-1;v=dict(z);v['second']=render_second(r,alt);v['raw']=v['first']+'; '+v['second'];v['id']=sha(v['raw'].encode())[:32];v['y']=observed_transition(v['first'].encode(),v['second'].encode()).tolist();rows.append(v)
 require(len({r['id']for r in rows})==len(rows),'distinct literal source observations')
 return rows

def strict_assess(matrix,rows):
 out=[]
 for r in rows:
  x=features(r['first'].encode());p=matrix@x;t=observed_transition(r['first'].encode(),r['second'].encode());ok=p*t>1e-8;out.append(dict(id=r['id'],group=r['group'],domain=r['domain'],joint=bool(ok.all()),correct=ok.tolist(),prediction=p.tolist()))
 return out

def counts(rows):
 z=collections.defaultdict(list)
 for r in rows:z[r['domain']].append(r)
 return {str(d):dict(n=len(v),joint=sum(x['joint']for x in v),individual=sum(sum(x['correct'])for x in v))for d,v in z.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 f=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'receipts.jsonl.gz').open('wb'),mtime=0);results=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for seed in SEEDS:
  for world in WORLDS:
   rows=world_records(seed,world);(out/f'{seed}_{world}_sources.json').write_text(canonical(rows)+'\n');fitcal=[r for r in rows if r['split']!='held'];held=[r for r in rows if r['split']=='held'];cal=[r for r in fitcal if r['split']=='cal'];fit=[r for r in fitcal if r['split']=='fit'];by=collections.defaultdict(set)
   for r in fit:by[r['first']].add(tuple(r['y']))
   conflict=sum(len(v)>1 for v in by.values())/len(by)
   for order in ((0,1),(1,0)):
    matrices={}
    def receive(r):
     emit(dict(world=world,**r))
     if r['kind']=='panel':matrices[(r['mode'],r['phase'])]=np.array(r['operator'])
    try:confirm.run(seed,fitcal,order,receive)
    except RuntimeError as err:
     rec=dict(kind='gate',seed=seed,world=world,order=order,qualified=False,reason='dose_or_structure_refusal',detail=str(err),conflict_fraction=conflict);emit(rec);results.append(rec);continue
    pred={k:strict_assess(m,cal)for k,m in matrices.items()};final={m:counts(pred[m,1])for m in confirm.MODES};adapt=final['adaptive'];joint=sum(v['joint']for v in adapt.values())/len(cal);other=max(sum(v['joint']for v in final[m].values())/len(cal)for m in confirm.MODES if m!='adaptive');old={r['id']:r for r in pred['adaptive',0]if r['domain']==order[0]};aft={r['id']:r for r in pred['adaptive',1]if r['domain']==order[0]};oldok=sum(x['joint']for x in old.values());ret=sum(x['joint']and aft[k]['joint']for k,x in old.items());gg=collections.defaultdict(list)
    for r in pred['adaptive',1]:gg[(r['domain'],r['group'])].append(r)
    group_rates={f'{d}-{g}':sum(x['joint']for x in z)/len(z)for (d,g),z in gg.items()};qualified=conflict<=.10 and all(v['joint']/v['n']>=.8 for v in adapt.values())and oldok>0 and ret/oldok>=.9 and joint-other>=.1 and min(group_rates.values())>=.8
    # Frozen held diagnostics only AFTER gate decision; no model mutation.
    rec=dict(kind='gate',seed=seed,world=world,order=order,qualified=qualified,conflict_fraction=conflict,cal=final,cal_joint=joint,best_other_cal=other,old_cal_correct=oldok,old_cal_retained=ret,cal_group_rates=group_rates);emit(rec)
    hp={m:strict_assess(matrices[m,1],held)for m in confirm.MODES};hp0={m:strict_assess(matrices[m,0],held)for m in confirm.MODES};metrics={m:counts(z)for m,z in hp.items()};oldheld={}
    for m in confirm.MODES:
     b={r['id']:r for r in hp0[m]if r['domain']==order[0]};z={r['id']:r for r in hp[m]if r['domain']==order[0]};oldheld[m]=dict(old_correct=sum(r['joint']for r in b.values()),old_retained=sum(r['joint']and z[k]['joint']for k,r in b.items()))
    emit(dict(kind='held_after_gate',seed=seed,world=world,order=order,qualified=qualified,held=metrics,old_held=oldheld,predictions=hp));results.append(dict(rec,held=metrics,old_held=oldheld))
 f.close();(out/'summary.json').write_text(canonical(results)+'\n')
if __name__=='__main__':main()
