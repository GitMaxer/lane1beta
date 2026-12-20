"""Frozen past-only agreement map; held outcomes used solely for scoring.
FEC selects a single slot or no action on a separate validation block.
Artificial masking is a historical fidelity control, not a physical deficit.
"""
from pathlib import Path
import json
import numpy as np
import torch
from analyze_order_25 import predict
from ziwago.scco.qualified_reconstruction import ObservedEpisode,ExternalRepeat,ExternalCalibration
from ziwago.scco.context_recovery import OriginTrace
ROOT=Path(__file__).resolve().parent


def trace(row,a,seed,masked=None):
    x=a['primary'][:row['length']] if masked is None else masked
    return ObservedEpisode.seal(str(seed),0,row['id'],row['start'],x,a['prior'],row['segments'])

def fidelity(full,partial,recall,admitted,lo,hi):
    old=full[lo:hi].astype(bool);missing=old&~partial[lo:hi].astype(bool);added=recall.astype(bool)&~partial[lo:hi].astype(bool)&admitted
    return dict(tp=int((added&missing).sum()),fp=int((added&~old).sum()),missing=int(missing.sum()))

def sums(rows):
    z={k:sum(r[k] for r in rows) for k in ('tp','fp','missing')};z['precision']=z['tp']/max(1,z['tp']+z['fp']);z['recall']=z['tp']/max(1,z['missing']);return z

def controlled():
    result=[]
    for seed in (3201,3203,3209):
        rng=np.random.default_rng(seed);cal=ExternalCalibration(str(seed),0,6,max_pairs=12)
        stats={'union':[],'qualified':[]};exact={'union':0,'qualified':0};order={'union':0,'qualified':0};proposed=admitted=0
        def example(k,loss=False):
            y=int(rng.integers(2));gap=int(rng.choice([24,36]));x=np.zeros((gap+24,6),np.uint8);x[3,y]=1;x[gap+3,1-y]=1;x[-1,5]=1
            q=np.zeros((12,6),np.uint8);q[3,y]=int(rng.random()>.1);q[int(rng.integers(12)),2]=1;q[int(rng.integers(12)),3]=1
            if rng.random()<.2:q[3,1-y]=1 # contamination on otherwise reliable sources
            return x,q,y,gap
        for k in range(12):
            x,q,y,gap=example(k);t=ObservedEpisode.seal(str(seed),0,k,100*k,x,np.full(6,-1,np.int64),((0,12),(gap,gap+12)));cal.observe(t,ExternalRepeat.seal(t,0,t.end+1,q))
        m=cal.freeze()
        for k in range(12,52):
            x,q,y,gap=example(k);p=x.copy();p[:12]=0;t=ObservedEpisode.seal(str(seed),0,k,100*k,p,np.full(6,-1,np.int64),((0,12),(gap,gap+12)));r=ExternalRepeat.seal(t,0,t.end+1,q);h=m.reconstruct(t,r);proposed+=h.proposed;admitted+=h.admitted
            for kind,mask in [('union',np.ones_like(q,bool)),('qualified',h.admitted_mask)]:
                stats[kind].append(fidelity(x,p,q,mask,0,12));v=p.copy();v[:12]|=(q.astype(bool)&mask);exact[kind]+=int(np.array_equal(v,x));last=t.last(v);order[kind]+=int(last[0]>=0 and last[1]>=0 and last[0]!=last[1] and int(last[1]<last[0])==y)
        assert cal.freeze()==m
        result.append(dict(seed=seed,n=40,**{kind:{**sums(v),'exact':exact[kind],'correct_order':order[kind]} for kind,v in stats.items()},proposed=proposed,admitted=admitted))
    return dict(runs=result,aggregate={kind:{**sums([v[kind] for v in result]),'exact':sum(v[kind]['exact'] for v in result),'correct_order':sum(v[kind]['correct_order'] for v in result)} for kind in ('union','qualified')})


def probs(age,h):return predict(age.reshape(1,-1),h).softmax(1).numpy()[0]
def nll(p,y):return -float(np.log(max(1e-12,p[y])))
def distance(x):
    x=np.array(x,dtype=np.float64).reshape(len(x),-1);i=x@x.T;u=x.sum(1)[:,None]+x.sum(1)[None,:]-i
    return np.divide(u-i,u,out=np.zeros_like(u),where=u>0)

def report(rows,key):
    correct=sum(np.argmax(r[key])==r['target'] for r in rows);base=sum(np.argmax(r['base'])==r['target'] for r in rows)
    repaired=sum(np.argmax(r[key])==r['target'] and np.argmax(r['base'])!=r['target'] for r in rows);spoiled=sum(np.argmax(r[key])!=r['target'] and np.argmax(r['base'])==r['target'] for r in rows)
    return dict(n=len(rows),correct=int(correct),base_correct=int(base),repaired=int(repaired),spoiled=int(spoiled),nll=float(np.mean([nll(r[key],r['target']) for r in rows])) if rows else None)

def run():
    cap=json.loads((ROOT/'results'/'capture_32.json').read_text());runs=[];alltest=[];masked={'union':[],'qualified':[]};total_payload=total_dense=0;checks=0
    for s in cap['runs']:
        seed=s['seed'];rng=np.random.default_rng(seed+32)
        with np.load(ROOT/'results'/f'qualified32_{seed}.npz',allow_pickle=False) as d:a={k:d[k] for k in d.files}
        with np.load(ROOT/'results'/f'qualified32_head_{seed}.npz',allow_pickle=False) as d:h=tuple(torch.tensor(d[f'v{i}']) for i in range(3))
        cal=ExternalCalibration(str(seed),0,192,max_pairs=2*cap['cal']);val=[];test=[];model=None;prop=adm=0;geometry=[];localmasked={'union':[],'qualified':[]};eligible=[]
        for i,row in enumerate(s['rows']):
            ar={k:v[i] for k,v in a.items()};t=trace(row,ar,seed);x=t.events();prior=ar['prior'];base=probs(t.original(),h);assert np.array_equal(base,np.asarray(row['base']['probabilities'],np.float32));checks+=1
            total_payload+=t.payload_bytes;total_dense+=x.nbytes+prior.nbytes
            repeats=[ExternalRepeat.seal(t,j,int(ar['recall_starts'][j]),ar['repeats'][j]) for j in (0,1)]
            if row['stage']=='cal':
                for j,r in enumerate(repeats):
                    if row['base']['awake'] and row['branches'][j]['physical']['awake']:cal.observe(t,r)
                continue
            if model is None:model=cal.freeze();eligible=[int(model.eligible(j).sum()) for j in (0,1)]
            out=dict(target=row['target'],base=base.tolist(),id=row['id'],seed=seed,awake=row['base']['awake'] and all(z['physical']['awake'] for z in row['branches']));g={'base':t.original()}
            for j,r in enumerate(repeats):
                q=model.reconstruct(t,r);assert np.array_equal(q.age,row['branches'][j]['age']);assert np.array_equal(probs(q.age,h),np.asarray(row['branches'][j]['qualified']['probabilities'],np.float32));checks+=1
                old=OriginTrace.seal(t.episode,t.start,x,prior,t.segments);u=old.recover(t.episode,j,r.start,r.events());out[f'union{j}']=probs(u.age,h).tolist();out[f'qualified{j}']=probs(q.age,h).tolist();out[f'physical{j}']=row['branches'][j]['physical']['probabilities'];g[f'union{j}']=u.age;g[f'qualified{j}']=q.age
                if row['stage']=='test' and out['awake']:
                    prop+=q.proposed;adm+=q.admitted
                    lo,hi=t.segments[j];p=x.copy();p[lo:hi]&=(rng.random(p[lo:hi].shape)>=.5).astype(np.uint8)
                    mt=trace(row,ar,seed,masked=p);mq=model.reconstruct(mt,r)
                    for kind,mask in [('union',np.ones_like(r.events(),bool)),('qualified',mq.admitted_mask)]:localmasked[kind].append(fidelity(x,p,r.events(),mask,lo,hi))
            if out['awake']:
                (val if row['stage']=='val' else test).append(out)
                if row['stage']=='test':geometry.append(g)
        assert model is not None and cal.freeze()==model
        # One predeclared FEC criterion; validation only, same fixed head.
        baseval=report(val,'base');cand=[(report(val,f'qualified{j}'),j) for j in (0,1)]
        approved=[(r['nll'],j) for r,j in cand if len(val)>=3 and r['spoiled']==0 and baseval['nll']-r['nll']>=.01]
        chosen=min(approved)[1] if approved else None
        for row in test:row['fec']=row['base'] if chosen is None else row[f'qualified{chosen}']
        keys=['base','union0','union1','qualified0','qualified1','physical0','physical1','fec'];d0=distance([g['base'] for g in geometry]) if geometry else None
        psi={k:float(np.linalg.norm(distance([g[k] for g in geometry])-d0)/(np.linalg.norm(d0)+1e-12)) for k in keys[1:5]} if geometry else {}
        runs.append(dict(seed=seed,cal_pairs=cal.pairs,eligible=eligible,validation={k:report(val,k) for k in keys[:-1]},selected=chosen,test={k:report(test,k) for k in keys},proposed=prop,admitted=adm,masked={k:sums(v) for k,v in localmasked.items()},psi=psi,rows=test));alltest.extend(test)
        for k in masked:masked[k].extend(localmasked[k])
    return dict(controlled=controlled(),runs=runs,aggregate={k:report(alltest,k) for k in keys},masked={k:sums(v) for k,v in masked.items()},payload=dict(compressed=total_payload,dense=total_dense),replay_checks=checks)
if __name__=='__main__':
    import sys
    d=run();p=ROOT/'results'/'qualified_32.json'
    if '--verify' in sys.argv:assert json.loads(json.dumps(d,allow_nan=False))==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(json.dumps(d,indent=2,allow_nan=False))
    print('controlled',d['controlled']['aggregate']);print('physical',d['aggregate']);print('masked',d['masked']);print('payload',d['payload']);print('runs',[(s['seed'],s['cal_pairs'],s['eligible'],s['selected'],s['proposed'],s['admitted'],s['psi']) for s in d['runs']])
