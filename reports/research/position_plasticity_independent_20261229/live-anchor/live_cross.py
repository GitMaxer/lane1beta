"""Exact replay of prior direction/sham, crossed full-vocabulary W/read decomposition."""
import argparse,hashlib,json
from pathlib import Path
import torch
from direction_credit import run as historical_run
from independent_run import edit
from absolute_onset import score
from probe import sha

def cross(ids,W0,W1,x0,x1,target,r0,r1):
    z=[x0@W0,x0@W1,x1@W0,x1@W1]
    assert sha(z[0])==r0['logit_sha'] and sha(z[3])==r1['logit_sha']
    ss=[score(ids,v,target) for v in z];j=ids.index(target);k=ids.index(r1['rival'])
    m=[float(v[j]-v[k]) for v in z];dW=m[1]-m[0];dX=m[2]-m[0];inter=m[3]-m[2]-m[1]+m[0]
    return dict(cross=[dict(stage=s,margin=q['margin'],rival=q['rival'],rank=q['rank'],argmax=q['argmax'],logit_sha=q['logit_sha']) for s,q in zip(('old_read_old_W','old_read_new_W','new_read_old_W','new_read_new_W'),ss)],fixed_rival=r1['rival'],fixed=m,W_only=dW,read_only=dX,interaction=inter,delta=m[3]-m[0],read_cos=float(torch.nn.functional.cosine_similarity(x0,x1,dim=0)),read_norms=[float(x0.norm()),float(x1.norm())],read_delta=float((x1-x0).norm()))

def run(a):
    observed=[]
    def capture(c,qs,wave):
        l=c.spiking_language_loop;w=l.w_projector.detach().clone();ids=list(l.token_ids);rows=[]
        for q in qs:
            if not q['teacher']:continue
            for r in q['rows']:
                x=torch.tensor(r['read'],dtype=w.dtype);assert sha(x@w)==r['logit_sha'];rows.append((q['i'],q['history_index'],dict(r),x))
        observed.append((wave,w,ids,rows))
    f=edit(historical_run,[("st=state(c);ss=dict(wave=wave,state=st,rng=rng(),queries=qs);snaps.append(ss)","st=state(c);ss=dict(wave=wave,state=st,rng=rng(),queries=qs);snaps.append(ss);cross_capture(c,qs,wave)")],"live-cross-exact",dict(cross_capture=capture))
    r=f(a); prior=json.loads((a.out/f'{a.seed}_{a.boundary}_{a.mode}.json').read_text());assert json.loads(json.dumps(r,allow_nan=False))==prior,'historical exact native receipt mismatch'
    (w0,W0,ids0,rows0),(w1,W1,ids1,rows1)=observed;assert w0==a.boundary and w1==w0+1 and ids0==ids1 and len(rows0)==len(rows1)
    results=[]
    for (i,h,u,x),(i1,h1,v,y) in zip(rows0,rows1):
        assert (i,h,u['pos'],u['target'])==(i1,h1,v['pos'],v['target']) and u['correct_prefix'] and v['correct_prefix']
        row=dict(i=i,history=h,pos=u['pos'],target=u['target'],fresh=[u['fresh'],v['fresh']],before_margin=u['margin'],after_margin=v['margin'],old_rival=u['rival'],new_rival=v['rival'])
        if u['fresh'] and v['fresh']:row.update(cross(ids0,W0,W1,x,y,u['target'],u,v))
        results.append(row)
    return dict(seed=a.seed,boundary=a.boundary,mode=a.mode,source=r['source'],source_digest=r['source_digest'],exact_receipt=True,prior_sha256=hashlib.sha256((a.out/f'{a.seed}_{a.boundary}_{a.mode}.json').read_bytes()).hexdigest(),physical_ticks=r['physical_ticks'],SLL=r['scored'],rows=results)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--result',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,),required=True);p.add_argument('--mode',choices=('direction','sham'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.dir=a.raw;a.result=a.result.resolve()
 r=run(a);f=a.result/f'cross_{a.seed}_{a.mode}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
