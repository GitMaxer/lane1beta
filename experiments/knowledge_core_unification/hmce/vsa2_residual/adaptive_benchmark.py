"""Rank learning positive/noise/null fixtures, independent M and held cases."""
import json
import numpy as np
from .adaptive_basis import select_theta
from .residual_operator import Pair, Memory
from .benchmark import orthogonal, sample, pairs, act


CANDIDATES=(2,4,8,12,16,24,32)


def evaluate_adaptive(seed,width):
    rng=np.random.default_rng(seed+width);rows=[]
    for rank in (4,8,12,16):
        u=np.linalg.qr(rng.normal(size=(width,rank)))[0]
        rot0=orthogonal(rng,rank);rot1=orthogonal(rng,rank)
        fit=pairs(rng,u,rot0,'a','fit','basis-fit',48,noise=.001)
        val=pairs(rng,u,rot1,'a','sel','basis-sel',48,noise=.001)
        # Different rotations are only allowed because their residuals share U.
        # Threshold chosen before the generated panels, no test label selection.
        ch=select_theta(width,CANDIDATES,fit,val,relative=1e-4,worst=1e-3)
        if ch.theta is None:
            rows.append({'true_rank':rank,'chosen':None,'correct':0,'wrong':0,'refused':24,
                         'probes':[p.__dict__ for p in ch.probes]})
            continue
        mem=Memory(ch.theta);m=orthogonal(rng,rank)
        assert mem.acquire(val[0]) is None
        for p in pairs(rng,u,m,'new','A','m-fit',max(32,2*rank),noise=.005):assert mem.acquire(p) is not None
        cert=mem.certify('new','A',pairs(rng,u,m,'new','A','m-val',24,noise=.005))
        right=wrong=denied=0
        for i in range(24):
            x=sample(rng,u);y=act(x,u,m);r=mem.read(x,'new','A')
            if r.vector is None:denied+=1;continue
            if np.sum((r.vector-y)**2)/np.sum((y-x)**2)<1e-3:right+=1
            else:wrong+=1
        rows.append({'true_rank':rank,'chosen':ch.theta.rank,'correct':right,'wrong':wrong,
                     'refused':denied,'model_qualified':bool(cert and cert.passed),
                     'selection_relative':next(p.selection_relative for p in ch.probes if p.rank==ch.theta.rank),
                     'probes':[p.__dict__ for p in ch.probes]})
    # No shared low-rank structure: independent Gaussian residual vectors.
    def null(prefix,n):
        out=[]
        for i in range(n):
            x=rng.normal(size=width)/np.sqrt(width)
            y=x+rng.normal(size=width)/np.sqrt(width)
            out.append(Pair('u','N',f'{prefix}-g{i}',f'{prefix}-s{i}',0,x,y))
        return out
    null_choice=select_theta(width,CANDIDATES,null('nfit',48),null('nsel',48),relative=1e-4,worst=1e-3)
    return {'seed':seed,'width':width,'rows':rows,'null_admitted':null_choice.theta is not None}

def recovery(seed,width):
    rng=np.random.default_rng(seed+width+601);rank=16
    u=np.linalg.qr(rng.normal(size=(width,rank)))[0]
    left=np.eye(rank);left[:8,:8]=orthogonal(rng,8)
    right=np.eye(rank);right[8:,8:]=orthogonal(rng,8)
    base=pairs(rng,u,left,'a','fit','base',48,noise=.001)
    initial_selection=pairs(rng,u,orthogonal(rng,rank),'a','sel','sel0',48,noise=.001)
    failed=select_theta(width,CANDIDATES,base,initial_selection,relative=1e-4,worst=1e-3)
    # Equal additional evidence budget: repeated old orientation vs newly
    # supplied independent complementary orientation. The final selection
    # is untouched and common, prior selection receipts are not reused.
    old_more=pairs(rng,u,left,'a','fit','more-left',48,noise=.001)
    diverse=pairs(rng,u,right,'a','fit','more-right',48,noise=.001)
    final_selection=pairs(rng,u,orthogonal(rng,rank),'a','sel','sel1',48,noise=.001)
    repeat=select_theta(width,CANDIDATES,base+old_more,final_selection,
                        prior_selection=initial_selection,relative=1e-4,worst=1e-3)
    recovered=select_theta(width,CANDIDATES,base+diverse,final_selection,
                           prior_selection=initial_selection,relative=1e-4,worst=1e-3)
    correct=wrong=denied=0
    if recovered.theta is not None:
        mem=Memory(recovered.theta)
        assert mem.acquire(initial_selection[0]) is None
        m=orthogonal(rng,rank)
        for p in pairs(rng,u,m,'new','A','m-fit',40,noise=.005):assert mem.acquire(p) is not None
        cert=mem.certify('new','A',pairs(rng,u,m,'new','A','m-val',24,noise=.005))
        for _ in range(24):
            x=sample(rng,u);y=act(x,u,m);r=mem.read(x,'new','A')
            if r.vector is None:denied+=1;continue
            if np.sum((r.vector-y)**2)/np.sum((y-x)**2)<1e-3:correct+=1
            else:wrong+=1
    else:denied=24
    return {'seed':seed,'width':width,
            'initial_rank':failed.theta.rank if failed.theta else None,
            'repeat_rank':repeat.theta.rank if repeat.theta else None,
            'diverse_rank':recovered.theta.rank if recovered.theta else None,
            'correct':correct,'wrong':wrong,'refused':denied}


if __name__=='__main__':
    print(json.dumps({'scope':'controlled rank selection, not native acquisition',
        'rows':[evaluate_adaptive(s,w) for s in (814081,814087) for w in (256,512)],
        'recovery':[recovery(s,w) for s in (814081,814087) for w in (256,512)]},indent=2,allow_nan=False))
