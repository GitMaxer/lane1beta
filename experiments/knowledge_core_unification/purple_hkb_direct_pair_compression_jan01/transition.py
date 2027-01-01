"""Actual target/guard source revisions change compressed rank, not factual
state semantics. Independent guard lag refusal and exact exterior identity;
rank1→rank2→rank1 ABA→rank3 unsupported compression."""
import json,sys
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build,alpha
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_plucker_plane_jan01.bench import init,measured,clean
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from .gate import Gate,FullGate,decode
from .fixture import build,matrix

def ops(w,samples,fa,pair,mode,prefix,revision):
    out=[]
    for s in samples:
        if slot(s.cell)!=0:continue
        a=alpha(w,s.cell,matrix(w,fa,s.cell,mode,pair,0),'related');p=np.asarray(s.states[2][8]);new=dict(s.states[3]);new[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
        for k in ('red','blue'):
            op=paired(s.tag+'-event-2',prefix+'-'+k,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=revision);out.append(Write(op,revision-1))
    return out

def tx(g,which,o):
    a=[]
    for j in range(0,len(o),60):q,_=g.transact(which,o[j:j+60]);a.extend(q)
    return a

def run(rep,pair=(2,3)):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));b=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);g,r,diag=init(b,lib,FIT_EPS,True,Gate)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem);initial=measured(b,mem,q,g);out=dict(rep=rep,pair=pair,initial=r,initial_actual=initial,allocation=b.allocation,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),stages=[])
    if g._handle is None or decode(g._record)[0]!=1:return out
    old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);first=g._handle;pv0=g.predictions(ALL);last=first
    def unaffected():
        assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(old)if i!=0 and h is not None);np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    for rev,mode in enumerate(('rank2','arbitrary_pair','rank3'),1):
        target=ops(b.w,b.fit,fa,pair,mode,f'w{b.w.seed}-fit',rev)+ops(b.w,b.cal,fa,pair,mode,f'w{b.w.seed}-cal',rev);a=tx(g,'target',target);assert (a==[0]if last is not None else not a) and (last is None or not last.current());unaffected()
        delayed,_=g.admit(FIT_EPS,True);assert not delayed['accepted']and g._handle is None;unaffected()
        guard=ops(b.w,b.guard_samples,fa,pair,mode,f'w{b.w.seed}-guard-cal',rev);tx(g,'guard',guard);r,_=g.admit(FIT_EPS,True);unaffected()
        truth=ops(b.w,b.w.held,fa,pair,mode,f'w{b.w.seed}-held-truth',rev)
        for o in truth:b.w.truth.write(o.packet,expected_prior=o.expected_prior)
        _,_,q,_,_=law_facts(b.w,mem);actual=measured(b,mem,q,g);record=dict(revision=rev,mode=mode,target_ops=len(target),guard_ops=len(guard),held_truth_ops=len(truth),delayed=delayed,admitted=r,actual=actual,old_always_stale=not first.current(),selected_rank=decode(g._record)[0]if g._record else None,exact_exterior=True)
        if rev==2 and g._handle is not None:record['restored_outputs_exact']=bool(np.array_equal(g.predictions(ALL),pv0,equal_nan=True));assert record['restored_outputs_exact']
        if rev==3:
            full,fr,fd=init(b,lib,FIT_EPS,True,FullGate);record['full_control']=fr;record['full_actual']=measured(b,mem,q,full)
        out['stages'].append(record);last=g._handle
        print(json.dumps(clean(dict(rep=rep,stage=mode,issued=r.get('accepted'),rank=record['selected_rank'],scope=actual['scope']))),file=sys.stderr,flush=True)
    out['target_check']=exact_tape(g.tape,True);out['guard_check']=exact_tape(g.guard,True);return out
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]))),allow_nan=False),flush=True)
