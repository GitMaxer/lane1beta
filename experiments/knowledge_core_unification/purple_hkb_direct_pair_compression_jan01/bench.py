"""Actual HKB direct finite pair compression, strongest typed and unrestricted
same-source controls. Compressed numeric rank is not a truth claim."""
import sys,json
import numpy as np
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import slot
from ..purple_hkb_plucker_plane_jan01.bench import init,measured,clean,local_revoke,incidence_held
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from ..purple_hkb_continuous_interaction_jan01.bench import init as typed_init
from ..purple_hkb_continuous_interaction_jan01.learned_pair import compare as learned_compare,held_diagnostic
from .gate import Gate,FullGate
from .model import predict
from .fixture import build,matrix
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_transfer_prior_jan01.fixture import authored
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke

def acquire_guard(b,g,fa,pair,eps,mem,q):
    assert b.reserve_guard and g._handle is None
    old=g.base.state.handles;pre=g.predictions(ALL[OWN!=0]);samples=[];ops=[];prefix=f'w{b.w.seed}-direct-pair-guard-acquire'
    for z in b.reserve_guard:
        a=Address(tuple(map(int,z)),'validate','direct-pair-'+''.join(map(str,z)));s=author(b.w,a,DOMAINS[0],'structured');s=authored(b.w,s,matrix(b.w,fa,s.cell,b.mode,pair),'related','validate','guard-acquire');samples.append(s)
        assert all(i in b.guard.owner._anchors for i in s.ids)
        for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
            for k in ('red','blue'):
                p=paired(s.tag+'-event-'+str(j),prefix+'-'+k,'validate',s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j));ops.append(Write(p,None))
    a,_=g.transact('guard',ops);assert not a
    r,_=g.admit(eps,True);assert all(g.base.state.at(i)is h and h.current()for i,h in enumerate(old)if i!=0 and h is not None);np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    out=dict(receipts=len(ops),admitted=r,actual=measured(b,mem,q,g))
    if g._handle is not None:
        h=g._handle;pv=g.predictions(ALL);s=samples[0];sid=s.tag+'-event-2.'+prefix+'-red';pin,row=b.guard.owner._active[sid];a,_=g.transact('guard',[Revoke(_receipt(pin))]);assert a==[0]and not h.current();f,_=g.admit(eps,True);assert not f['accepted']
        p=paired(s.tag+'-event-2',prefix+'-red','validate',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time),revision=row.revision+1);g.transact('guard',[Write(p,row.revision)]);rr,_=g.admit(eps,True);assert rr['accepted']and not h.current();np.testing.assert_array_equal(g.predictions(ALL),pv)
        out['revoke_reissue']=dict(refusal=f,restored=rr,old_stale=True,exact_all=True,actual=measured(b,mem,q,g))
    return out

def run(rep,mode,pair,measured_pair,fit_per_phase=3,eps=FIT_EPS,learned=False):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb)
    ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));b=build(rep+21,fa,fb,lib,mode,pair,measured_pair,fit_per_phase)
    g,r,diag=init(b,lib,eps,True,Gate);full,fr,fd=init(b,lib,eps,True,FullGate);typed,tr=typed_init(b,lib,'interaction');unlim,ur=typed_init(b,lib,'unrestricted_pair')
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    arms={'compressed':(g,r,diag),'full':(full,fr,fd),'typed':(typed,tr,None),'typed_unrestricted':(unlim,ur,None)};actual={k:measured(b,mem,q,v[0])for k,v in arms.items()};diagnostics={k:incidence_held(v[2],mem,b.w,q,lib,b.gate.tape,b.guard.tape,predict)for k,v in arms.items()if k in ('compressed','full')}
    out=dict(rep=rep,mode=mode,hidden_pair=pair,measured_pair=measured_pair,fit_per_phase=fit_per_phase,eps=eps,allocation=b.allocation,counts=[len(b.fit),len(b.cal),len(b.guard_samples),len(b.held)],scope_counts=[sum(slot(s.cell)==0 for s in a)for a in(b.fit,b.cal,b.guard_samples,b.held)],arms={k:v[1]for k,v in arms.items()},actual=actual,diagnostics=diagnostics,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    if learned:
        lc,lm=learned_compare(b.gate.tape,b.guard.tape,lib,rep);out['learned_local']=dict(model=lm,held=held_diagnostic(lc,mem,b.w,q,lib,b.gate.tape,b.guard.tape))
    print(json.dumps(clean(dict(rep=rep,mode=mode,actual={k:v['scope']for k,v in actual.items()},diag=diagnostics,compressed=r['adapter'].get('selected'),precision=r['adapter'].get('precision'),heap=r['heap'],full_projected=fr['adapter'].get('projected'),bound=r['adapter'].get('global_bound')))),file=sys.stderr,flush=True)
    if g._handle is not None:out['local_revoke']=local_revoke(b,g,eps,mem,q,fa,pair,mode,True)
    elif mode=='guard_hole'and b.reserve_guard:out['guard_acquisition']=acquire_guard(b,g,fa,pair,eps,mem,q)
    return out
if __name__=='__main__':
    rep,mode,pair,measured_arg,fit,eps=sys.argv[1:7];print(json.dumps(clean(run(int(rep),mode,tuple(map(int,pair)),tuple(map(int,measured_arg)),int(fit),float(eps),'learned'in sys.argv)),allow_nan=False),flush=True)
