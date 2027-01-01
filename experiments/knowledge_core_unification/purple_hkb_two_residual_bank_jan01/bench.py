"""Adversarial order/mixed drift over actual independent pair-category source
histories. Matched raw, eager-single, fixed deferred-single and two-direction
local banks; each independent category proof, same hard cap and guard lag.
"""
import sys,json
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build,variant,alpha
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_plucker_plane_jan01.bench import measured,clean
from ..purple_hkb_direct_pair_compression_jan01.fixture import build,matrix as truth_matrix
from ..purple_hkb_direct_pair_compression_jan01.model import cat
from ..purple_hkb_continuous_interaction_jan01.fixture import rot,hashval
from ..purple_hkb_local_pair_bank_jan01.bench import matrix as local_matrix,handles,outside_and_siblings
from ..purple_hkb_local_pair_bank_jan01.gate import Gate as RawGate
from ..purple_hkb_local_pair_bank_jan01.model import decode as raw_decode
from ..purple_hkb_shared_residual_bank_jan01.gate import Gate as SingleGate
from ..purple_hkb_shared_residual_bank_jan01.model import decode as single_decode
from ..purple_hkb_local_pair_issued_fast_jan01.bench import scope_read
from .gate import Gate,DeferredSingle
from .model import decode

def matrix(w,fa,cell,pair,mode):
    if mode=='A':return truth_matrix(w,fa,cell,'rank2',pair,0)
    if mode=='C':return truth_matrix(w,fa,cell,'rank4',pair,0)
    if mode in ('B','C2'):
        m=list(variant(w,fa,'related'));r0=np.array(m[1],copy=True);base=r0[cell[1]];k,j=pair;z=(cell[k],cell[j]);a=.1+.28*hashval((w.seed,z,mode,0));b=.12+.27*hashval((w.seed,z,mode,1));Q=np.diag([1.,-1.])if mode=='B'else np.array([[0.,1.],[1.,0.]])
        r0[cell[1]]=(1-a-b)*base+a*(rot(.79)@base)+b*(Q@base);m[1]=r0;return tuple(m)
    return local_matrix(w,fa,cell,pair,mode)
def source_ops(b,owner,samples,fa,pair,axis,k,mode,prefix):
    ops=[];saved=[]
    for s in samples:
        if slot(s.cell)!=0 or int(cat(np.asarray([s.cell]),axis)[0])!=k:continue
        a=alpha(b.w,s.cell,matrix(b.w,fa,s.cell,pair,mode),'related');p=np.asarray(s.states[2][8]);new=dict(s.states[3]);new[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
        for grp in ('red','blue'):
            sid=s.tag+'-event-2.'+prefix+'-'+grp;pin,row=owner._active[sid];revision=row.revision+1;packet=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=revision);ops.append(Write(packet,row.revision));saved.append((s,grp,new,prefix))
    return ops,saved

def tx(b,g,fa,pair,axis,k,mode,which):
    if which=='target':a,s=source_ops(b,b.gate.owner,b.fit,fa,pair,axis,k,mode,f'w{b.w.seed}-fit');d,t=source_ops(b,b.gate.owner,b.cal,fa,pair,axis,k,mode,f'w{b.w.seed}-cal');ops=a+d;saved=s+t
    else:ops,saved=source_ops(b,b.guard.owner,b.guard_samples,fa,pair,axis,k,mode,f'w{b.w.seed}-guard-cal')
    start=perf_counter();a,t,_=g.transact(which,ops);assert not a and t==[k];return len(ops),saved,(perf_counter()-start)*1000

def truth(b,fa,pair,axis,k,mode):
    ops,_=source_ops(b,b.w.truth,b.w.held,fa,pair,axis,k,mode,f'w{b.w.seed}-held-truth')
    for o in ops:b.w.truth.write(o.packet,expected_prior=o.expected_prior)
    return len(ops)

def state(key,g):return (raw_decode if key=='raw'else single_decode if key=='eager'else decode)(g._raw)
def basis(key,s):
    if key=='raw':return {}
    if key=='eager':return {0:(s.residual.tobytes(),set(s.resvalues))}if s.residual is not None else{}
    return {j:(v.tobytes(),set(s.values[j]))for j,v in s.directions.items()}
def retained(old,new,k):
    for j,(v,deps)in old.items():
        if deps-{k}:assert j in new and new[j][0]==v and deps-{k}<=new[j][1]

def revoke_aba(key,b,g,saved,axis,k,mem,q):
    pre=g.predictions(ALL);old=handles(g,axis);before=basis(key,state(key,g));s,grp,new,prefix=next(a for a in saved if a[1]=='red');owner=b.guard.owner;sid=s.tag+'-event-2.'+prefix+'-'+grp;pin,row=owner._active[sid]
    a,t,_=g.transact('guard',[Revoke(_receipt(pin))]);assert not a and t==[k];outside_and_siblings(g,axis,k,pre,old);retained(before,basis(key,state(key,g)),k);r=g.admit(k);assert not r['accepted']
    packet=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=row.revision+1);a,t,_=g.transact('guard',[Write(packet,row.revision)]);assert not a and t==[k];rr=g.admit(k);outside_and_siblings(g,axis,k,pre,old);retained(before,basis(key,state(key,g)),k);assert (old[k]is None or not old[k].current());actual,ms=scope_read(b,mem,q,g)
    return dict(refusal=r,reissue=rr,old_stale=True,all_unaffected_exact=True,bases_exact=True,all_outputs_exact=bool(np.array_equal(g.predictions(ALL),pre,equal_nan=True)),actual=actual,read_ms=ms)

def run(rep,pair=(2,3),pattern='rare',retire_limit=3):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb))
    arms={};initial={};first={};v0=None
    for k,cls in [('raw',RawGate),('eager',SingleGate),('deferred',DeferredSingle),('two',Gate)]:
        b=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);g=cls(b.gate,b.guard,lib);g.initialize();r=g.admit_initial()
        if not r['accepted']:
            return dict(rep=rep,pair=pair,pattern=pattern,initial_refusal=True,failed_arm=k,baseline=r,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),allocation=b.allocation,source=exact_tape(g.tape,True),guard=exact_tape(g.guard,True),stages=[])
        axis=state(k,g).axis;assert axis==(pair[0]|pair[1]<<3)
        z=g.predictions(ALL)
        if v0 is None:v0=z.copy()
        else:np.testing.assert_array_equal(z,v0)
        m=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,m);initial[k]=dict(model=r,actual=measured(b,m,q,g),allocation=b.allocation);arms[k]=[b,g,m,q];first[k]=handles(g,axis)
    out=dict(rep=rep,pair=pair,pattern=pattern,retire_limit=retire_limit,initial=initial,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),stages=[],aba=[]);saved_all={};raw_cap=None
    modes=([(0,'scalar')]+[(k,'B'if k<=2 else'A')for k in range(1,14)]+[(14,'C'),(15,'nonstationary')])if pattern=='rare'else([(0,'scalar')]+[(k,'B'if k%2 else'A')for k in range(1,14)]+[(14,'C'),(15,'nonstationary')])
    def stage(k,mode):
        record=dict(category=k,mode=mode)
        for key,(b,g,m,q)in arms.items():
            pre=g.predictions(ALL);old=handles(g,axis);oldbasis=basis(key,state(key,g));tn,_,tm=tx(b,g,fa,pair,axis,k,mode,'target');outside_and_siblings(g,axis,k,pre,old);retained(oldbasis,basis(key,state(key,g)),k);lag=g.admit(k);assert not lag['accepted'];outside_and_siblings(g,axis,k,pre,old)
            gn,saved,gm=tx(b,g,fa,pair,axis,k,mode,'guard');r=g.admit(k);outside_and_siblings(g,axis,k,pre,old);retained(oldbasis,basis(key,state(key,g)),k);hn=truth(b,fa,pair,axis,k,mode);_,_,q,_,_=law_facts(b.w,m);arms[key][3]=q;actual,readms=scope_read(b,m,q,g);s=state(key,g);bs=basis(key,s);saved_all[key,k]=saved
            record[key]=dict(target_ops=tn,guard_ops=gn,held_truth_ops=hn,target_ms=tm,guard_ms=gm,lag=lag,admitted=r,scope=actual,read_ms=readms,heap=g.size(),active=s.active.bit_count(),escapes=len(s.patches),basis={str(j):dict(bytes=v.hex(),dependents=sorted(deps))for j,(v,deps)in bs.items()},numeric_bytes=s.numeric(),record_bytes=len(g._raw),all_unaffected_exact=True,bases_immutable=True)
        for key in ('eager','deferred','two'):np.testing.assert_array_equal(arms['raw'][3],arms[key][3])
        print(json.dumps(clean(dict(rep=rep,pattern=pattern,category=k,mode=mode,results={key:(v['scope']['near_exact'],v['heap'],v['admitted'].get('mode'))for key,v in record.items()if key in arms})),allow_nan=False),file=sys.stderr,flush=True)
        return record
    for k,mode in modes:
        r=stage(k,mode);out['stages'].append(r)
        if not r['raw']['admitted']['accepted']and 'cap'in r['raw']['admitted']['reason']and raw_cap is None:raw_cap=k
        # Actual source ABA when both directions have >1 dependent, same
        # guard receipt revision in all arms, no source model fallback.
        if not out['aba']:
            bs=basis('two',state('two',arms['two'][1]))
            if len(bs)==2 and all(len(v[1])>=2 for v in bs.values()):
                for j,(_,deps)in sorted(bs.items()):
                    o=min(deps);a={}
                    for key,(b,g,m,q)in arms.items():a[key]=revoke_aba(key,b,g,saved_all[key,o],axis,o,m,q)
                    out['aba'].append(dict(direction=j,category=o,arms=a))
    # Actual source restoration of every dependent of rare first direction,
    # only if at most three categories; basis cannot be dropped otherwise.
    if pattern=='rare':
        bs=basis('two',state('two',arms['two'][1]));deps=sorted(bs[0][1])if 0 in bs else[]
        if 0<len(deps)<=retire_limit:
            retire=[];other=bs.get(1)
            for k in deps:retire.append(stage(k,'restore'))
            after=basis('two',state('two',arms['two'][1]));assert 0 not in after and (other is None or after[1][0]==other[0]);out['retire_basis']=dict(categories=deps,stages=retire,retired=True,other_exact=True)
            # A previously unsupported new category may now explicitly use
            # a new immutable direction; old serial remains stale, no auto.
            out['reuse_slot']=stage(15,'C2');assert not first['two'][15].current()
    out['final']={}
    for key,(b,g,m,q)in arms.items():out['final'][key]=dict(actual=measured(b,m,q,g),heap=g.size(),source=exact_tape(g.tape,True),guard=exact_tape(g.guard,True),target_authority=tape_memory(b.gate),guard_authority=tape_memory(b.guard),basis={str(j):dict(bytes=v.hex(),dependents=sorted(ds))for j,(v,ds)in basis(key,state(key,g)).items()})
    return out
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]),tuple(map(int,sys.argv[2]))if len(sys.argv)>2 else(2,3),sys.argv[3]if len(sys.argv)>3 else'rare',int(sys.argv[4])if len(sys.argv)>4 else 3)),allow_nan=False),flush=True)
