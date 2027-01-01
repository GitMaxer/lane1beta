"""Matched actual local raw escape bank vs immutable shared residual basis.
Actual selected category histories independently revised; initial and final
whole HKB held reads plus every stage actual scoped held prefix evaluation.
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
from ..purple_hkb_transfer_prior_jan01.fixture import family,build as prior_build,alpha
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_packed_domains_jan01.domains import slot,OWN
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_plucker_plane_jan01.bench import measured,clean
from ..purple_hkb_plucker_line_jan01.incidence import FIT_EPS
from ..purple_hkb_direct_pair_compression_jan01.fixture import build,matrix as truth_matrix
from ..purple_hkb_direct_pair_compression_jan01.model import cat
from ..purple_hkb_local_pair_bank_jan01.bench import matrix as local_matrix,handles,outside_and_siblings
from ..purple_hkb_local_pair_bank_jan01.gate import Gate as RawGate
from ..purple_hkb_local_pair_bank_jan01.model import decode as raw_decode
from ..purple_hkb_local_pair_issued_fast_jan01.bench import scope_read
from .gate import Gate
from .model import decode

def matrix(w,fa,cell,pair,mode):return truth_matrix(w,fa,cell,'rank3',pair,0)if mode=='out_of_plane'else local_matrix(w,fa,cell,pair,mode)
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

def revoke_origin(b,g,saved,axis,k,mem,q,shared=True):
    before=decode(g._raw)if shared else raw_decode(g._raw);direction=None
    if shared:assert len(before.resvalues)>=2 and k in before.resvalues;direction=before.residual.tobytes()
    pre=g.predictions(ALL);old=handles(g,axis);s,grp,new,prefix=next(a for a in saved if a[1]=='red');owner=b.guard.owner;sid=s.tag+'-event-2.'+prefix+'-'+grp;pin,row=owner._active[sid]
    a,t,_=g.transact('guard',[Revoke(_receipt(pin))]);assert not a and t==[k];outside_and_siblings(g,axis,k,pre,old);
    if shared:assert decode(g._raw).residual.tobytes()==direction and k not in decode(g._raw).resvalues
    r=g.admit(k);assert not r['accepted']
    packet=paired(s.tag+'-event-2',prefix+'-'+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],new,place=('lab',s.context,s.time),revision=row.revision+1);a,t,_=g.transact('guard',[Write(packet,row.revision)]);assert not a and t==[k];rr=g.admit(k);assert rr['accepted']and not old[k].current()
    if shared:assert decode(g._raw).residual.tobytes()==direction
    outside_and_siblings(g,axis,k,pre,old);exact=bool(np.array_equal(g.predictions(ALL),pre,equal_nan=True));actual,ms=scope_read(b,mem,q,g);return dict(refusal=r,reissue=rr,old_stale=True,basis_exact=True,all_unaffected_exact=True,all_outputs_exact=exact,actual=actual,read_ms=ms)

def run(rep,pair=(2,3)):
    sa,sb=rep+1,rep+11;fa=family(sa);fb=family(sb);ba=[prior_build(sa,fa,'related','anchor'),prior_build(sa+2,fa,'related','validation'),prior_build(sa+6,fa,'related','validation')];bb=[prior_build(sb,fb,'related','anchor'),prior_build(sb+2,fb,'related','validation'),prior_build(sb+6,fb,'related','validation')];pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb))
    br=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);bs=build(rep+21,fa,fb,lib,'arbitrary_pair',pair,pair,3);raw=RawGate(br.gate,br.guard,lib);shared=Gate(bs.gate,bs.guard,lib);raw.initialize();shared.initialize();rr=raw.admit_initial();sr=shared.admit_initial();assert rr['accepted']and sr['accepted'],(rr,sr)
    axis=decode(shared._raw).axis;assert axis==(pair[0]|pair[1]<<3) and decode(shared._raw).rank==1;np.testing.assert_array_equal(raw.predictions(ALL),shared.predictions(ALL))
    mr=HybridMemory.acquire(br.w.prefix,tuple(SCHEMA),width=512,seed=br.w.seed);ms=HybridMemory.acquire(bs.w.prefix,tuple(SCHEMA),width=512,seed=bs.w.seed);_,_,qr,_,_=law_facts(br.w,mr);_,_,qs,_,_=law_facts(bs.w,ms);np.testing.assert_array_equal(qr,qs)
    out=dict(rep=rep,pair=pair,initial_raw=rr,initial_shared=sr,initial_actual_raw=measured(br,mr,qr,raw),initial_actual_shared=measured(bs,ms,qs,shared),allocation=br.allocation,source_a=source_summary(ba,pa,ra),source_b=source_summary(bb,pb,rb),stages=[])
    first_r=handles(raw,axis);first_s=handles(shared,axis);origin=None;origin_saved=None;basis_bytes=None;cap_failed=None;raw_saved={}
    stages=[(0,'scalar')]+[(k,'escape')for k in range(1,14)]+[(14,'out_of_plane'),(15,'nonstationary')]
    for k,mode in stages:
        record=dict(category=k,mode=mode);pre_s=decode(shared._raw);previous_vec=pre_s.residual.tobytes()if pre_s.residual is not None else None
        for key,b,g,m,q in (('raw',br,raw,mr,qr),('shared',bs,shared,ms,qs)):
            pre=g.predictions(ALL);old=handles(g,axis);tn,_,tm=tx(b,g,fa,pair,axis,k,mode,'target');outside_and_siblings(g,axis,k,pre,old);lag=g.admit(k);assert not lag['accepted'];outside_and_siblings(g,axis,k,pre,old)
            gn,saved,gm=tx(b,g,fa,pair,axis,k,mode,'guard');r=g.admit(k);outside_and_siblings(g,axis,k,pre,old);hn=truth(b,fa,pair,axis,k,mode);_,_,q,_,_=law_facts(b.w,m);actual,readms=scope_read(b,m,q,g);s=raw_decode(g._raw)if key=='raw'else decode(g._raw)
            record[key]=dict(target_ops=tn,guard_ops=gn,held_truth_ops=hn,target_ms=tm,guard_ms=gm,lag=lag,admitted=r,scope=actual,read_ms=readms,heap=g.size(),active=s.active.bit_count(),escapes=len(s.patches),residuals=len(s.resvalues)if key=='shared'else 0,numeric_bytes=s.numeric(),record_bytes=len(g._raw),all_unaffected_exact=True)
            if key=='raw':
                qr=q;raw_saved[k]=saved
                if not r['accepted']and 'cap'in r['reason']and cap_failed is None:cap_failed=k
            else:
                qs=q
                if previous_vec is not None:assert s.residual is not None and s.residual.tobytes()==previous_vec
                if r.get('mode')=='residual-new':origin=k;origin_saved=saved;basis_bytes=s.residual.tobytes()
                if basis_bytes is not None:assert s.residual.tobytes()==basis_bytes
                record[key]['basis_exact_from_first']=basis_bytes is None or s.residual.tobytes()==basis_bytes
        np.testing.assert_array_equal(qr,qs)
        if origin is not None and origin_saved and len(decode(shared._raw).resvalues)>=2 and 'origin_aba'not in out:
            out['origin_aba']=revoke_origin(bs,shared,origin_saved,axis,origin,ms,qs)
            if handles(raw,axis)[origin]is not None:out['matched_raw_aba']=revoke_origin(br,raw,raw_saved[origin],axis,origin,mr,qr,False)
        out['stages'].append(record)
        print(json.dumps(clean(dict(rep=rep,category=k,mode=mode,raw=record['raw']['scope'],shared=record['shared']['scope'],raw_heap=record['raw']['heap'],shared_heap=record['shared']['heap'],shared_mode=record['shared']['admitted'].get('mode'),residuals=record['shared']['residuals'])),allow_nan=False),file=sys.stderr,flush=True)
    # Restore the actual origin's scalar law while other residual dependents
    # remain unchanged. Raw baseline may reclaim space and expressly reissue.
    if origin is not None:
        record=dict(category=origin,mode='restore');assert len(decode(shared._raw).resvalues)>1;before=decode(shared._raw).residual.tobytes()
        for key,b,g,m,q in (('raw',br,raw,mr,qr),('shared',bs,shared,ms,qs)):
            pre=g.predictions(ALL);old=handles(g,axis);tn,_,tm=tx(b,g,fa,pair,axis,origin,'restore','target');outside_and_siblings(g,axis,origin,pre,old);lag=g.admit(origin);assert not lag['accepted'];gn,_,gm=tx(b,g,fa,pair,axis,origin,'restore','guard');r=g.admit(origin);outside_and_siblings(g,axis,origin,pre,old);hn=truth(b,fa,pair,axis,origin,'restore');_,_,q,_,_=law_facts(b.w,m)
            if key=='raw':
                qr=q;raw_saved[k]=saved
                if cap_failed is not None:assert handles(g,axis)[cap_failed]is None;rr=g.admit(cap_failed);assert not first_r[cap_failed].current();record['raw_explicit_reclaim']=rr
            else:qs=q;assert decode(g._raw).residual.tobytes()==before
            sc,ms0=scope_read(b,m,q,g);record[key]=dict(target_ops=tn,guard_ops=gn,held_truth_ops=hn,admitted=r,scope=sc,heap=g.size(),all_unaffected_exact=True)
        out['origin_restore']=record
    out['final_actual_raw']=measured(br,mr,qr,raw);out['final_actual_shared']=measured(bs,ms,qs,shared);out['final_raw_heap']=raw.size();out['final_shared_heap']=shared.size();out['raw_source_check']=exact_tape(raw.tape,True);out['shared_source_check']=exact_tape(shared.tape,True);out['raw_guard_check']=exact_tape(raw.guard,True);out['shared_guard_check']=exact_tape(shared.guard,True);out['raw_authority']=tape_memory(br.gate);out['shared_authority']=tape_memory(bs.gate);return out
if __name__=='__main__':print(json.dumps(clean(run(int(sys.argv[1]),tuple(map(int,sys.argv[2]))if len(sys.argv)>2 else(2,3))),allow_nan=False),flush=True)
