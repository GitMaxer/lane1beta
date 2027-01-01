"""Exact canonical operation search and index CPU comparisons."""
from __future__ import annotations
import argparse,json,lzma,sys,struct
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from .canonical_operator_paths import (GridTransform,GridBank,CanonicalPathIndex,PureProgram,
    bounded_search,_ByteAlgebra,_python_key_bytes)
from .phasors import SpikeEvents,PhasePermutation
from .learn_phase import relative_error

SEEDS=(13861,13873,13877,13879);LAWS=('commuting','noncommuting','cyclic','random');N=32;B=16


def world(rng,seed,law,count):
    p=np.arange(N);z=np.zeros(N,dtype=np.int64);ops=[]
    if law=='commuting':
        coords=rng.choice(N,3,replace=False)
        for c in coords:
            b=z.copy();b[c]=int(rng.integers(1,B));t=GridTransform(p,b,B);ops.extend((t,t.inverse()))
        ops.extend((ops[0],ops[2]))
    elif law=='noncommuting':
        c,d,e=map(int,rng.choice(N,3,replace=False));swap=p.copy();swap[c],swap[d]=swap[d],swap[c];t=GridTransform(swap,z,B)
        b=z.copy();b[c]=int(rng.integers(1,B));s=GridTransform(p,b,B)
        rot=p.copy();rot[c],rot[d],rot[e]=p[d],p[e],p[c];r=GridTransform(rot,z,B)
        ops=[t,s,s.inverse(),t,r,r.inverse(),t.then(s),s.then(t)]
    elif law=='cyclic':
        k=int(rng.integers(1,N));t=GridTransform(np.roll(p,k),z,B);s=GridTransform(p,np.full(N,int(rng.integers(1,B))),B);r=GridTransform(p[::-1],z,B)
        ops=[t,t.inverse(),s,s.inverse(),r,t.then(s),r.then(t),r.then(s)]
    elif law=='random':
        ops=[GridTransform(rng.permutation(N),rng.integers(0,B,N),B)for _ in range(count)]
    else:raise ValueError(law)
    ops=ops[:count];costs=tuple(map(int,rng.integers(1,4,count)))
    return GridBank(tuple(str(i)for i in range(count)),tuple(ops),costs,f'seed-{seed}-{law}-source',f'bank-{count}-generation0')


def frontier_digest(result):
    h=sha256()
    for key,labels in sorted(result.frontier.items()):
        h.update(struct.pack('<I',len(key)));h.update(key);h.update(json.dumps(labels,separators=(',',':')).encode());h.update(b'\n')
    return h.hexdigest()


def sample_exact(bank,rng,result,limit=32):
    ix=np.sort(rng.choice(4*N,35,replace=False));events=SpikeEvents((4,N),bank.bins,ix,rng.integers(0,bank.bins,len(ix)),5,rng.integers(1,32,len(ix)),1.)
    z=rng.normal(size=(4,N))+1j*rng.normal(size=(4,N));keys=sorted(result.representatives);keys=[keys[i]for i in rng.choice(len(keys),min(limit,len(keys)),replace=False)];ok=0;inverse_ok=0;maxerror=0.;rows=[]
    for key in keys:
        cost,depth,path=result.representatives[key];op=bank.identity();seq=events;continuous=z.copy()
        for i in path:
            w=bank.transforms[i];op=op.then(w);seq=w.apply_events(seq);continuous=w.apply(continuous)
        assert op.key==key
        compiled=op.apply_events(events);restored=op.inverse().apply_events(compiled)
        a=all(np.array_equal(getattr(seq,k),getattr(compiled,k))for k in ('indices','time_bins','amplitude_codes'))
        b=all(np.array_equal(getattr(events,k),getattr(restored,k))for k in ('indices','time_bins','amplitude_codes'))
        assert a and b;ok+=a;inverse_ok+=b;err=relative_error(continuous,op.apply(z));maxerror=max(maxerror,err);rows.append({'key_sha256':sha256(key).hexdigest(),'ordered_path':path,'cost':cost,'depth':depth,'event_exact':a,'inverse_exact':b,'float_relative_error':err})
    return {'event_parity':ok,'inverse_parity':inverse_ok,'n':len(keys),'max_float_relative_error':maxerror,'rows':rows}


def search_condition(seed,rng,law,ops,depth,cost,cap,trace=False):
    bank=world(rng,seed,law,ops);r={'law':law,'ops':ops,'depth_limit':depth,'cost_limit':cost,'attempt_cap':cap,'bank_signature':bank.signature,'costs':bank.costs,'transform_keys':[w.key.hex()for w in bank.transforms],'modes':{}}
    r['noncommuting_pairs']=sum(a.then(b)!=b.then(a)for i,a in enumerate(bank.transforms)for b in bank.transforms[i+1:]);r['total_operator_pairs']=ops*(ops-1)//2
    engines=('hashed','typed','exhaustive');rot=(seed//2)%3;order=engines[rot:]+engines[:rot];out={}
    for mode in order:
        # Warm each engine, then two timed runs with no optional verbose
        # ledger. Trace separately on a declared subset; no timing credit
        # from skipping provenance logging in only one comparator.
        bounded_search(bank,depth_limit=1,cost_limit=cost,max_attempts=cap,mode=mode)
        runs=[bounded_search(bank,depth_limit=depth,cost_limit=cost,max_attempts=cap,max_labels=cap+1,max_distinct=cap+1,mode=mode)for _ in range(2)]
        s=runs[0];trace_result=bounded_search(bank,depth_limit=depth,cost_limit=cost,max_attempts=cap,max_labels=cap+1,max_distinct=cap+1,mode=mode,record_provenance=True)if trace else s
        assert all(q.frontier==s.frontier and q.attempts==s.attempts for q in runs+[trace_result])
        out[mode]=trace_result;r['modes'][mode]={'complete':s.complete,'cap_reason':s.cap_reason,'attempts':s.attempts,'expanded':s.expanded,'distinct':s.distinct,'admitted_labels':s.labels,'dominated':s.dominated,'seconds':float(np.median([q.seconds for q in runs])),'timing_trials_seconds':[q.seconds for q in runs],'canonical_serialized_bytes':sum(len(k)for k in s.frontier),'python_key_bytes':s.python_key_bytes,'frontier_sha256':frontier_digest(s)}
        if trace:r['modes'][mode]['attempted_word_provenance']=trace_result.provenance
    h,t,e=out['hashed'],out['typed'],out['exhaustive'];assert h.frontier==t.frontier and h.representatives==t.representatives and h.attempts==t.attempts
    if trace:assert h.provenance==t.provenance
    if h.complete and e.complete:assert h.frontier==e.frontier
    if h.complete:assert set(e.frontier)<=set(h.frontier)
    r['same_hash_typed']=True;r['same_complete_exhaustive']=h.frontier==e.frontier if h.complete and e.complete else None
    r['exhaustive_subset_of_hash']=set(e.frontier)<=set(h.frontier);r['event_audit']=sample_exact(bank,rng,h)
    return r


def admission(seed,rng,law,count=6,attempts=1500):
    bank=world(rng,seed,law,count);words=[tuple(str(int(i))for i in rng.integers(0,count,int(rng.integers(1,8))))for _ in range(attempts)]
    result={'seed':seed,'law':law,'words':attempts,'bank_signature':bank.signature,'costs':bank.costs,'transform_keys':[w.key.hex()for w in bank.transforms],'modes':{}};ledgers={}
    for mode in (('typed','hashed')if (seed//2)%2 else ('hashed','typed')):
        idx=CanonicalPathIndex(bank,max_depth=8,max_cost=30,max_transforms=attempts+10,max_receipts=attempts+20,max_numeric_bytes=2**20,mode=mode,prefix_reuse=False)
        t=perf_counter();receipts=[idx.admit(PureProgram.from_names(p),f'observation-{j}')for j,p in enumerate(words)];admit_ms=(perf_counter()-t)*1000
        t=perf_counter();objs=[idx.transform(r)for r in receipts];lookup_ms=(perf_counter()-t)*1000
        ref={};seen={}
        for r,o in zip(receipts,objs):
            if r.transform_sha256 in seen:assert seen[r.transform_sha256]is o
            else:seen[r.transform_sha256]=o
            if o.key in ref:assert ref[o.key]==r.numeric_id
            else:ref[o.key]=r.numeric_id
        ledgers[mode]=[(r.ordered_path,r.cost,r.transform_sha256,r.evidence_tag,r.numeric_id,r.cache_hit)for r in receipts]
        rr={'admit_ms':admit_ms,'lookup_ms':lookup_ms,'unique_transforms':len(ref),'hits':idx.hits,'canonical_payload_bytes':idx.numeric_bytes,'python_key_bytes':_python_key_bytes(idx._cache.keys()),'distinct_ordered_words':len(set(words)),'receipt_count':len(receipts)}
        # Single explicit physical/reward/authority boundary invalidates
        # old issued handles while retaining separate path receipts.
        first=receipts[0];boundary=[]
        for kind in ('native_tick','zap_observation','reward','authority','opaque'):
            idx.boundary(kind,'declared-'+kind);refused=False
            try:idx.transform(first)
            except ValueError:refused=True
            later=idx.admit(PureProgram.from_names(first.ordered_path),'after-'+kind);assert refused and not later.cache_hit and later.numeric_id!=first.numeric_id
            assert later.transform_sha256==first.transform_sha256
            boundary.append({'kind':kind,'old_refused':refused,'numeric_reuse':later.cache_hit,'scope_changed':later.scope!=first.scope,'old_id':first.numeric_id,'new_id':later.numeric_id});first=later
        revised=GridBank(bank.names,bank.transforms,bank.costs,bank.source_generation+'-rev',bank.model_generation)
        idx.revise(revised,'source-revision');stale=False
        try:idx.transform(first)
        except ValueError:stale=True
        after=idx.admit(PureProgram.from_names(first.ordered_path),'new-generation');assert stale and not after.cache_hit and after.source_generation!=first.source_generation
        rr.update(boundaries=boundary,revision={'old_refused':stale,'new_reused':after.cache_hit,'new_scope':after.scope},all_receipt_count=len(idx.receipts))
        if seed==SEEDS[0]:rr['receipts']=[asdict(r)for r in idx.receipts]
        result['modes'][mode]=rr
    assert ledgers['typed']==ledgers['hashed'];result['identical_path_receipts']=True
    result['ledger_sha256']=sha256(json.dumps(ledgers['hashed'],separators=(',',':')).encode()).hexdigest()
    return result


def adversarial():
    bins=2**31-1;a=GridTransform.identity(N,bins);p=np.arange(N);s=np.zeros(N,dtype=np.int64);s[0]=1;b=GridTransform(p,s,bins)
    z=np.ones(N,dtype=complex);near=relative_error(a.apply(z),b.apply(z));assert a.key!=b.key
    o=b.phase_operator();phi=o.phase.copy();phi[0]+=1e-8;noisy=PhasePermutation(o.permutation,phi)
    rejected=False
    try:GridTransform.from_declared_phase(noisy,b)
    except ValueError:rejected=True
    assert rejected
    return {'bins':bins,'near_cosine':float(np.real(np.vdot(a.apply(z),b.apply(z)))/(np.linalg.norm(z)**2)),'near_float_relative_error':near,'integer_distinct':True,'nongrid_noisy_refused':rejected}


def prefix_audit(seed,law,workload):
    rng=np.random.default_rng(seed+sum(map(ord,law))+1000*(workload=='prefix_rich'));bank=world(rng,seed,law,8)
    if workload=='prefix_rich':
        words=[]
        while len(words)<1500:
            full=tuple(map(str,rng.integers(0,8,8)));words.extend(full[:k]for k in range(1,9))
        words=words[:1500]
    else:words=[tuple(map(str,rng.integers(0,8,int(rng.integers(1,9)))))for _ in range(1500)]
    programs=[PureProgram.from_names(w)for w in words];tags=[f'obs-{j}'for j in range(len(words))];total_steps=sum(map(len,words));trials={};ledger=None
    options=[('hashed',False),('hashed',True),('typed',False),('typed',True)];rotation=seed%4;options=options[rotation:]+options[:rotation]
    for mode,reuse in options:
        elapsed=[];r=None
        for _ in range(3):
            idx=CanonicalPathIndex(bank,max_depth=8,max_cost=24,max_transforms=2000,max_receipts=2000,max_numeric_bytes=2**20,mode=mode,prefix_reuse=reuse)
            start=perf_counter();receipts=[idx.admit(p,t)for p,t in zip(programs,tags)];elapsed.append((perf_counter()-start)*1000)
            current=[asdict(x)for x in receipts]
            if ledger is None:ledger=current
            else:assert current==ledger
            assert idx.compilation_steps+idx.prefix_saved_steps+idx.exact_word_saved_steps==total_steps
            r={'compile_steps':idx.compilation_steps,'prefix_saved':idx.prefix_saved_steps,'exact_word_saved':idx.exact_word_saved_steps,'cache_hits':idx.hits,'distinct_transforms':len(idx._cache),'receipt_count':len(idx.receipts),'logical_numeric_bytes':idx.numeric_bytes,'distinct_paths':len(idx._programs)}
        r.update(admit_median_ms=float(np.median(elapsed)),timing_trials_ms=elapsed);trials[f'{mode}:{int(reuse)}']=r
    return {'seed':seed,'law':law,'workload':workload,'total_word_steps':total_steps,'words':len(words),'modes':trials,'ledger_sha256':sha256(json.dumps(ledger,separators=(',',':')).encode()).hexdigest(),'ledger_exact':True}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--laws',nargs='+',default=list(LAWS));p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--prefix-audit',action='store_true');a=p.parse_args();rows=[]
    if a.prefix_audit:
        for seed in a.seeds:
            rows.extend(prefix_audit(seed,law,workload)for law in a.laws for workload in ('random_words','prefix_rich'));a.output.write_bytes(lzma.compress((json.dumps({'scope':'pure admitted-prefix reuse, same receipts and budgets','records':rows},allow_nan=False,separators=(',',':'))+'\n').encode()));print(seed,'prefix audit done',flush=True)
        return
    for seed in a.seeds:
        rng=np.random.default_rng(seed);records=[];admissions=[]
        for law in a.laws:
            for ops,depth,cost,cap in ((4,5,10,24000),(6,5,12,24000),(8,7,16,24000)) if not a.pilot else ((4,4,8,4000),):
                records.append(search_condition(seed,rng,law,ops,depth,cost,cap,trace=(seed==SEEDS[0]and ops==4)))
            admissions.append(admission(seed,rng,law,attempts=300 if a.pilot else 1500))
        rows.append({'seed':seed,'conditions':records,'admission':admissions});payload={'scope':'pure exact integer-grid algebra only; no native ticks or authority side effects','seeds':rows,'adversarial':adversarial()}
        raw=(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n').encode();a.output.write_bytes(lzma.compress(raw)if a.output.suffix=='.xz'else raw)
        print(seed,[(c['law'],c['ops'],c['modes']['hashed']['distinct'],c['modes']['exhaustive']['distinct'],c['modes']['hashed']['complete'],c['modes']['exhaustive']['complete'])for c in records],flush=True)
if __name__=='__main__':main()
