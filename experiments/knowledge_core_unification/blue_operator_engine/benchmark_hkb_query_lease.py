"""Fresh typed HKB and exact archived native h/g replay through an opt-in lease.
All accesses detached: no native physical ticks or new learning. Source worlds
are declared synthetic external witnesses, actual KnowledgeBody public reads.
"""
from __future__ import annotations
import argparse,json,lzma,collections,statistics
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
from dataclasses import asdict,replace
import numpy as np
from .test_hkb_query_lease import typed_fixture,pair_equal
from .hkb_query_lease import HKBQueryLease
from .hkb_bridge import BoundOperatorReader
from .query_session import PreparedModelHandle
from .engine import KnowledgeFrame,ZonePage
from .prepared import PreparedResonator
from .hkb_adaptive_path import observation_packet,verify_body_blob
from .benchmark_query_session import build_reader,normalized_bridge
from .native_operator_bank import OperatorKernel
from .native_operator import corpus_plan
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry
from .native_query_session import req
from .work_budget import WorkBudget
from ..hkb.lattice import Field
from .split_native_query_evidence import verify

SEEDS=(13931,13937,13943)
NATIVE_SEEDS=(13843,13853)
MODES=('uncached','lease96')

def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def digest(b):return sha256(b).hexdigest()
def controlled_gate(t,n,rng):
    g=np.zeros(n);pairs=((0,1),(1,2),(2,3),(0,3),(0,2),(1,3));idx=pairs[t%len(pairs)]
    weights=rng.uniform(.15,1.,2);g[list(idx)]=weights/weights.sum();return g

def measure(body,prep,fit,cal,sequences,seed,reps=3,*,payload_cap=96,budget=None):
    token_owner=object();physical_epoch=object();t=perf_counter_ns();model=PreparedModelHandle(prep,0);reg=perf_counter_ns()-t
    modes={n:HKBQueryLease(BoundOperatorReader(body,prep,fit,cal,cache_dependencies=True,journal_locality=True),model,enabled=n=='lease96',payload_cap=payload_cap)for n in MODES}
    for a in modes.values():req(a._bridge.dependencies_current(),'initial FIT/CAL dependency qualification')
    # Warm both shared KnowledgeBody factual/prediction caches, not numerical pages.
    for q in dict.fromkeys(c['query']for seq in sequences for c in seq):body.interact(q)
    initial_epoch=body._atlas.epoch;rng=np.random.default_rng(seed+941);receipts=[]
    for si,seq in enumerate(sequences):
        results={n:[]for n in MODES};timings={n:[[] for c in seq]for n in MODES};num={n:[[]for c in seq]for n in MODES};lifecycle={n:[]for n in MODES};wire_equal=[]
        for rep in range(reps):
            outputs={}
            for name in rng.permutation(MODES):
                name=str(name);a=modes[name];last=None;tok=None;rows=[];life=0
                for i,c in enumerate(seq):
                    if name=='lease96'and c['segment']!=last:
                        t=perf_counter_ns()
                        if a.active:a.close()
                        tok=a.begin(c['query'],c['frame'],token_owner,physical_epoch,i);life+=perf_counter_ns()-t;last=c['segment']
                    t=perf_counter_ns();out=a.read(c['query'],c['frame'],c['g'],lease=tok,physical_owner=token_owner,physical_epoch=physical_epoch,tick=i,budget=budget);dt=perf_counter_ns()-t
                    req(out.operator_status=='hypothesis','unexpected lifecycle/evidence refusal')
                    if name=='lease96':req(out.path=='session','unexpected fresh lease fallback')
                    timings[name][i].append(dt);num[name][i].append(out.numeric_ns);rows.append(out)
                t=perf_counter_ns();a.close();life+=perf_counter_ns()-t;lifecycle[name].append(life)
                outputs[name]=rows
            for i,(a,b)in enumerate(zip(outputs['uncached'],outputs['lease96'])):
                pair_equal(a,b);wire=a.hkb.wire()==b.hkb.wire()
                if rep==0:
                    wire_equal.append(wire)
                    for n,v in (('uncached',a),('lease96',b)):
                        x=v.resolution;m=dict(cost=asdict(x.costs),numeric_ok=True,source_hash=v.frame_identity,output_hash=sha(x.values),fresh_interaction_hash=digest(v.hkb.wire()),prediction_route=v.hkb.prediction.route,selected=list(x.selected),status=v.operator_status,path=v.path)
                        if v.work_quote is not None:m['work_quote']=asdict(v.work_quote)
                        if n=='lease96':m.update(hits=len(x.reused_pages),misses=len(x.evaluated_pages),payload=x.cached_payload_bytes,metadata_lower_bound=x.cache_metadata_bytes_lower_bound,local_new_payload=x.local_new_payload_bytes,evictions=x.evictions)
                        results[n].append(m)
        receipts.append(dict(sequence=si,rows=[{**{k:v for k,v in c.items()if k not in ('frame','g','query')},'query_sha':digest(c['query']),'h_sha':c['frame'].identity,'g':c['g'].tolist()}for c in seq],wire_exact=wire_equal,per_mode=results,read_ns=timings,numeric_ns=num,lifecycle_ns=lifecycle))
    req(body._atlas.epoch==initial_epoch,'adapter wrote HKB evidence')
    req(all(not a.active and a.payload_bytes==0 for a in modes.values()),'lease retained after trial')
    return dict(model_digest=model.generation.content_digest,registered_once_ns=reg,payload_cap=payload_cap,budget=dict(budget.caps)if budget is not None else None,fresh_dependency_checks={n:a._bridge.dependency_reads for n,a in modes.items()},page_memory_bytes=sum(x.memory.nbytes for x in prep._pages),records=receipts,summary=summarize(receipts))

def summarize(receipts):
    m={}
    for n in MODES:
        full=[];num=[];life=[];cost=collections.Counter();hits=miss=ev=payload=metadata=local=0
        for seq in receipts:
            full.extend(statistics.median(x)/1000 for x in seq['read_ns'][n]);num.extend(statistics.median(x)/1000 for x in seq['numeric_ns'][n]);life.append(statistics.median(seq['lifecycle_ns'][n])/1000)
            for row in seq['per_mode'][n]:
                cost.update(row['cost']);hits+=row.get('hits',0);miss+=row.get('misses',0);ev+=row.get('evictions',0);payload=max(payload,row.get('payload',0));metadata=max(metadata,row.get('metadata_lower_bound',0));local=max(local,row.get('local_new_payload',0))
        m[n]=dict(accesses=len(full),full_amortized_us=(sum(full)+sum(life))/len(full),numeric_amortized_us=(sum(num)+sum(life))/len(num),full_read_median_us=statistics.median(full),numeric_read_median_us=statistics.median(num),lifecycle_us=sum(life),cost=dict(cost),hits=hits,misses=miss,evictions=ev,peak_payload=payload,peak_metadata_lower_bound=metadata,peak_local_new_payload=local)
    m['paired_wire_exact']=sum(sum(s['wire_exact'])for s in receipts);m['paired_numeric_exact']=sum(len(s['rows'])for s in receipts)
    return m

def typed(seed):
    body,records,pairs,fit,cal,held,frames,prep=typed_fixture(seed,counts=(4,4,8));rng=np.random.default_rng(seed+109)
    out=[]
    for hold in (1,4,12):
        seqs=[]
        for i in range(len(held)):
            seq=[]
            for t in range(12):
                j=(i+t//hold)%len(held);seq.append(dict(query=held[j].forward,frame=frames[j],g=controlled_gate(t,4,rng),segment=t//hold,source_event=held[j].ref.event,source_pins=held[j].pins))
            seqs.append(seq)
        out.append(dict(hold=hold,trial=measure(body,prep,fit,cal,seqs,seed+hold)))
    return dict(seed=seed,kind='actual Typed HKB learned observations; arbitrary numerical test page weights; controlled varying masks',actual_body_sha=digest(body.dumps()),conditions=out)

def native(seed,assets,folder):
    r=verify(folder/f'native_query_session_evidence_{seed}_index.json')
    c=base.make_core(seed,assets);clock=int(c.chemistry.tick)
    try:
        rows,prov,words,*_=corpus_plan(c,seed,compact=True)
        req(prov['input_hash']==r['source']['input_hash'],'exact actual native source rebuild mismatch')
        geo=Geometry(seed+12150);fr={tuple(x['key']):geo.frame(x['roles'],'factorized')for x in rows}
        lookup={base.prompt(x,j):fr[tuple(x['key'])]for x in rows for j in (0,1)}
        req(int(c.chemistry.tick)==clock,'source reconstruction advanced native clock')
    finally:c.close()
    reader=build_reader(OperatorKernel(geo,seed+278),'A','hybrid',rows,fr);prep=reader.prepared
    model=PreparedModelHandle(prep,1);req(model.generation.content_digest==r['model_generation_digest'],'native prepared model digest mismatch')
    req([sha(p.memory)for p in prep._pages]==r['page_weight_hashes'],'native page weights mismatch')
    body,records,pairs,fit,cal,held,_,_=typed_fixture(seed+170,counts=(4,4,12));seqs=[];qualification=[];sources=[]
    for j,case in enumerate(r['cases']):
        f=lookup[case['prompt']];h=KnowledgeFrame(f.h);sources.append(h);q=held[j].forward
        seq=[];previous=None;seg=-1
        for row in case['arms']['reference']['logs']:
            if row.get('kind')!='post_read':continue
            req(f.digest==row['frame'],'native frame mismatch');value=reader.read_selected(f,np.asarray(row['pages']),np.asarray(row['g']))[0];ref=np.asarray(row['resonance'])
            req(value.tobytes()==ref.tobytes(),'actual native full resonance differs');qualification.append(dict(case=case['case_id'],pos=row['pos'],frame=f.digest,resonance_sha=sha(value)))
            g,total=normalized_bridge(row,reader)
            if g is None:previous=None;continue
            if previous is None or row['pos']!=previous+1:seg+=1
            seq.append(dict(query=q,frame=h,g=g,segment=seg,source_case=case['case_id'],source_native_pos=row['pos'],source_native_pages=row['pages'],actual_native_g=row['g'],bridge_total=total));previous=row['pos']
        if seq:seqs.append(seq)
    actual=measure(body,prep,fit,cal,seqs,seed+126)
    control=[];rng=np.random.default_rng(seed+405)
    for hold in (1,4,12):
        seqs=[]
        for i in range(4):
            seq=[]
            for t in range(12):
                j=(i+t//hold)%len(sources);seq.append(dict(query=held[j].forward,frame=sources[j],g=controlled_gate(t,4,rng),segment=t//hold,source_index=j))
            seqs.append(seq)
        control.append(dict(hold=hold,trial=measure(body,prep,fit,cal,seqs,seed+hold)))
    return dict(seed=seed,kind='actual archived native source h/g and source-fitted weights, separately fresh typed HKB factual authority (no semantic association), controlled-mask stresses',native_generation_digest=r['model_generation_digest'],actual_page_weights=r['page_weight_hashes'],qualification=qualification,new_physical_ticks=0,actual=actual,controlled=control)

def narrow_budget_stress(seed=13959):
    body,records,pairs,fit,cal,held,frames,prep=typed_fixture(seed,counts=(4,4,4));rng=np.random.default_rng(seed+109);seqs=[]
    for i in range(len(held)):
        seqs.append([dict(query=held[i].forward,frame=frames[i],g=controlled_gate(t,4,rng),segment=0,source_event=held[i].ref.event)for t in range(12)])
    return dict(seed=seed,tiny48=measure(body,prep,fit,cal,seqs,seed,payload_cap=48),budget96=measure(body,prep,fit,cal,seqs,seed,payload_cap=96,budget=WorkBudget({'products':100000,'memory_macs':100000})))

def faults(seed=13961):
    body,records,pairs,fit,cal,held,frames,prep=typed_fixture(seed);handle=PreparedModelHandle(prep);bridge=BoundOperatorReader(body,prep,fit,cal,cache_dependencies=True,journal_locality=True)
    x=HKBQueryLease(bridge,handle,enabled=True);z=HKBQueryLease(BoundOperatorReader(body,prep,fit,cal,cache_dependencies=True,journal_locality=True),handle)
    owner=object();epoch=object();q=held[0].forward;f=frames[0];g=np.array([.6,.4,0,0]);out=[]
    def row(name,tok,frame,t,owner=owner,epoch=epoch,packet=q,compare=True):
        a=x.read(packet,frame,g,lease=tok,physical_owner=owner,physical_epoch=epoch,tick=t)
        if compare:pair_equal(a,z.read(packet,frame,g))
        out.append(dict(event=name,status=a.operator_status,path=a.path,reason=a.reason,evidence=a.hkb.evidence.status if a.hkb else None,hkb_wire_sha=digest(a.hkb.wire())if a.hkb else None,values_sha=sha(a.resolution.values)if a.resolution else None,cache_payload=x.payload_bytes,lease_active=x.active,atlas_epoch=body._atlas.epoch,comparison=compare))
        return a
    tok=x.begin(q,f,owner,epoch,0);row('initial',tok,f,0);row('hit',tok,f,1);row('changed_h',tok,frames[1],2)
    tok=x.begin(q,f,owner,epoch,3);row('new_query_epoch',tok,f,3);row('old_gap',tok,f,5)
    tok=x.begin(q,f,owner,epoch,6);row('known_begin',tok,f,6);row('owner_change',tok,f,7,owner=object())
    tok=x.begin(q,f,owner,epoch,8);row('known_begin',tok,f,8);x.invalidate('measured rollback');row('explicit_rollback',tok,f,9)
    tok=x.begin(q,f,owner,epoch,10);row('known_begin',tok,f,10);r,b,a=records[-1];other=replace(r,event=r.event+'-unrelated',context='evening',time=2);body.write(observation_packet(other,'other',b,a));row('unrelated_revision',tok,f,11)
    tok=x.begin(q,f,owner,epoch,12);row('known_begin',tok,f,12)
    handle.revise(prep,1);row('model_generation_change',tok,f,13,compare=True)
    # Explicit fresh binding and model generation, not a silent fallback.
    x=HKBQueryLease(BoundOperatorReader(body,prep,fit,cal,cache_dependencies=True,journal_locality=True),handle,enabled=True);z=HKBQueryLease(BoundOperatorReader(body,prep,fit,cal,cache_dependencies=True,journal_locality=True),handle)
    tok=x.begin(q,f,owner,epoch,14);row('explicit_model_rebind',tok,f,14)
    # Same held source revised in both independent witnesses: returned HKB
    # fact must be new data, not cached truth. Numeric bank remains current.
    rr,b,a=records[4];i,v,w=a.rows[0];changed=Field(((i,(v+1)%64,w),)+a.rows[1:]);old=out[-1]['hkb_wire_sha']
    for pin in pairs[4].pins:body.write(observation_packet(rr,pin[2],b,changed,revision=1),expected_prior=0)
    row('held_fact_revision',tok,f,15);req(out[-1]['hkb_wire_sha']!=old,'actual fact revision was not fresh')
    tok=x.begin(q,f,owner,epoch,16);row('known_begin',tok,f,16)
    refused=x.read(q,f,g,lease=tok,physical_owner=owner,physical_epoch=epoch,tick=17,budget=WorkBudget({'products':0}))
    req(refused.operator_status=='budget_refused' and refused.resolution is None and not x.active,'conservative budget fail closed')
    out.append(dict(event='budget_refused_before_numeric',status=refused.operator_status,path=refused.path,reason=refused.reason,cache_payload=x.payload_bytes,lease_active=x.active,atlas_epoch=body._atlas.epoch,comparison=False))
    tok=x.begin(q,f,owner,epoch,18);row('known_begin',tok,f,18);body.revoke(pairs[0].pins[0]);row('revoked_fit',tok,f,19)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args();verify_body_blob();out=[]
    for seed in SEEDS:
        out.append(typed(seed));print('typed',seed,flush=True)
    for seed in NATIVE_SEEDS:
        out.append(native(seed,a.assets,a.folder));print('native',seed,flush=True)
    ff=faults();extra=narrow_budget_stress();doc=dict(trials=out,faults=ff,extra=extra,new_physical_ticks=0)
    (a.folder/'hkb_query_lease_evidence.json.xz').write_bytes(lzma.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),preset=6))
    small=dict(trials=[dict(seed=t['seed'],kind=t['kind'],conditions=[dict(hold=c['hold'],summary=c['trial']['summary'])for c in t.get('conditions',t.get('controlled',[]))],actual=t.get('actual',{}).get('summary'),qualification_n=len(t.get('qualification',[])))for t in out],faults=ff,extra=dict(seed=extra['seed'],tiny48=extra['tiny48']['summary'],budget96=extra['budget96']['summary']),new_physical_ticks=0)
    (a.folder/'hkb_query_lease_evidence_summary.json').write_text(json.dumps(small,indent=2,allow_nan=False));print('complete',flush=True)
if __name__=='__main__':main()
