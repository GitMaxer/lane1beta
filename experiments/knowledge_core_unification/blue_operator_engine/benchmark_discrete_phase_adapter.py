"""Archived actual C frames, exact phase adapter, detached page fixture.
No native owner is opened and no physical tick is committed.
"""
from __future__ import annotations
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
from dataclasses import fields,asdict
from time import perf_counter
import numpy as np
from .engine import KnowledgeFrame,OperatorBank,ZonePage,Program,Phase,Cost
from .canonical_operator_paths import GridTransform
from .discrete_phase_adapter import (DiscretePhaseReader,DiscreteWork,DiscreteBudget,ExactGridField,cartesian_apply,PinnedDiscreteSession,event_sha)
from .operator_runtime import AdaptiveOperatorRuntime
from .selector import OperatorSelector,Plan
from .phasors import encode_events,decode_events,pack_complex,unpack_real
from .learn_phase import relative_error
from .work_budget import WorkBudget
from .query_session import StaleSession


def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def budget_for(*quotes):
    n={f.name:max(getattr(q.numeric if hasattr(q,'numeric')else q,f.name)for q in quotes)for f in fields(Cost)}
    ds=[q.discrete for q in quotes if hasattr(q,'discrete')];dis={f.name:max(getattr(q,f.name)for q in ds)for f in fields(DiscreteWork)}
    # Scope string's serialized segment ordinal may gain digits between
    # independent timed reads; explicit shared allowance, no unbounded cap.
    dis['bank_registration_bytes']+=128
    return WorkBudget(n),DiscreteBudget(dis)


def cert(frame,field,e):return ExactGridField(frame,field,e,DiscreteBudget.from_quote(DiscreteWork(decode_phase_terms=e.count,decode_amplitude_terms=e.count if e.amplitude_bits else 0,certificate_compare_reals=2*e.shape[-1])))


def build(seed,frame,quarter):
    rng=np.random.default_rng(seed+3000);ops={};pages=[]
    # 4 pure programs per role; two equivalent identity spellings, one AB
    # and one BA. All role sources and page memory shape match stock C layout.
    for i,(name,width)in enumerate(zip(frame.names,frame.widths)):
        n=width//2;p=rng.permutation(n);q=rng.permutation(n)
        a=GridTransform(p,rng.integers(0,4,n)*8 if quarter else rng.integers(0,32,n),32)
        b=GridTransform(q,rng.integers(0,4,n)*8 if quarter else rng.integers(0,32,n),32)
        labels=[f'{name}:{k}'for k in ('A','B','Ai','Bi')];ops.update(dict(zip(labels,(a,b,a.inverse(),b.inverse()))))
        for j,word in enumerate(((0,2),(0,1,3,2),(0,1),(1,0))):
            src=name;steps=[]
            for k,t in enumerate(word):dst=f't{k}';steps.append(Phase(src,dst,labels[t]));src=dst
            pages.append(ZonePage(Program(f'{name}:{j}',tuple(steps),src),rng.normal(size=(width,8)),normalize_output=j%2==0,output_index=rng.permutation(width)if j%2 else None))
    bank=OperatorBank({k:v.phase_operator()for k,v in ops.items()},{});r=DiscretePhaseReader(bank,frame,pages,ops,{k:1 for k in ops},max_depth=8,max_program_cost=8,max_read_program_cost=40,max_distinct=16,max_receipts=16,max_numeric_bytes=8192,source_generation=f'archive-{seed}-C')
    return r


def exact_source_projection(frame,bins=32):
    packets={};raw_errors={};projected_values={};refusals=[];phase_only_refusals=[]
    for k,v in frame.fields().items():
        z=unpack_real(v);e=encode_events(z,bins,amplitude_bits=16,max_amplitude=1.);phase=encode_events(z,bins,amplitude_bits=0,max_amplitude=1.)
        ee=pack_complex(decode_events(e));pp=pack_complex(decode_events(phase));packets[k]=e;projected_values[k]=ee
        for obj,target in ((e,refusals),(phase,phase_only_refusals)):
            try:cert(frame,k,obj);target.append(False)
            except ValueError:target.append(True)
        raw_errors[k]={'phase16_relative_error':relative_error(v,ee),'phase_only_relative_error':relative_error(v,pp),'source_sha':sha(v),'decoded_sha':sha(ee),'event_sha':event_sha(e),'count':e.count,'indices':e.indices.tolist(),'time_bins':e.time_bins.tolist(),'amplitude_codes':e.amplitude_codes.tolist()}
    projected=KnowledgeFrame(np.concatenate([projected_values[k]for k in frame.names]),frame.widths,frame.names)
    certificates={k:cert(projected,k,e)for k,e in packets.items()}
    return projected,certificates,{'raw_refused':sum(refusals),'phase_only_refused':sum(phase_only_refusals),'fields':len(refusals),'relative_error':relative_error(frame.h,projected.h),'original_sha':sha(frame.h),'projected_sha':sha(projected.h),'projected_identity':projected.identity,'field_receipts':raw_errors},packets


def inverse_checks(reader,frame,packets=None):
    rs=[]
    for p in reader.plans:
        if p.page%4!=2:continue
        op=GridTransform.identity(p.width,p.bins)
        for k in p.ordered_path:op=op.then(reader.declarations[k])
        if packets is None:
            v=frame.fields()[p.source];out=cartesian_apply(op,v);inverse=cartesian_apply(op.inverse(),out);ok=inverse.tobytes()==v.tobytes()
        else:
            e=packets[p.source];out=op.apply_events(e);inverse=op.inverse().apply_events(out);ok=event_sha(e)==event_sha(inverse)
        assert ok;rs.append({'field':p.source,'transform_sha':op.digest,'inverse_exact':ok})
    return rs


def timing_of(fn,reps=3):
    out=None;times=[]
    for _ in range(reps):
        t=perf_counter();r=fn();times.append((perf_counter()-t)*1e6)
        if out is not None:assert out.values.tobytes()==r.values.tobytes()
        out=r
    return out,times


def compare(reader,frame,g,mode,certs=None):
    certs={}if certs is None else certs
    a=reader.quote(frame,g,mode=mode,execution='composed',certificates=certs);b=reader.quote(frame,g,mode=mode,execution='sequential',certificates=certs);q=reader.reference.quote(frame,g)
    wb,db=budget_for(a,b,q)
    # Identical cap and external gate, independent read-local canonical cache.
    x,tx=timing_of(lambda:reader.read(frame,g,wb,db,mode=mode,execution='composed',certificates=certs))
    y,ty=timing_of(lambda:reader.read(frame,g,wb,db,mode=mode,execution='sequential',certificates=certs))
    z,tz=timing_of(lambda:reader.reference.read(frame,g,budget=wb))
    assert x.values.tobytes()==y.values.tobytes() and x.program_cost_total==y.program_cost_total and x.selected==y.selected
    assert [r.output_sha256 for r in x.receipts]==[r.output_sha256 for r in y.receipts]
    if mode=='event':assert [r.event_sha256 for r in x.receipts]==[r.event_sha256 for r in y.receipts]
    return {'mode':mode,'selected':x.selected,'gate':g.tolist(),'exact_sequential_parity':True,'exact_fields':len(x.receipts),'exact_event_fields':len(x.receipts)if mode=='event'else 0,
            'float_reference_relative_error':relative_error(z.values,x.values),'result_sha':sha(x.values),'float_reference_sha':sha(z.values),
            'program_cost':x.program_cost_total,'composed_cost':asdict(x.costs),'sequential_cost':asdict(y.costs),'float_cost':asdict(z.costs),
            'composed_discrete':asdict(x.discrete_work),'sequential_discrete':asdict(y.discrete_work),'same_work_cap':dict(wb.caps),'same_discrete_cap':dict(db.caps),
            'composed_us':tx,'sequential_us':ty,'prepared_float_us':tz,
            'receipts':[asdict(r)for r in x.receipts]},x


def runtime_parity(reader,frame,g,wb,ref,seed):
    owner=object();epoch=object();rt=AdaptiveOperatorRuntime({'continuous':reader.model_handle},OperatorSelector([Plan('continuous',1.)],seed=seed));q=rt.begin(owner,epoch,b'detached-C-query',frame,0,mode='fixed',fixed='continuous',cache_bytes=0)
    try:
        actual=q.read(owner,epoch,b'detached-C-query',frame,{'continuous':g},0,wb,trace=True).resolution
        assert actual.values.tobytes()==ref.values.tobytes()
    finally:q.finish()
    return {'exact_runtime_page_parity':True,'runtime_model_generation':reader.generation.serial,'runtime_model_digest':reader.generation.content_digest,'logical_ticks_only':True}


def run_owner(owner,archive_sha):
    seed=owner['seed'];fmap={}
    for s in owner['sequences']:
        f=KnowledgeFrame(s['frame_h']);assert all(f.identity==r['frame_identity']for r in s['analysis']['cases'])
        if f.identity not in fmap:fmap[f.identity]=(f,[])
        fmap[f.identity][1].append(s['sequence'])
    frames=list(fmap.values());rc=build(seed,frames[0][0],True);re=build(seed,frames[0][0],False);rng=np.random.default_rng(seed+90);out={'owner_seed':seed,'archive_sha':archive_sha,'source_hash':owner['source_hash'],'prior_receipt_sha256':owner['receipt_sha256'],'archived_sequences':len(owner['sequences']),'unique_frames':len(frames),'cart_model':rc.generation.content_digest,'event_model':re.generation.content_digest,'records':[]}
    for j,(f,seqs)in enumerate(frames):
        orig=f.h.tobytes();projected,certs,projection,packets=exact_source_projection(f)
        row={'frame_identity':f.identity,'raw_h':f.h.tolist(),'archived_sequences':seqs,'projection':projection,'projected_h':projected.h.tolist(),'cart_inverse':inverse_checks(rc,f),'event_inverse':inverse_checks(re,projected,packets),'reads':[]}
        gates=[np.ones(12)/12,np.eye(12)[int(rng.integers(0,12))],None];g=np.zeros(12);a=rng.choice(12,4,replace=False);g[a]=.25;gates[-1]=g
        for g in gates:
            # Actual raw C quarter-grid operators exact without reforming h.
            cart,_=compare(rc,f,g,'cartesian');event,eout=compare(re,projected,g,'event',certs)
            # Unmodified original h with nonquadrantal grid op: strict
            # refusal, optional fallback is actual existing prepared reader.
            refused=False
            try:re.quote(f,g,mode='event')
            except ValueError:refused=True
            assert refused
            q=re.quote(f,g,mode='event',allow_fallback=True);wb,db=budget_for(q)
            fallback=re.read(f,g,wb,db,mode='event',allow_fallback=True);ref=re.reference.read(f,g,budget=wb)
            assert fallback.values.tobytes()==ref.values.tobytes() and fallback.costs==ref.costs
            rec={'cartesian_actual_C':cart,'event_projected_C':event,'raw_event_refused':refused,'fallback_exact':True,'fallback_reason':fallback.fallback_reason,
                 'projected_vs_raw_resonance_error':relative_error(ref.values,eout.values),'raw_fallback_result_sha':sha(ref.values)}
            if j==0 and len(row['reads'])==0:
                rec['runtime_parity']=runtime_parity(re,f,g,wb,ref,seed)
                zz=rc.quote(f,g,mode='cartesian');bw,bd=budget_for(zz);o=object();ep=object();ss=PinnedDiscreteSession(rc,o,ep,'detached-q',f,10)
                u=ss.read(o,ep,'detached-q',f,10,g,bw,bd,mode='cartesian');ss.boundary('native_tick');zz=rc.quote(f,g,mode='cartesian');bw,bd=budget_for(zz);v=ss.read(o,ep,'detached-q',f,11,g,bw,bd,mode='cartesian')
                assert u.receipts[0].scope!=v.receipts[0].scope;ss.boundary('authority');bad=False
                try:ss.read(o,ep,'detached-q',f,12,g,bw,bd)
                except StaleSession:bad=True
                assert bad;rec['session_barriers']={'new_segment_scope':True,'authority_stale_refused':True,'logical_only':True}
            assert f.h.tobytes()==orig;row['reads'].append(rec)
        out['records'].append(row)
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();raw=a.archive.read_bytes();data=json.loads(lzma.decompress(raw));rows=[]
    for owner in data['owners']:
        rows.append(run_owner(owner,sha256(raw).hexdigest()));payload={'scope':'archived real C input; detached synthetic operator/pages/gates, no new physical ticks','archive':a.archive.name,'archive_sha256':sha256(raw).hexdigest(),'owners':rows,'physical_ticks':0}
        a.output.write_bytes(lzma.compress((json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n').encode()));print(owner['seed'],'frames',rows[-1]['unique_frames'],flush=True)
if __name__=='__main__':main()
