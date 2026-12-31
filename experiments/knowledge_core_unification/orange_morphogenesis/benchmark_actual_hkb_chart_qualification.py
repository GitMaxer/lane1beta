"""M250 actual observed physical source registration into the existing
detached ExperienceCore/HKB. Each packet records a real KIT sensor window
via a declared bounded signed triadic transform, NOT a made-up
linguistic fact. Train/calibrate the derived numeric chart from these
same exact source observations, bind archive to their active receipts.
Mark one unrelated held observation and simulate dependent withdrawal
inside disposable owner only. No competing authority, no native activation.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_prospective_field_probe import source_fields
from .reliable_chart_delta import principal_delta
from .experience_chart_archive import qualified_pack,qualified_unpack
from .prepared_experience_chart import PreparedExperienceChart
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def run(seed,rs,X,Y,B,G,C):
    # One physical transition per source actor; choose first observed
    # window, independent of target, preventing repeated actor votes.
    chosen=[];seen=set()
    for i,g in enumerate(G):
        if g not in seen:chosen.append(i);seen.add(g)
    ix=np.asarray(chosen);x,y,b,g,c=(a[ix] for a in (X,Y,B,G,C))
    m=source_fields(seed,x,y,b,g);fi,ca,he=m['fi'],m['ca'],m['he']
    U=m['bases']['reliable'];p=m['pred'];base=m['base'];true=y/m['scale'];w=true[fi]-base[fi]
    # Local measured effect geometry from a prior-only source split; this
    # numeric chart is a derived candidate, not an HKB factual prediction.
    keep=m['raw'][fi,0]>=np.median(m['raw'][fi,0])
    _,_,vt=np.linalg.svd(w[keep],full_matrices=True);V=vt[:14].T
    delta=principal_delta(U,V).select(list(range(min(4,principal_delta(U,V).rank))))
    model_pin=sha256(U.astype('<f8').tobytes()+V.astype('<f8').tobytes()+encode(['kit-source-chart',seed,m['lambda_']])).hexdigest()
    pins={r['id']:r['pin'] for r in rs}
    scope='kit-observed-motion';context='prior-to-future-window-v1'
    def identity(i):return 'motion-'+sha256((pins[c[i]]+':'+str(int(ix[i]))).encode()).hexdigest()
    # Numeric measured sensor channels as bounded triadic signs with
    # ordinal absolute magnitude; not a claim of symbolic semantics.
    def encode_vec(v):
        q=np.tanh(v/m['scale']);f={};levels={}
        for j,z in enumerate(q):
            a=float(z);f[LABELS[j]]=[max(-a,0.),1.-abs(a),max(a,0.)];levels[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,levels
    def packet(i,part):
        before,bl=encode_vec(b[i,1]);after,al=encode_vec(y[i])
        return event(identity(i),str(g[i]),identity(i),'observed-motion','sensor',partition=part,scope=scope,context=context,time=int(ix[i]),before=before,after=after,before_levels=bl,after_levels=al)
    body=KnowledgeBody('kit-observed-motion-fixture-v1',[identity(i) for i in range(len(ix))]+['sensor'],{'observed-motion':('prior','future')},deep_limit=4096)
    owner=ExperienceCore(body,'kit-derived-chart',scope=scope)
    obs=tuple(packet(i,'fit') for i in fi)+tuple(packet(i,'validate') for i in ca)
    receipts=tuple(c.receipt for c in owner.revise(obs,expected_digest=owner.digest()))
    assert len(receipts)==len(fi)+len(ca) and len({r[2] for r in receipts})==len(receipts)
    qual=dict(expected_generation=owner.digest(),scope=scope,context=context,model_pin=model_pin)
    before=owner.snapshot()
    raw=qualified_pack(owner,delta,receipts,**qual);q=qualified_unpack(owner,raw,U,receipts,**qual)
    cues=p[he]-base[he];reference=delta.project(cues,U);np.testing.assert_array_equal(q.project(cues,U),reference)
    prepared=PreparedExperienceChart(owner,raw,U,receipts,**qual)
    np.testing.assert_array_equal(prepared.project(owner,cues,expected_generation=owner.digest()),reference)
    assert owner.snapshot()==before
    refusal=0
    # This additional source was not used for fitting or chart selection.
    owner.revise((packet(he[0],'validate'),),expected_digest=owner.digest())
    for func in (lambda:qualified_unpack(owner,raw,U,receipts,**qual),lambda:prepared.project(owner,cues,expected_generation=owner.digest())):
        try:func()
        except ValueError:refusal+=1
        else:raise AssertionError('stale generation accepted')
    qual['expected_generation']=owner.digest();q2=qualified_unpack(owner,raw,U,receipts,**qual);np.testing.assert_array_equal(q2.project(cues,U),reference)
    prepared.close();prepared2=PreparedExperienceChart(owner,raw,U,receipts,**qual);np.testing.assert_array_equal(prepared2.project(owner,cues,expected_generation=owner.digest()),reference)
    # Exact same observed source revoked from the isolated fixture authority,
    # original dataset bytes remain immutable. Fresh owner generation is not
    # enough to reauthorize stale dependencies.
    owner.revise(revocations=(receipts[0],),expected_digest=owner.digest());qual['expected_generation']=owner.digest()
    for func in (lambda:qualified_unpack(owner,raw,U,receipts,**qual),lambda:prepared2.project(owner,cues,expected_generation=owner.digest())):
        try:func()
        except ValueError:refusal+=1
        else:raise AssertionError('revoked source accepted')
    prepared2.close()
    return dict(seed=seed,distinct_actor_records=len(ix),fit=len(fi),cal=len(ca),held=len(he),actual_source_receipts=len(receipts),archive_bytes=len(raw),rank=delta.rank,exact_held_queries=len(cues)*4,refusals=refusal,read_only_owner_exact=True,unrelated_requalified=True,revoked_dependency_refused=True,original_raw_sources_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (250101,250111,250121):
        r=run(seed,rs,X,Y,B,G,C);panels.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='real observed physical KIT sensor summary packets, existing detached ExperienceCore/HKB source authority, exact chart binding to original FIT/CAL receipts, unrelated requalify and simulated dependency withdrawal; no native activation or semantics',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
