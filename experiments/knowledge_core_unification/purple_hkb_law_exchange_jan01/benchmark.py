"""Fresh independent actual HKB sources, source-only lifecycle; deterministic held."""
import json
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..hkb.body import _receipt
from ..purple_hkb_deep_law_jan01.histories import request,field
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_fast_tape_jan01.law import rebind
from .exchange import issue,verify
from .test_exchange import fixture,carrier,packet
SEEDS=(278311,278317); N=24;KINDS=('raw','flat','compact','persistent')
def equal(a,b):
    # Different physical/numeric M encodings need not have identical float
    # bytes; exact source pins/status/level and bounded actual weights required.
    x=dict(a);y=dict(b);wa=x.pop('weights');wb=y.pop('weights')
    if x!=y and x.keys()==y.keys():
        aa=x.pop('alpha');ab=y.pop('alpha')
        if aa!=ab or x!=y:raise AssertionError((x,y,aa,ab))
    else:assert x==y
    assert (wa is None)==(wb is None)
    if wa is None:return 0.
    err=float(np.max(np.abs(np.asarray(wa)-wb)));assert err<1e-8;return err
def run(seed):
    w,o,law=fixture(seed,N);cs={k:carrier(w,k)for k in KINDS};rows=[];before={}
    for phase in ('initial','single','acquire','dispute','correct','revoke','training_stale','explicit_rebind'):
        if phase=='training_stale':o.write(tuple(revision(w.fit[0],1,0,.2,restore=True)));assert not law.current()
        elif phase=='explicit_rebind':law=rebind(law);assert law.current()
        elif phase!='initial':
            for b in cs.values():
                s=w.held[0]
                if phase=='single':ops=(Write(packet(s,'red',0,s.states[3]),None),)
                elif phase=='acquire':ops=(Write(packet(s,'blue',0,s.states[3]),None),)
                elif phase in ('dispute','correct'):
                    st=dict(s.states[3]);p=np.asarray(s.states[2][17]);st[17]=tuple(map(float,.6*p+.4*np.roll(p,1)))
                    ops=(Write(packet(s,'red'if phase=='dispute'else'blue',1,st),0),)
                else:ops=tuple(Revoke(_receipt(p))for p,r in b.owner._active.values() if r.event==s.tag+'-exception')
                assert b.write(ops).status=='source_and_memory_current'
        panel={};ms={};wire={}
        for k,b in cs.items():
            t=perf_counter();data=[];sizes=[]
            for s in w.held[:N]:
                req=request(s);raw=issue(b,req,17,o,law);assert verify(raw,b,req,17,o,law);f=json.loads(raw)
                assert not f['execution_permitted'] and not f['source_authority'] and not f['result']['source_authority'] and not f['result']['execution_permitted']
                data.append(f);sizes.append(len(raw))
            ms[k]=(perf_counter()-t)*1e3;wire[k]=sum(sizes);panel[k]=data
        maxerr=0.
        for k in KINDS[1:]:
            for a,b in zip(panel['raw'],panel[k],strict=True):
                maxerr=max(maxerr,equal(a['result'],b['result']))
                assert a['factual']['factual']==b['factual']['factual']
                assert a['prefix_geometry_proofs']==b['prefix_geometry_proofs']
                assert a['model']==b['model']
        statuses=dict(Counter(x['result']['status']for x in panel['raw']))
        expected={'initial':'hypothesis','single':'revoked_disputed_or_unknown_exception','acquire':'observed_fact','dispute':'revoked_disputed_or_unknown_exception','correct':'observed_fact','revoke':'revoked_disputed_or_unknown_exception','training_stale':'revoked_disputed_or_unknown_exception','explicit_rebind':'revoked_disputed_or_unknown_exception'}[phase]
        assert panel['raw'][0]['result']['status']==expected,(phase,panel['raw'][0]['result']['status'])
        if phase=='initial':before={s.tag:panel['raw'][i]['result']for i,s in enumerate(w.held[:N])}
        if phase!='training_stale':
            for i,s in enumerate(w.held[1:N],1):
                a=before[s.tag];b=panel['raw'][i]['result']
                # Rebind same Spec has new provenance; unrelated result vectors
                # remain equal, current proof changes as it must.
                assert a['status']==b['status']=='hypothesis';assert np.max(np.abs(np.asarray(a['weights'])-b['weights']))<1e-12
        if phase=='training_stale':assert statuses.get('hypothesis',0)==0
        # Held oracle from independently stored truth; facts/exceptions not
        # judged by unmodified law oracle after source correction.
        errors=[]
        for i,s in enumerate(w.held[:N]):
            z=panel['raw'][i]['result']
            if z['status']=='hypothesis':
                expected_field=field(factual(w.truth,_probe(request(s).target)))[17][1]
                errors.append(float(np.max(np.abs(np.asarray(z['weights'])-expected_field))))
        rows.append(dict(phase=phase,statuses=statuses,carrier_parity_versus_raw=3*N,verified=4*N,max_cross_carrier=maxerr,near_exact_held=sum(x<1e-6 for x in errors),held_max_error=max(errors)if errors else None,issue_and_verify_ms=ms,total_wire_bytes=wire,first=panel['raw'][0]['result']))
    return dict(seed=seed,held=N,actual_train_fit=law.fit_count,actual_train_cal=law.cal_count,law_family=law.spec.family,law_rank=law.spec.rank,rows=rows)
if __name__=='__main__':
    out=[];p=Path(__file__).with_name('results.json')
    for seed in SEEDS:
        x=run(seed);out.append(x);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,[(r['phase'],r['statuses'])for r in x['rows']],flush=True)
