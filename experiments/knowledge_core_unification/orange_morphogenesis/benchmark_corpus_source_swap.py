"""M150 actual source swaps over article size quantiles, frozen FIT prior.

Complete canonical numerical/source state compared to independent rebuild
after every swap, no direct data/readout injected into the organism.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,ContextBank,contribution

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,148101)
    keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64);proj=codes(n,256,147256);fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    support=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]];new=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[-16:-11]]
    opts=dict(radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);bank=ContextBank(keys,proj,fit,support,**opts);ordered=sorted(support,key=lambda p:(sum(map(len,p.rows)),p.source))
    chosen=[ordered[int(q*(len(ordered)-1))] for q in (0.,.25,.5,.75,1.)];sample=set(map(int,rng.choice(n,512,replace=False)));results=[]
    current=list(support)
    for old,fresh in zip(chosen,new):
        da=contribution(old,n,3);db=contribution(fresh,n,3);af=set(map(int,np.union1d(np.flatnonzero(np.diff(da.indptr)),np.flatnonzero(np.diff(db.indptr)))));queries=sorted(sample|af);pin=bank.pin();before={}
        for i in queries:
            r=bank.admit(keys[i],expected_pin=pin)
            if r is not None:before[i]=(r,bank.resolve(r,keys[i],expected_pin=pin))
        image=bank.diagnostic_state()
        try:bank.replace(old.source,fresh,expected_pin=pin,expected_old='stale')
        except ValueError:pass
        else:raise AssertionError('stale old source accepted')
        assert bank.pin()==pin and bank.diagnostic_state()==image
        t=perf_counter();p=bank.replace(old.source,fresh,expected_pin=pin,expected_old=old.pin);dt=perf_counter()-t
        current=[z for z in current if z.source!=old.source]+[fresh]
        t=perf_counter();ref=ContextBank(keys,proj,fit,current,**opts);rt=perf_counter()-t
        assert bank.diagnostic_state()==ref.diagnostic_state()
        untouched=changed=retired=acquired=exact=stale=0
        for i in queries:
            r=bank.admit(keys[i],expected_pin=p);s=ref.admit(keys[i],expected_pin=ref.pin());z=bank.resolve(r,keys[i],expected_pin=p) if r is not None else None
            if r is None or s is None:assert r is None and s is None
            else:assert np.array_equal(z,ref.resolve(s,keys[i],expected_pin=ref.pin())) and r.sources==s.sources
            exact+=1
            if i in before:
                prior,field=before[i];assert bank.resolve(prior,keys[i],expected_pin=pin) is None;stale+=1
                if i not in af:
                    assert r is not None and np.array_equal(z,field) and r.sources==prior.sources;untouched+=1
                elif r is None:retired+=1
                elif not np.array_equal(z,field):changed+=1
            elif r is not None:acquired+=1
        results.append(dict(old_tokens=sum(map(len,old.rows)),new_tokens=sum(map(len,fresh.rows)),affected=len(af),old_untouched_exact=untouched,changed=changed,now_refused=retired,newly_qualified=acquired,queries_exact=exact,stale_rejected=stale,full_state_exact=True,swap_seconds=dt,rebuild_seconds=rt,speedup=rt/dt))
        print(results[-1],flush=True)
    assert native.pins()==native.initial
    return dict(scope='actual core corpus M atomic source swaps with complete state hash equality, independent rebuild, exact native64 cue permits',source=WIKI_URL,archive_sha=WIKI_SHA,assets=ASSETS,vocabulary=n,results=results,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
