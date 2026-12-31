"""M148: actual native BPE64 cue -> source-current context M.
No lexical ID passed to admit/resolve. All observed word keys compete;
separate FIT prior articles, SUPPORT articles, newly observed articles.
Strict exact cue identity navigation, not transfer to unseen words.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,evaluate,WIKI_SHA,SIM_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,ContextBank,contribution

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));fitids=per[:314];supportids=per[314:-16];novelids=per[-16:]
    native=Native(assets,148101);t=perf_counter();keys=np.asarray([feature(native.views(tuple(native.ids(w))),'position_map') for w in vocab],dtype=np.float64);print('keys',keys.shape,'sec',perf_counter()-t,flush=True)
    assert keys.shape==(n,64) and np.isfinite(keys).all() and native.pins()==native.initial
    packets={int(i):Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per}
    fit=[packets[int(i)] for i in fitids];support=[packets[int(i)] for i in supportids];new=[packets[int(i)] for i in novelids[:8]]
    proj=codes(n,256,147256).astype(np.float64);opts=dict(radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5)
    t=perf_counter();bank=ContextBank(keys,proj,fit,support,**opts);build=perf_counter()-t;p=bank.pin()
    # Full-key geometric competition audit, independent from owner evidence.
    a=keys/np.linalg.norm(keys,axis=1,keepdims=True);ambiguous=0;wrong=0
    for i in range(0,n,128):
        scores=a[i:i+128]@a.T;ss=np.partition(scores,-2,axis=1)[:,-2:];winner=np.argmax(scores,axis=1);expected=np.arange(i,i+len(scores));ambiguous+=int((ss.max(1)-ss.min(1)<opts['min_margin']).sum());wrong+=int((winner!=expected).sum())
    # Fixed random audit plus every SimLex word; labels do not pick routes.
    simrows=[(ix[s['word1']],ix[s['word2']],float(s['SimLex999']),s['POS'],float(s['Assoc(USF)'])) for s in sl if s['word1'] in ix and s['word2'] in ix]
    common=sorted(set(x for r in simrows for x in r[:2]));sample=sorted(set(rng.choice(n,2048,replace=False).tolist()+common))
    # Add a fixed set of query words sourced from the first observed
    # withdrawal article, to audit the affected and unaffected lifecycle.
    removal=support[0];delta=contribution(removal,n,opts['radius']);affected=np.flatnonzero(np.diff(delta.indptr));sample=sorted(set(sample)|set(map(int,affected)))
    original={};bad=0;started=perf_counter()
    for i in sample:
        r=bank.admit(keys[i],expected_pin=p)
        if r is not None:
            bad+=int(r.row!=i);z=bank.resolve(r,keys[i],expected_pin=p);assert z is not None;original[i]=(r,z)
    qtime=perf_counter()-started
    geo=np.zeros((n,256),dtype=np.float32)
    for i,(_,z) in original.items():geo[i]=z
    sim=evaluate(geo,simrows)
    rare=sorted(w for w,k in counts.items() if k<5);rare=[rare[i] for i in rng.choice(len(rare),512,replace=False)]
    unsupported=sum(bank.admit(feature(native.views(tuple(native.ids(w))),'position_map'),expected_pin=p) is not None for w in rare)
    noise={}
    for sigma in (.001,.005,.02):
        passed=wrong_noise=0
        for i in sample[:512]:
            cue=keys[i]+rng.normal(0,sigma,size=64);r=bank.admit(cue,expected_pin=p)
            if r is not None:passed+=1;wrong_noise+=int(r.row!=i)
        noise[str(sigma)]=dict(total=min(512,len(sample)),passed=passed,wrong=wrong_noise)
    t=perf_counter();q=bank.revoke(removal.source,expected_pin=p);revoke_time=perf_counter()-t
    assert all(bank.resolve(r,keys[i],expected_pin=p) is None for i,(r,z) in original.items())
    t=perf_counter();ref=ContextBank(keys,proj,fit,support[1:],**opts);rebuild_time=perf_counter()-t
    unaffected=unaffected_exact=changed=retired=ref_exact=ref_total=0
    af=set(map(int,affected))
    for i in sample:
        r=bank.admit(keys[i],expected_pin=q);s=ref.admit(keys[i],expected_pin=ref.pin());ref_total+=1
        if r is None or s is None:
            assert r is None and s is None;ref_exact+=1;retired+=int(i in original and i in af);continue
        z=bank.resolve(r,keys[i],expected_pin=q);y=ref.resolve(s,keys[i],expected_pin=ref.pin());assert np.array_equal(z,y) and r.sources==s.sources;ref_exact+=1
        if i not in original:continue
        old,oldz=original[i]
        if i not in af:
            unaffected+=1;unaffected_exact+=int(np.array_equal(z,oldz) and old.sources==r.sources)
        else:changed+=int(not np.array_equal(z,oldz))
    before={i:bank.admit(keys[i],expected_pin=q) for i in sample}
    t=perf_counter()
    for packet in new:q=bank.add(packet,expected_pin=q)
    add_time=perf_counter()-t
    after={i:bank.admit(keys[i],expected_pin=q) for i in sample};newly=sum(before[i] is None and after[i] is not None for i in sample)
    # Independent rebuild after acquisition; every sampled resolved field
    # and source proof exact. No raw source or weights published.
    ref2=ContextBank(keys,proj,fit,support[1:]+new,**opts);new_exact=0
    for i in sample:
        r=after[i];z=ref2.admit(keys[i],expected_pin=ref2.pin())
        if r is None or z is None:assert r is None and z is None
        else:assert np.array_equal(bank.resolve(r,keys[i],expected_pin=q),ref2.resolve(z,keys[i],expected_pin=ref2.pin())) and r.sources==z.sources
        new_exact+=1
    blocked=bank.revoke(fit[0].source,expected_pin=q);assert all(bank.admit(keys[i],expected_pin=blocked) is None for i in sample[:64]);assert native.pins()==native.initial
    return dict(scope='source-qualified corpus contextual M navigation from native64, exact identity only, no direct readout',sources=[WIKI_URL,'https://fh295.github.io/simlex','https://aclanthology.org/Q15-1016/'],archive_sha=WIKI_SHA,simlex_sha=SIM_SHA,assets=ASSETS,vocabulary=n,fit_articles=len(fit),support_articles=len(support),novel_articles=len(new),full_geometry=dict(ambiguous=ambiguous,argmax_wrong_including_ties=wrong),audit_queries=len(sample),admitted=len(original),wrong=bad,unsupported_rare=unsupported,unsupported_total=len(rare),noise=noise,simlex=sim,withdrawal=dict(affected_words=len(affected),affected_field_changed=changed,affected_now_refused=retired,unaffected_exact=unaffected_exact,unaffected_total=unaffected,independent_exact=ref_exact,independent_total=ref_total,stale_rejected=len(original),seconds=revoke_time,full_rebuild_seconds=rebuild_time),acquisition=dict(newly_qualified=newly,independent_exact=new_exact,independent_total=len(sample),seconds=add_time),fit_revocation_blocked=True,native_weights_frozen=True,build_seconds=build,query_resolve_seconds=qtime,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(z,flush=True)
