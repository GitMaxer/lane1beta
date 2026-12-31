"""M161 automatic new lexical microzones from real additional text.
Novel target words chosen only by observed frequency/source diversity in
discovery articles, never SimLex labels. Old context vocabulary and
projection remain fixed; independent held article context and human
similarity are audit, not model input or route label.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from scipy import sparse
from .benchmark_corpus_hdc_geometry import source,codes,evaluate,normalize,WIKI_SHA,SIM_SHA,WIKI_URL
from .benchmark_corpus_scale_ppmi import stream,W103_SHA,W103_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_context_bank import Packet,PackedPacket,ContextBank,project_rows
from .growing_corpus_context import NewSource,GrowthBank
LIMIT=5_000_000

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));native=Native(assets,148101)
    def key(w):return np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'),dtype=np.float64)
    keys=np.stack([key(w) for w in vocab]);fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]]
    support=[PackedPacket.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]];proj=codes(n,256,147256)
    base=ContextBank(keys,proj,fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);p=base.pin();base_digest=base.diagnostic_state()
    path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA;exclude={tuple(d[0]) for d in docs if d}
    freq=Counter();div=Counter();tokens=articles=discovery_words=0;discovery_docs=held_docs=0
    for title,doc,_ in stream(path,exclude):
        size=sum(map(len,doc));tokens+=size;articles+=1
        if articles%2:
            local=Counter(w for row in doc for w in row if w not in ix);freq.update(local);div.update(local.keys());discovery_words+=size;discovery_docs+=1
        else:held_docs+=1
        if tokens>=LIMIT:break
    eligible=[w for w in freq if freq[w]>=12 and div[w]>=3];new=sorted(eligible,key=lambda w:(-freq[w],-div[w],w))[:1024];nx={w:i for i,w in enumerate(new)};m=len(new);assert m>0
    new_keys=np.stack([key(w) for w in new]);print('novel observed',m,'eligible',len(eligible),'articles',articles,flush=True)
    sources=[];held=sparse.csr_matrix((m,n),dtype=np.int64);held_proof=[set() for _ in new];tokens2=articles2=0
    def article(doc):
        x=[];y=[]
        for row in doc:
            t=np.asarray([nx.get(w,-1) for w in row],dtype=np.int32);c=np.asarray([ix.get(w,-1) for w in row],dtype=np.int32)
            for d in (1,2,3):
                if len(t)<=d:continue
                for a,b in ((t[:-d],c[d:]),(t[d:],c[:-d])):
                    v=(a>=0)&(b>=0)
                    if np.any(v):x.append(a[v]);y.append(b[v])
        if not x:return sparse.csr_matrix((m,n),dtype=np.int64)
        a=np.concatenate(x);b=np.concatenate(y);return sparse.coo_matrix((np.ones(len(a),dtype=np.int64),(a,b)),shape=(m,n)).tocsr()
    for title,doc,_ in stream(path,exclude):
        size=sum(map(len,doc));tokens2+=size;articles2+=1;mat=article(doc)
        if mat.nnz:
            label=f'{W103_SHA}:article:{sha256(repr(title).encode()).hexdigest()}'
            if articles2%2:
                raw_pin=sha256(repr(doc).encode()).hexdigest();sources.append(NewSource.observed(label,raw_pin,mat))
            else:
                held+=mat
                for i in np.flatnonzero(np.diff(mat.indptr)):held_proof[i].add(label)
        if tokens2>=LIMIT:break
    assert (tokens,articles)==(tokens2,articles2)
    before=[base.admit_prepared(k,expected_pin=p) for k in new_keys];before_false=sum(r is not None for r in before)
    g=GrowthBank(base,new_keys,sources,min_sources=3);gp=g.pin();after=[g.admit(k,expected_pin=gp) for k in new_keys]
    acquired=sum(r is not None and r.row==n+i for i,r in enumerate(after));wrong=sum(r is not None and r.row!=n+i for i,r in enumerate(after))
    fields=np.zeros((m,256),dtype=np.float64)
    for i,r in enumerate(after):
        if r is not None and r.row==n+i:fields[i]=g.resolve(r,new_keys[i],expected_pin=gp)
    hfields=project_rows(held,base._prior,base._projection,base._shift);a=normalize(fields);b=normalize(hfields);valid=np.where((np.linalg.norm(a,axis=1)>0)&(np.linalg.norm(b,axis=1)>0)&np.array([len(z)>=3 for z in held_proof]))[0]
    vv=a[valid]@b[valid].T;cross=dict(n=len(valid),same_cos=float(np.mean(np.diag(vv))),different_cos=float(np.mean(vv[np.arange(len(valid)),np.roll(np.arange(len(valid)),1)])),top1=float(np.mean(np.argmax(vv,axis=1)==np.arange(len(valid)))))
    # Human audit only after vocabulary discovery. Compare coverage of
    # actual qualified words, no source or cue chosen with SimLex label.
    combined=ix|{w:n+i for i,w in enumerate(new)};simrows=[(combined[s['word1']],combined[s['word2']],float(s['SimLex999']),s['POS'],float(s['Assoc(USF)'])) for s in sl if s['word1'] in combined and s['word2'] in combined]
    oldrows=[z for z in simrows if max(z[:2])<n];novelrows=[z for z in simrows if max(z[:2])>=n]
    values=np.zeros((n+m,256),dtype=np.float32);values[n:]=fields
    for i in sorted(set(x for r0 in simrows for x in r0[:2] if x<n)):
        r=g.admit(keys[i],expected_pin=gp)
        if r is not None and r.row==i:values[i]=g.resolve(r,keys[i],expected_pin=gp)
    sim=dict(old=evaluate(values,oldrows),novel=evaluate(values,novelrows) if novelrows else None,all=evaluate(values,simrows),novel_pairs=len(novelrows),total_pairs=len(simrows))
    sample=rng.choice(n,512,replace=False);old_exact=old_refused=old_wrong=0
    for i in sample:
        r=base.admit_prepared(keys[i],expected_pin=p);q=g.admit(keys[i],expected_pin=gp)
        if r is None:continue
        if q is None:old_refused+=1;continue
        if q.row!=i:old_wrong+=1;continue
        assert np.array_equal(base.resolve_prefix_prepared(r,keys[i],256,expected_pin=p),g.resolve(q,keys[i],expected_pin=gp));old_exact+=1
    assert base.diagnostic_state()==base_digest and base.pin()==p
    # Withdraw the largest actual observed contribution, independently
    # reconstruct all new rows, no modification to old source authority.
    removed=max(sources,key=lambda z:(z.counts.nnz,z.source));affected=np.flatnonzero(np.diff(removed.counts.indptr));q=g.revoke(removed.source,expected_pin=gp);ref=GrowthBank(base,new_keys,[z for z in sources if z.source!=removed.source],min_sources=3);assert g.diagnostic_new()==ref.diagnostic_new()
    stale=0;exact=0;new_changed=0;unaffected=0;lost=0
    af=set(map(int,affected))
    for i,k in enumerate(new_keys):
        r=after[i]
        if r is not None:assert g.resolve(r,k,expected_pin=gp) is None;stale+=1
        z=g.admit(k,expected_pin=q);y=ref.admit(k,expected_pin=ref.pin())
        if z is None or y is None:assert z is None and y is None;lost+=int(r is not None);exact+=1;continue
        v=g.resolve(z,k,expected_pin=q);w=ref.resolve(y,k,expected_pin=ref.pin());assert np.array_equal(v,w) and z.proof==y.proof;exact+=1
        if r is not None and r.row==n+i and z.row==n+i:
            if i not in af:assert np.array_equal(v,fields[i]);unaffected+=1
            else:new_changed+=int(not np.array_equal(v,fields[i]))
    assert base.diagnostic_state()==base_digest and native.pins()==native.initial
    return dict(scope='automatic novel lexical microzone acquisition from disjoint observed corpus articles and fixed old context basis, native64 competition; no semantic label input or free speech',sources=[WIKI_URL,W103_URL,'https://fh295.github.io/simlex'],wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,simlex_sha=SIM_SHA,assets=ASSETS,old_vocabulary=n,stream_tokens=tokens,discovery_docs=discovery_docs,held_docs=held_docs,discovery_tokens=discovery_words,eligible_novel=len(eligible),new_rows=m,observed_source_packets=len(sources),before_false=before_false,acquired=acquired,wrong=wrong,independent_context=cross,simlex=sim,old_navigation=dict(exact=old_exact,now_refused=old_refused,wrong=old_wrong,base_full_state_exact=True),withdrawal=dict(affected=len(affected),independent_exact=exact,stale_rejected=stale,changed=new_changed,retained_unaffected_exact=unaffected,lost=lost),complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print({k:v for k,v in z.items() if k!='simlex'},flush=True)
