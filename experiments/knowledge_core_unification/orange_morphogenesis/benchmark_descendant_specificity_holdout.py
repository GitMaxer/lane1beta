"""M368 disjoint pair validation of predeclared 8-hop structural IC proxy.
Pairs disjoint from all M365 sampled audits; fresh atlas seeds, dimensions
256/512/1024, same source receipts and exact weighting geometry. Explicit
current mutation invalidation and independent reverse count oracle.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .lexical_sense_authority import LexicalSenseAuthority
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .descendant_specificity import DescendantSpecificityField
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL,SIM_SHA
def run(core,seed,data,sl):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};stock,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a0=stock.lexical;da=stock.paths.atlas;atlas=RelationAtlas(da.ids,tuple(da._roles),seed,da.width,packed=True,packed_popcount=True);lex=LexicalSenseAuthority(a0.base,a0.composer,atlas,records,key);paths=TypedRelationComposition(atlas,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);a=LexicalPathAuthority(lex,paths);f=LexicalHierarchyField(a,incremental_degree=True);lp=lex.pin();p=paths.pin();d=DescendantSpecificityField(f.hierarchy,expected_pin=p);clock=int(core.chemistry.tick)
    pairs=[r for r in sl if r['word1'] in ix and r['word2'] in ix];seen=set()
    for s in (365101,365111,365121):seen.update(map(int,np.random.default_rng(s+365000).permutation(len(pairs))[:180]))
    held=sorted(set(range(len(pairs)))-seen);chosen=[pairs[held[i]] for i in np.random.default_rng(368000).permutation(len(held))[:220]];cache={};source_cache={};rows=[];stored=[]
    def get(word):
        if word in cache:return cache[word]
        cue=key(word);vals={}
        for width in (256,512,1024):
            h=f.read(cue,(),expected_lexical=lp,expected_paths=p,width=width,mode='specific')
            if h is None:cache[word]=None;return None
            assert f.verify(h,cue,(),expected_lexical=lp,expected_paths=p);vals[f'{width}:base']=h.field;parts=[]
            for x in h.hierarchy:
                k=(x.root,width)
                if k not in source_cache:
                    z=d.read(x,expected_pin=p,depth=8,weighting='ic');assert d.verify(z,expected_pin=p);source_cache[k]=z;stored.append(z)
                parts.append(source_cache[k].field)
            z=np.mean(np.stack(parts),axis=0);vals[f'{width}:ic']=z/max(1e-12,float(np.linalg.norm(z)))
        cache[word]=vals;return vals
    for r in chosen:
        u,v=get(r['word1']),get(r['word2']);z=dict(human=float(r['SimLex999']),same=bool(membership.get(ix[r['word1']],set())&membership.get(ix[r['word2']],set())),covered=u is not None and v is not None)
        if z['covered']:z['metrics']={k:float(u[k]@v[k]) for k in u}
        rows.append(z)
    def audit(z):
        q=[r for r in z if r['covered']];return dict(covered=len(q),rho={k:float(spearmanr([v['human']for v in q],[v['metrics'][k] for v in q]).statistic) for k in q[0]['metrics']} if q else {})
    # Actual source revocation, independent current reverse count oracle.
    selected=next(z for z in stored if z.source.evidence[0].paths);edge=selected.source.evidence[0].paths[0];sid,t=edge[0],edge[-1];src=next(s for s in sources if s.subject==sid);q=paths.revoke(sid,'hypernym',t,expected_pin=p,expected_source=src.digest())
    assert d.read(selected.source,expected_pin=q,depth=8,weighting='ic') is None and not d.verify(selected,expected_pin=q);new=DescendantSpecificityField(f.hierarchy,expected_pin=q);g=graph.copy();g[sid]=g[sid]-{('hypernym',t)};rev={}
    for s,es in g.items():
        for r,v in es:
            if r=='hypernym':rev.setdefault(v,set()).add(s)
    def oracle_count(t):
        nodes={t};front={t}
        for _ in range(8):
            nxt={s for v in front for s in rev.get(v,())}-nodes
            if not nxt:break
            nodes|=nxt;front=nxt
        return len(nodes)-1
    check=set([t]);check.update(z.source.root for z in stored[:96])
    assert all(new.index.count(s,8,expected_pin=q)==oracle_count(s) for s in check);x=f.hierarchy.read(sid,expected_pin=q,width=selected.source.width,mode='specific');z=new.read(x,expected_pin=q,depth=8,weighting='ic');assert new.verify(z,expected_pin=q)
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,queries=len(rows),disjoint_pair_pool=len(held),cache_words=len(cache),all=audit(rows),other=audit([r for r in rows if not r['same']]),withdrawal=dict(stale_refused=True,oracle_counts_exact=len(check),current_field_verified=True))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);_,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (368101,368111,368121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='disjoint unseen pair validation of predeclared 8-hop structural IC observed hierarchy weights, dimensions and source withdrawal exact count control',sources=[OEWN_URL,WIKI_URL,'https://fh295.github.io/simlex','https://arxiv.org/abs/cmp-lg/9511007'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
