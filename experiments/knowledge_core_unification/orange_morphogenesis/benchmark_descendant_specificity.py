"""M365 structural specificity in actual stock lexical hierarchy vs degree.
Predeclared descendant depths and inverse/IC proxy, SimLex human audit
only. Actual HDC path endpoints all source-qualified; counts weight only.
"""
import argparse,json,random,time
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
    rng=np.random.default_rng(seed+365000);pairs=[r for r in sl if r['word1'] in ix and r['word2'] in ix];chosen=[pairs[i] for i in rng.permutation(len(pairs))[:180]];cache={};source_cache={};rows=[];exact=0
    variants=[(1,'inverse'),(3,'inverse'),(8,'inverse'),(32,'inverse'),(8,'ic'),(32,'ic')]
    def get(word):
        nonlocal exact
        if word in cache:return cache[word]
        cue=key(word);h=f.read(cue,(),expected_lexical=lp,expected_paths=p,width=1024,mode='specific')
        if h is None:cache[word]=None;return None
        assert f.verify(h,cue,(),expected_lexical=lp,expected_paths=p);vals={'base':h.field}
        for depth,weight in variants:
            parts=[]
            for x in h.hierarchy:
                k=(x.root,depth,weight)
                if k not in source_cache:
                    z=d.read(x,expected_pin=p,depth=depth,weighting=weight);assert d.verify(z,expected_pin=p);source_cache[k]=z.field
                    if depth==1:assert np.array_equal(z.field,x.field);exact+=1
                parts.append(source_cache[k])
            z=np.mean(np.stack(parts),axis=0);vals[f'{depth}:{weight}']=z/max(1e-12,float(np.linalg.norm(z)))
        assert np.array_equal(vals['base'],vals['1:inverse']);cache[word]=vals;return vals
    for r in chosen:
        u,v=get(r['word1']),get(r['word2']);z=dict(human=float(r['SimLex999']),same=bool(membership.get(ix[r['word1']],set())&membership.get(ix[r['word2']],set())),covered=u is not None and v is not None)
        if z['covered']:z['metrics']={k:float(u[k]@v[k]) for k in u}
        rows.append(z)
    def audit(z):
        q=[r for r in z if r['covered']];return dict(covered=len(q),rho={k:float(spearmanr([v['human']for v in q],[v['metrics'][k] for v in q]).statistic) for k in q[0]['metrics']} if q else {})
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,queries=len(rows),cache_words=len(cache),depth1_exact=exact,all=audit(rows),other=audit([r for r in rows if not r['same']]))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);_,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (365101,365111,365121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='observed source structural descendant specificity proxy weights for actual stock lexical HDC hierarchy, human audit only, no fact inference admission',sources=[OEWN_URL,WIKI_URL,'https://fh295.github.io/simlex','https://arxiv.org/abs/cmp-lg/9511007'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
