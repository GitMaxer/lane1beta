"""M364 source-derived ancestor landmarks rather than random-ID regression.
FIT-only frequently observed ancestor landmarks; nonnegative corpus-to-
landmark coefficients, projected into actual bipolar atlas. Held words/no
direct shared FIT senses, human scores audit only, no fact admission.
"""
import argparse,json,random,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import spearmanr
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .lexical_sense_authority import LexicalSenseAuthority
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .source_landmark_geometry import LandmarkAlignment
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL,SIM_SHA
def run(core,seed,data,sl):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};stock,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a0=stock.lexical;da=stock.paths.atlas;atlas=RelationAtlas(da.ids,tuple(da._roles),seed,da.width,packed=True,packed_popcount=True);lex=LexicalSenseAuthority(a0.base,a0.composer,atlas,records,key);paths=TypedRelationComposition(atlas,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);a=LexicalPathAuthority(lex,paths);f=LexicalHierarchyField(a,incremental_degree=True);lp=lex.pin();p=paths.pin();clock=int(core.chemistry.tick)
    # No human values used to construct FIT/CAL. Exclude every benchmark
    # lexical word plus direct shared sense identities to reduce leakage.
    held_words={r[k] for r in sl for k in ('word1','word2')};held={ix[w] for w in held_words if w in ix};held_senses={s for i in held for s in membership.get(i,())};eligible=sorted(i for i,s in membership.items() if i not in held and not (s&held_senses) and 1<=len(s)<=5);rng=np.random.default_rng(seed+364001);fit_rows=[];cal_rows=[];seen=set();partial=0
    for j in rng.permutation(len(eligible)):
        i=eligible[j]
        if i in seen:continue
        cue=key(vocab[i]);h=f.read(cue,(),expected_lexical=lp,expected_paths=p,width=256,mode='multi')
        if h is None or not f.verify(h,cue,(),expected_lexical=lp,expected_paths=p):continue
        seen.add(i);partial+=int(h.partial)
        (fit_rows if len(fit_rows)<512 else cal_rows).append((cue,h))
        if (len(fit_rows)+len(cal_rows))%128==0:print(seed,'qualified train/cal',len(fit_rows),len(cal_rows),flush=True)
        if len(cal_rows)>=128:break
    if len(fit_rows)<512 or len(cal_rows)<128:return dict(seed=seed,qualified=False,fit=len(fit_rows),cal=len(cal_rows))
    model=LandmarkAlignment(f,fit_rows,cal_rows,expected_lexical=lp,expected_paths=p);cache={}
    # Explicitly prevent inference path calling observed membership; held
    # numeric source geometry is obtained only in separately labelled audit.
    for i in sorted(held):
        c=key(vocab[i])
        with patch.object(LexicalSenseAuthority,'query',side_effect=AssertionError('held prediction must use corpus only')):v=model.predict(c,expected_lexical=lp,expected_paths=p)
        if v is not None:assert v.inferred and not v.execution_permitted;cache[i]=v
    gold={};rows=[]
    def get_gold(i):
        if i not in gold:gold[i]=f.read(key(vocab[i]),(),expected_lexical=lp,expected_paths=p,width=1024,mode='specific')
        return gold[i]
    for r in sl:
        if r['word1'] not in ix or r['word2'] not in ix:continue
        i,j=ix[r['word1']],ix[r['word2']]
        if i not in cache or j not in cache:continue
        x,y=cache[i],cache[j];u,v=get_gold(i),get_gold(j);row=dict(human=float(r['SimLex999']),raw=float(x.raw@y.raw),landmark=float(x.coefficients@y.coefficients),hdc=float(x.field@y.field),observed=None if u is None or v is None else float(u.field@v.field));rows.append(row)
    def rho(rows,k):return float(spearmanr([v['human'] for v in rows],[v[k]for v in rows]).statistic) if len(rows)>3 else None
    comparable=[v for v in rows if v['observed'] is not None];metrics=dict(all={k:rho(rows,k) for k in ('raw','landmark','hdc')},matched={k:rho(comparable,k) for k in ('raw','landmark','hdc','observed')},rows=len(rows),matched_rows=len(comparable),held_words_predicted=len(cache))
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,qualified=True,fit=len(fit_rows),cal=len(cal_rows),partial_fit_cal=partial,held_words=len(held),eligible_fit=len(eligible),landmarks=len(model.ids),fit_covered=model.fit_covered,cal_covered=model.cal_covered,policy=model.cal,metrics=metrics)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);_,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (364101,364111,364121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='FIT-only ancestor landmark induced semantic geometry via nonnegative coefficients and actual bipolar atlas, actual stock corpus cue, no held membership prediction or fact admission, human audit only',sources=[OEWN_URL,WIKI_URL,'https://fh295.github.io/simlex'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
