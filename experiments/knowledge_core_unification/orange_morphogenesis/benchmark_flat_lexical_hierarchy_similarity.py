"""M329 stock Flat lexical cue -> current hierarchy mixture -> human audit.
No oracle sense selection; bounded observed sense mixture and explicit
partial coverage. Independent SimLex human scores only evaluation, no
fitting. Compare observed self identity and corpus context controls.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL,SIM_SHA
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .lexical_hierarchy_field import LexicalHierarchyField

def run(core,seed,data,sl):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};a,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);f=LexicalHierarchyField(a);l=a.lexical.pin();p=a.paths.pin();rng=np.random.default_rng(seed+329000);allpairs=[r for r in sl if r['word1'] in ix and r['word2'] in ix];chosen=[allpairs[i] for i in rng.permutation(len(allpairs))[:160]];cache={};rows=[];clock=int(core.chemistry.tick)
    def get(word):
        if word in cache:return cache[word]
        cue=key(word);v={}
        for width,mode in ((256,'multi'),(1024,'specific')):
            h=f.read(cue,(),expected_lexical=l,expected_paths=p,width=width,mode=mode)
            if h is None:cache[word]=None;return None
            assert f.verify(h,cue,(),expected_lexical=l,expected_paths=p);assert h.lexical.lexical_receipt.row==ix[word];v[str(width)]=h
        row=v['256'].lexical.lexical_receipt.row;c=a.lexical.base._fields[row];v['corpus']=c/max(1e-12,float(np.linalg.norm(c)));cache[word]=v;return v
    t0=time.perf_counter()
    for r in chosen:
        u,v=r['word1'],r['word2'];x,y=get(u),get(v);z=dict(score=float(r['SimLex999']),covered=x is not None and y is not None,observed_shared=bool(membership.get(ix[u],set())&membership.get(ix[v],set())))
        if z['covered']:
            z['partial']=x['256'].partial or y['256'].partial;z['ambiguous']=len(x['256'].hierarchy)>1 or len(y['256'].hierarchy)>1;z['metrics']={'hier256':float(x['256'].field@y['256'].field),'hier1024':float(x['1024'].field@y['1024'].field),'self256':float(x['256'].self_field@y['256'].self_field),'self1024':float(x['1024'].self_field@y['1024'].self_field),'corpus':float(x['corpus']@y['corpus'])}
        rows.append(z)
    def audit(z):
        q=[r for r in z if r['covered']];out={}
        for mode in ('hier256','hier1024','self256','self1024','corpus'):
            vv=[r['metrics'][mode] for r in q];out[mode]=float(spearmanr([r['score'] for r in q],vv).statistic) if len(q)>3 and np.ptp(vv)>0 else None
        return dict(total=len(z),covered=len(q),rho=out)
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock;return dict(seed=seed,queries=len(rows),cache_words=len(cache),seconds=time.perf_counter()-t0,all=audit(rows),other=audit([r for r in rows if not r['observed_shared']]),full_hierarchy=audit([r for r in rows if r['covered'] and not r['partial']]),covered_partial=sum(r['covered'] and r['partial'] for r in rows),covered_ambiguous=sum(r['covered'] and r['ambiguous'] for r in rows))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);_,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (329101,329111,329121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='ordinary Flat64 cue to source-current lexical hierarchy and independent human similarity audit, observed sense mixture only',sources=[OEWN_URL,WIKI_URL,'https://fh295.github.io/simlex'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
