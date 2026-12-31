"""M371 source-supervised semantic induction under larger observed corpus.
Pinned 10M source-disjoint WikiText103 support, fixed WikiText2 FIT prior
and known vocabulary, actual native64 cues, 1024D corpus geometry. Same
held SimLex words/direct shared sense exclusion as M362/364; human audit
only, no relation assertion. Compare high-D ridge and landmark induction.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import spearmanr
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL,SIM_SHA
from .benchmark_corpus_scale_ppmi import stream,W103_SHA,W103_URL
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .corpus_context_bank import ContextBank,PackedPacket
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .lexical_sense_authority import LexicalSenseAuthority
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .semantic_geometry_alignment import SemanticGeometryAlignment
from .source_landmark_geometry import LandmarkAlignment
def large_support(assets,docs,vocab):
    path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA;ix={w:i for i,w in enumerate(vocab)};exclude={tuple(d[0]) for d in docs if d};packets=[];tokens=known=0;digest=sha256()
    for title,doc,skipped in stream(path,exclude):
        enc=[np.asarray([ix.get(w,-1) for w in row],dtype=np.int32) for row in doc];tokens+=sum(map(len,enc));known+=sum(int((row>=0).sum())for row in enc);pin=sha256(repr(title).encode()).hexdigest();digest.update(bytes.fromhex(pin));packets.append(PackedPacket.observe(f'{W103_SHA}:article:{pin}',enc))
        if tokens>=10_000_000:break
    if tokens<10_000_000:raise ValueError('insufficient pinned large source corpus')
    return packets,dict(tokens=tokens,known_tokens=known,articles=len(packets),source_order_pin=digest.hexdigest())
def run(core,seed,data,sl,support):
    vocab,fit,_,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    t=time.perf_counter();b=ContextBank(keys,codes(len(vocab),1024,148024),fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);build=time.perf_counter()-t;c=ContextComposer(b,weights);atlas=RelationAtlas(ids+tuple(f'lex:{i}'for i in range(len(vocab))),REL+('has_sense',),seed,1024,packed=True,packed_popcount=True);lex=LexicalSenseAuthority(b,c,atlas,records,key);paths=TypedRelationComposition(atlas,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);a=LexicalPathAuthority(lex,paths);f=LexicalHierarchyField(a,incremental_degree=True);lp=lex.pin();p=paths.pin();print(seed,'actual 1024 corpus built',build,flush=True)
    held_words={r[k]for r in sl for k in ('word1','word2')};held={ix[w]for w in held_words if w in ix};held_senses={s for i in held for s in membership.get(i,())};eligible=sorted(i for i,s in membership.items() if i not in held and not(s&held_senses) and 1<=len(s)<=5);rng=np.random.default_rng(seed+371001);fit_rows=[];cal_rows=[];partial=0
    for j in rng.permutation(len(eligible)):
        i=eligible[j];cue=key(vocab[i]);h=f.read(cue,(),expected_lexical=lp,expected_paths=p,width=1024,mode='specific')
        if h is None or not f.verify(h,cue,(),expected_lexical=lp,expected_paths=p):continue
        partial+=int(h.partial);(fit_rows if len(fit_rows)<768 else cal_rows).append((cue,h))
        if (len(fit_rows)+len(cal_rows))%192==0:print(seed,'qualified train/cal',len(fit_rows),len(cal_rows),flush=True)
        if len(cal_rows)>=192:break
    if len(fit_rows)<768 or len(cal_rows)<192:return dict(seed=seed,qualified=False,fit=len(fit_rows),cal=len(cal_rows))
    model=SemanticGeometryAlignment(f,fit_rows,cal_rows,expected_lexical=lp,expected_paths=p);land=LandmarkAlignment(f,fit_rows,cal_rows,expected_lexical=lp,expected_paths=p);cache={}
    for i in sorted(held):
        cue=key(vocab[i])
        with patch.object(LexicalSenseAuthority,'query',side_effect=AssertionError('held prediction uses corpus only')):v=model.predict(cue,expected_lexical=lp,expected_paths=p);z=land.predict(cue,expected_lexical=lp,expected_paths=p)
        if v is not None and z is not None:assert v.inferred and z.inferred and not v.execution_permitted and not z.execution_permitted;cache[i]=(v,z)
    gold={};rows=[]
    def get_gold(i):
        if i not in gold:gold[i]=f.read(key(vocab[i]),(),expected_lexical=lp,expected_paths=p,width=1024,mode='specific')
        return gold[i]
    for r in sl:
        if r['word1'] not in ix or r['word2'] not in ix:continue
        i,j=ix[r['word1']],ix[r['word2']]
        if i not in cache or j not in cache:continue
        (x,z),(y,w)=cache[i],cache[j];u,v=get_gold(i),get_gold(j);rows.append(dict(human=float(r['SimLex999']),raw=float(x.raw_field@y.raw_field),ridge=float(x.ridge_field@y.ridge_field),neighbors=float(x.neighbor_field@y.neighbor_field),landmark=float(z.coefficients@w.coefficients),landmark_hdc=float(z.field@w.field),observed=None if u is None or v is None else float(u.field@v.field)))
    def rho(rows,k):return float(spearmanr([v['human']for v in rows],[v[k]for v in rows]).statistic) if len(rows)>3 else None
    comparable=[v for v in rows if v['observed']is not None];modes=('raw','ridge','neighbors','landmark','landmark_hdc');metrics=dict(all={k:rho(rows,k)for k in modes},matched={k:rho(comparable,k)for k in modes+('observed',)},rows=len(rows),matched_rows=len(comparable),held_words_predicted=len(cache));assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,qualified=True,fit=len(fit_rows),cal=len(cal_rows),partial_fit_cal=partial,held_words=len(held),eligible_fit=len(eligible),build_seconds=build,alignment=model.cal,landmarks=len(land.ids),landmark_fit_covered=land.fit_covered,landmark_cal_covered=land.cal_covered,landmark_policy=land.cal,metrics=metrics)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);docs,_,vocab,_,_,sl=source(a.assets);packets,stats=large_support(a.assets,docs,vocab);print('large support',stats,flush=True);panels=[]
    for seed in (371101,371111,371121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl,packets);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='source-supervised inductive held-word geometry under 10M actual WikiText103 source-disjoint support and 1024D corpus basis, no held membership prediction or fact admission',sources=[OEWN_URL,WIKI_URL,W103_URL,'https://fh295.github.io/simlex'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,wiki103_sha=W103_SHA,simlex_sha=SIM_SHA,support=stats,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
