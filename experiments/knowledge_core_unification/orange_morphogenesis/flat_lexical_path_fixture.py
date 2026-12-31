"""M308 actual Flat sensory cue geometry bound to current lexical M.
Compile corpus keys from the organism's ordinary compute_stimulus_vec64,
not a foreign positional encoder. No learning or token output. Source
inventory and word list observed; query uses only 64D cue.
"""
from hashlib import sha256
import json,zipfile
from collections import defaultdict
import numpy as np
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WORD
from .benchmark_corpus_physical_cue_transfer import STOP
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,REL
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .local_dendritic_intervention import pin

def input_weights(core):
    owner=core.vsa_encoder;return (pin(owner.hashed_sdr.micro_weights),pin(owner.w_proj),pin(owner.base_active_bins),owner.hashed_sdr.learn_updates)

def source_data(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));fit=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[:314]];support=[Packet.observe(f'{WIKI_SHA}:article:{int(i)}',encoded[int(i)]) for i in per[314:-16]];f=np.zeros(n,dtype=np.int64)
    for p in fit:
        for row in p.rows:
            v=np.asarray(row);v=v[v>=0];f+=np.bincount(v,minlength=n)
    weights=np.clip(np.log1p(1000/np.maximum(f,1)),.5,4.);path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,graph,sources=load(path);records=[];membership=defaultdict(set)
    with zipfile.ZipFile(path) as z:
        for file in z.namelist():
            if not file.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(file)).items():
                if sid not in graph:continue
                members=sorted({ix[w.lower()] for w in s['members'] if w.lower() in ix})
                if not members:continue
                raw=sha256(json.dumps((OEWN_SHA,sid,s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();tokens=[w for text in s['definition'] for w in WORD.findall(text.lower()) if w not in STOP];records.append(SenseRecord.observe(sid,raw,members,tokens))
                for i in members:membership[i].add(sid)
    return vocab,fit,support,weights,ids,graph,sources,records,membership

def prepare(core,seed,data,*,transactional_index=False,advanced_paths=False):
    if type(transactional_index)is not bool or type(advanced_paths)is not bool:raise ValueError('explicit transaction policy')
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;fixed=input_weights(core);clock=int(core.chemistry.tick)
    if transactional_index:
        from ziwago.organism.trainer_handoff import data_sha256
        snapshot=core.export_runtime_state();rootpin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w) for w in vocab],dtype=np.float64)
    finally:
        if transactional_index:
            core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==rootpin
    assert keys.shape==(len(vocab),64) and np.isfinite(keys).all() and np.min(np.linalg.norm(keys,axis=1))>0;assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    bank=ContextBank(keys,codes(len(vocab),256,147256),fit,support,radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);comp=ContextComposer(bank,weights);atlas=RelationAtlas(ids+tuple(f'lex:{i}' for i in range(len(vocab))),REL+('has_sense',),seed,1024);lex=LexicalSenseAuthority(bank,comp,atlas,records,key);paths=TypedRelationComposition(atlas,sources,split_fallback=True,prepared_prefix=advanced_paths,shard_fallback=advanced_paths);return LexicalPathAuthority(lex,paths),key,keys,fixed
