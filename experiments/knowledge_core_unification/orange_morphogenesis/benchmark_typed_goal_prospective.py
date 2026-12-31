"""M170 typed observed lexical semantics + numeric operator gate on HAPT.
Current physical before-frame and desired cue only; held future used
solely for audit. Source sense set from actual WordNet, ranked by corpus
context, distributed relation geometry; observed grammatical operator
candidate gates negation and multi-goal before lexical calibration.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_corpus_hdc_geometry import source,WORD,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .benchmark_adaptive_typed_semantic import graph
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .benchmark_goal_operator_guard import data,FIT_WORDS,CAL_WORDS,POSITIVES
from .goal_operator_guard import fit
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD,HELD_BAD,run
from .benchmark_hapt_effects import load,HAPT_SHA
from .local_dendritic_intervention import unit

def prepare(assets):
    _,_,vocab,ix,_,_=source(assets);bank,comp,_,_,_,_=prepare_corpus(assets);p=bank.pin();native=Native(assets,148101);key_cache={}
    def key(w):
        if w not in key_cache:key_cache[w]=np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'))
        return key_cache[w]
    ids,edges=graph(assets);atlas=RelationAtlas(ids+tuple(f'lex:{i}' for i in range(len(vocab))),REL+('has_sense',),170101)
    path=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(path.read_bytes()).hexdigest()==OEWN_SHA;records=[]
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                members=sorted({ix[w.lower()] for w in s['members'] if w.lower() in ix})
                if not members:continue
                raw=sha256(json.dumps((OEWN_SHA,sid,s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();tokens=[w for text in s['definition'] for w in WORD.findall(text.lower()) if w not in STOP];records.append(SenseRecord.observe(sid,raw,members,tokens))
    au=LexicalSenseAuthority(bank,comp,atlas,records,key);pin=au.pin()
    fit_rows=data(native,'fit',FIT_WORDS);cal_rows=data(native,'cal',CAL_WORDS);model=fit([r[0] for r in fit_rows],[r[0] for r in cal_rows],length=False)
    # The explicit wrapper must itself pass independent operator CAL.
    # Choose only by CAL positive support, no HAPT or HELD outcome.
    counts0={j:sum(r.observed=='positive' and jj==j and model.predict(r.views)=='positive' for r,_,jj in cal_rows) for j in range(len(POSITIVES))}
    wrapper=POSITIVES[max(counts0,key=lambda j:(counts0[j],-j))]
    phrases=sorted(set(x for v in GOALS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));reps={m:{} for m in ('native','corpus','graph','graph_context')};tokens={q:set(native.ids(q)) for q in phrases};grammar={};info={'sense_queries':0,'sense_qualified':0,'graph_phrases':0}
    def gfield(sid):
        z=atlas.key_rows(atlas.index[sid],0,512).astype(float);src=edges.get(sid)
        if src is None:return unit(z)
        for role,weight in [('hypernym',.8),('similar',.8),('also',.3),('attribute',.2),('antonym',-.8),('mero_part',.25),('mero_member',.25)]:
            v=[t for r,t in src.edges if r==role]
            if v:z+=weight*np.sum(atlas.key_rows([atlas.index[t] for t in v],0,512).astype(float),axis=0)/np.sqrt(len(v))
        return unit(z)
    for q in phrases:
        # Operator cue is full sequence. Semantic cue content is separate,
        # as in an independently typed matrix; no grammar output is fact.
        grammar[q]=model.predict(native.views(native.ids(wrapper.format(a=q))))
        words=[w for w in WORD.findall(q.lower()) if w not in STOP];cues=[key(w) for w in words];z=comp.compose(cues,expected_pin=p);corpus=None if z is None else z[1]
        fields=[]
        for i,c in enumerate(cues):
            context=cues[:i]+cues[i+1:];r=au.query(c,context,expected_pin=pin);info['sense_queries']+=1
            if r is None or r.membership_receipt is None:continue
            info['sense_qualified']+=1;hyp=r.hypotheses
            values=np.asarray([h[1] if h[1] is not None else -1. for h in hyp]);weights=np.exp((values-values.max())/.15);weights/=weights.sum();fields.append(np.sum([w*gfield(h[0]) for w,h in zip(weights,hyp)],axis=0))
        graphfield=unit(np.sum(fields,axis=0)) if fields and np.linalg.norm(np.sum(fields,axis=0))>1e-12 else None
        reps['native'][q]=key(q);reps['corpus'][q]=corpus;reps['graph'][q]=graphfield;reps['graph_context'][q]=None if graphfield is None or corpus is None else np.concatenate((graphfield,corpus))/np.sqrt(2.);info['graph_phrases']+=int(graphfield is not None)
    assert native.pins()==native.initial and pin==au.pin()
    info['wrapper']=wrapper;info['wrapper_cal_support']=counts0;info['grammar']={k:sum(v==k for v in grammar.values()) for k in ('positive','negative','multi','unknown')};info['grammar_cal_bad_positive']=sum(grammar[q]=='positive' for q in CAL_BAD);info['grammar_held_bad_positive']=sum(grammar[q]=='positive' for q in HELD_BAD)
    return reps,tokens,grammar,info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();reps,tokens,grammar,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed in (75101,75111,75121,75131,75141,75151):
        z=run(seed,events,users,reps,tokens,grammar=grammar,mode_names=('native','token','corpus','graph','graph_context'));out.append(z);print(seed,z['state_qualified'],flush=True)
    a.out.write_text(json.dumps(dict(scope='prospective source conditional HAPT map via observed WordNet distributed sense hypotheses and independently trained numeric operator, before-only, strict CAL',sources=[WIKI_URL,OEWN_URL,'https://doi.org/10.24432/C54G7M'],wiki_sha=WIKI_SHA,oewn_sha=OEWN_SHA,hapt_sha=HAPT_SHA,assets=ASSETS,geometry=info,panels=out,complete=True),indent=2,sort_keys=True)+'\n')
