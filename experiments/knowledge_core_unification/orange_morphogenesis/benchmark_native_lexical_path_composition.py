"""M307 native 64D lexical navigation feeds source-qualified OEWN composition.
Corpus current cue membership and observed sense sets as in M166; shared
atlas now also stores typed relations. No oracle sense is chosen on polysemy.
Source version pinned, both owner pins required; exact source graph only
independent audit. Separate refusal for unresolved membership and paths.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_corpus_hdc_geometry import source,WORD,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority

def run(assets):
    _,_,vocab,ix,_,_=source(assets);bank,comp,old,new,_,_=prepare_corpus(assets);native=Native(assets,148101);cache={}
    def key(w):
        if w not in cache:cache[w]=np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'))
        return cache[w]
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,graph,sources=load(path);records=[];membership=defaultdict(set)
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                if sid not in graph:continue
                members=sorted({ix[w.lower()] for w in s['members'] if w.lower() in ix})
                if not members:continue
                raw=sha256(json.dumps((OEWN_SHA,sid,s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();tokens=[w for text in s['definition'] for w in WORD.findall(text.lower()) if w not in STOP];records.append(SenseRecord.observe(sid,raw,members,tokens))
                for i in members:membership[i].add(sid)
    atlas=RelationAtlas(ids+tuple(f'lex:{i}' for i in range(len(vocab))),REL+('has_sense',),307101);lex=LexicalSenseAuthority(bank,comp,atlas,records,key);paths=TypedRelationComposition(atlas,sources,split_fallback=True);a=LexicalPathAuthority(lex,paths);lp=lex.pin();pp=paths.pin();rng=np.random.default_rng(307101);chosen=[]
    for lo,hi in ((1,1),(2,4),(5,8),(9,100000)):
        v=sorted(i for i,s in membership.items() if lo<=len(s)<=hi);chosen+=list(map(int,rng.choice(v,min(16,len(v)),replace=False)))
    roles=('hypernym','hypernym');before={};results=[]
    for i in chosen:
        x=a.query(key(vocab[i]),(),roles,expected_lexical=lp,expected_paths=pp);k=len(membership[i]);r=dict(senses=k,qualified=False,paths=0,exact_paths=0,unresolved=0,false_paths=0,bounded_refused=False)
        if x is not None and x.lexical.membership_receipt is not None:
            assert x.lexical.lexical_receipt.row==i and {v[0] for v in x.lexical.hypotheses}==membership[i];assert a.verify(x,key(vocab[i]),(),expected_lexical=lp,expected_paths=pp);r['qualified']=True;r['bounded_refused']=x.status=='sense-limit'
            for sid,score,proof,y in x.paths:
                gold,un=oracle(graph,sid,roles);assert set(y.paths)<=set(gold);r['paths']+=len(y.paths);r['exact_paths']+=int(y.paths==gold and un==(y.status=='unresolved'));r['unresolved']+=int(y.status=='unresolved')
            before[i]=x
        results.append(r)
    target=next(y.paths[0] for x in before.values() for sid,score,proof,y in x.paths if len(y.paths)>0);sub=target[1];dest=target[2];s=next(s for s in sources if s.subject==sub);npin=paths.revoke(sub,roles[1],dest,expected_pin=pp,expected_source=s.digest());mut=graph.copy();mut[sub]=graph[sub]-{(roles[1],dest)};stale=unaffected=correct=changed=0
    for i,x in before.items():
        assert a.query(key(vocab[i]),(),roles,expected_lexical=lp,expected_paths=pp) is None;stale+=1;y=a.query(key(vocab[i]),(),roles,expected_lexical=lp,expected_paths=npin);assert y.lexical==x.lexical;correct+=1
        for ss,score,proof,z in y.paths:
            gold,un=oracle(mut,ss,roles);assert set(z.paths)<=set(gold);oldz=next(v[3] for v in x.paths if v[0]==ss)
            if all(p[0]!=sub for p,w in oldz.witnesses) and not any(p and p[-1]==sub for d,p,status in oldz.unresolved):assert z.paths==oldz.paths and z.witnesses==oldz.witnesses;unaffected+=1
            else:changed+=1
    assert native.pins()==native.initial;return dict(scope='actual native64 cue to observed HDC senses and inferred typed paths; no sense gold selection, independent source graph audit, fixed native weights and changed intermediate M edge',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,assets=ASSETS,atlas_identities=len(atlas.ids),observed_sense_records=len(records),cue_queries=len(chosen),results=results,withdrawal=dict(stale_refusals=stale,lexical_unchanged=correct,unaffected_path_sets=unaffected,dependent_path_sets=changed),complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');print(x,flush=True)
