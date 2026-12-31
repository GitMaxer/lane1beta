"""Wave18G: live source compiler and current-owner posterior, no prompt map.

Native candidate accepts only actual BPE-observed explicit module/marker
spans. Train on six witnessed lexical source forms; candidate source HKB law
is fitted independently. Dynamic source->posterior->64D works on any qualified
literal role-marker form, not a held prompt inventory. Targets live only in
standard native teacher/evaluator. The explicit two-role grammar is a bounded
candidate; not autonomous extraction of arbitrary natural-language roles.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ziwago.app import tokenizer as bpe
from ..blue_wave17_hypergraph.native_candidate import (ASSETS,design as original_design,WORD_A,WORD_B,unit,req)
from ..blue_wave17_hypergraph.benchmark import fixture,FACETS
from ..blue_wave17_hypergraph.hypergraph import fit,predict
from ..blue_wave17_hypergraph.spectral import fit_spectral,joint
from .source_compiler import learn,resolve
from .balanced_design import balanced
from . import native_repair as base
from . import native_retrieval

NEW_FORMS=('The marker {b} lies beside module {a}. Report the badge.',
           'Which badge describes marker {b} on module {a}?')

def codec(assets):
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'pinned actual BPE')
    bpe._init_bpe_worker(str(assets/'data/gpt2/vocab.json'),str(assets/'data/gpt2/merges.txt'))
    vocab,merges,cache=bpe._worker_bpe_state();rev={i:k for k,i in vocab.items()}
    def enc(text):return [i for piece in bpe._GPT2_PAT.findall(' '+text.strip())for i in bpe._bpe_encode_piece(piece,vocab,merges,cache)]
    def dec(ids):return bytes(bpe._GPT2_BYTE_DECODER[ch]for i in ids for ch in rev[i]).decode('utf-8',errors='replace')
    return enc,dec

class Dynamic:
    def __init__(self,owner,model,models,plan,compiler,enc,dec,basis,triple):
        self.owner=owner;self.model=model;self.models=models;self.plan=plan;self.compiler=compiler;self.enc=enc;self.dec=dec;self.basis=basis;self.triple=triple
        self.receipts=[]
    def visible(self,prompt):
        if not self.model.current(self.owner):return None
        status,v,spans=resolve(self.compiler,prompt,self.enc,self.dec,self.model.source_digest)
        return (v,spans) if status=='observed_source_cue' else None
    def __contains__(self,prompt):return type(prompt)is str and self.visible(prompt)is not None
    def probabilities(self,prompt):
        obs=self.visible(prompt);req(obs is not None,'source compiler refused')
        (x,y),spans=obs;a,b,c=self.triple;cue={a:x,b:y};status,p=joint(self.owner,self.model,self.plan,cue,(c,),location=self.model.location)
        status2,q=predict(self.owner,self.models['dense'],cue,location=self.model.location)
        req(status==status2=='inferred_candidate_only','live source inference refused')
        self.receipts.append(dict(prompt=prompt,bpe=self.enc(prompt),spans=spans,posterior=p.tolist(),source_pin=self.model.source_digest))
        return p,np.asarray(q[c])
    def __getitem__(self,prompt):
        p,q=self.probabilities(prompt);return unit((p-1/3)@self.basis),unit((q-1/3)@self.basis)

class Posterior:
    def __init__(self,dynamic):self.dynamic=dynamic
    def __contains__(self,key):return key in self.dynamic
    def __getitem__(self,key):return self.dynamic.probabilities(key)[0].tolist()

def construct(seed,assets):
    old_rows,_,prov=balanced(seed);owner,fq,cq,_,_,_=fixture(seed+10000,'parity',144,72,144)
    model,models,_=fit(owner,fq,cq,FACETS);plan=fit_spectral(owner,model,fq,cq)
    req(model.current(owner) and model.digest()==prov['model']and plan.digest()==prov['spectrum'],'current independently acquired source law')
    enc,dec=codec(assets);observed=tuple((r['key'],r['prompt'],tuple(r['visible']))for r in old_rows if r['split']=='train')
    compiler=learn(observed,enc,dec,model.source_digest);basis=np.linalg.qr(np.random.default_rng(seed+91).normal(size=(64,3)))[0].T
    triple=tuple(FACETS[i]for i in prov['compared_partition']);codes=Dynamic(owner,model,models,plan,compiler,enc,dec,basis,triple)
    rows=[]
    for r in old_rows:
        row=dict(r);i,j=r['visible']
        if r['split']!='train':
            f=NEW_FORMS[int(r['key'].split('-')[-1])]
            row['prompt']=f.format(a=WORD_A[i],b=WORD_B[j])
        rows.append(row)
    req(len({r['prompt']for r in rows})==18,'unique novel source inventory')
    train_prompts={r['prompt']for r in old_rows if r['split']=='train'}
    req(all(r['prompt']not in train_prompts for r in rows if r['split']!='train'),'novel forms not fit')
    for r in rows:req(codes.visible(r['prompt'])[0]==tuple(r['visible']),'actual compiler source correctness')
    for t in ('module amber marker circle module ivory','module cobalt marker circle','marker circle','module circle marker amber'):
        req(t not in codes,'unknown/ambiguous source must refuse')
    prov=dict(prov,compiler_digest=compiler.digest(),compiler_bindings=[vars(b)for b in compiler.bindings],compiler_fit_sources=[i for i,_,_ in observed],
        dynamic_source=True,known_prompt_table=False,new_forms=NEW_FORMS,role_authority='explicit_literal_marker_only')
    return rows,codes,prov,owner,model,Posterior(codes)

def run(seed,assets,out):
    old_design=base.design;old_acq=base.acquire_sources
    rows,codes,prov,owner,model,post=construct(seed,assets)
    base.design=lambda seed_arg:(rows,codes,prov)if seed_arg==seed else old_design(seed_arg)
    base.acquire_sources=lambda seed_arg,p,r:(owner,model,post)if seed_arg==seed else old_acq(seed_arg,p,r)
    try:native_retrieval.run(seed,assets,out)
    finally:
        base.design=old_design;base.acquire_sources=old_acq
        out.with_name(out.stem+'.compiler.json').write_text(json.dumps(dict(receipts=codes.receipts,compiler_digest=codes.compiler.digest(),source_model=codes.model.digest()),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
