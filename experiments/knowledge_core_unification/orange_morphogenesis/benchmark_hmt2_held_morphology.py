"""M413: real source-address HMT2 acquisition, held corpus & vocabulary controls.
The labels are only used to construct morphology triplets and assess ranking;
HMT2 fitting itself consumes exactly sparse overlap, not lemma correctness.
No native physiology ticks, no semantic generation, no runtime admission.
"""
from __future__ import annotations
import argparse, json, hashlib, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h, adaptive_harmonic_morphogenesis as a
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from .benchmark_hmt_native_morphology import verify, VOCAB_SHA, MERGES_SHA, UD_SHA, pin

SHA={'train':UD_SHA,'dev':'39239e0a60db3ae68f4b7036189f11b6692741d10ff8240dd91f74f2760d90f8','test':'fa024f43dc5da3c5ac02563bc9bd0e974f46cbb1560823976a8f342a37dc494a'}

def candidate_pairs(path, enc, split, *, expected_sha=None):
    verify(path,SHA[split] if expected_sha is None else expected_sha); out={}
    for line in path.read_text().splitlines():
        if line.startswith('#'):continue
        r=line.split('\t')
        if len(r)!=10 or not r[0].isdigit():continue
        w,l,u,f=r[1].lower(),r[2].lower(),r[3],set(r[5].split('|'))
        if w==l or not (w.isascii() and l.isascii() and w.isalpha() and l.isalpha()):continue
        role=('plural' if u=='NOUN' and 'Number=Plur' in f else 'past' if u=='VERB' and 'Tense=Past' in f and 'VerbForm=Fin' in f else 'gerund' if u=='VERB' and ('VerbForm=Ger' in f or 'VerbForm=Part' in f and w.endswith('ing')) else 'comparative' if u=='ADJ' and 'Degree=Cmp' in f else None)
        if role is None:continue
        x=tokenizer._bpe_encode_piece(' '+l,enc.vocab,enc.bpe_ranks,{})
        y=tokenizer._bpe_encode_piece(' '+w,enc.vocab,enc.bpe_ranks,{})
        if len(x)==len(y)==1 and x!=y:out.setdefault((role,l),set()).add((x[0],y[0]))
    return [(role,l,*min(p)) for (role,l),p in out.items()]

def order(row, salt):return hashlib.sha256((str(salt)+repr(row)).encode()).digest()

def allocation(all_rows,salt):
    # Holdout assigned first by identity, not geometry/performance. All lemma,
    # token ID and surface token identity across splits stay separate.
    used_lemmas=set();used_ids=set();result={}
    for source,name,limit in [('test','held',240),('dev','cal',240),('train','protected',240),('train','fit',600)]:
        groups={};n=0
        for row in sorted(all_rows[source],key=lambda row:order(row,(salt,name))):
            role,l,x,y=row
            if l in used_lemmas or x in used_ids or y in used_ids:continue
            groups.setdefault(role,[]).append(row);used_lemmas.add(l);used_ids.update((x,y));n+=1
            if n==limit:break
        result[name]=groups
    return result,used_ids

def triples(groups,lookup,bins,used_addresses):
    # Grouping by morphology role prevents trivial cross-role negatives.
    out=[];counts={}
    for role,rows in sorted(groups.items()):
        kept=[]
        for _,l,x,y in rows:
            i,j=lookup[x],lookup[y];p,q=bins[i].tobytes(),bins[j].tobytes()
            if p==q or p in used_addresses or q in used_addresses:continue
            used_addresses.update((p,q));kept.append((i,j))
        if len(kept)<3:continue
        counts[role]=len(kept)
        for i,(x,y) in enumerate(kept):out.append((x,y,kept[(i+1)%len(kept)][1]))
    return np.asarray(out,dtype=np.int64).reshape(-1,3),counts

def batch(name,rows,bins,owner,rng):
    x,y,z=(bins[rows[:,i]] for i in range(3));swap=rng.integers(0,2,(len(rows),8),dtype=bool)
    return a.ContrastBatch(tuple(f'{name}-{i}' for i in range(len(rows))),owner,(0,)*len(rows),x,np.where(swap[...,None],z,y),np.where(swap[...,None],y,z),np.ones((len(rows),8),bool))

def metrics(old,new,mask):
    old=np.asarray(old)>1e-12;new=np.asarray(new)>1e-12;mask=np.asarray(mask,dtype=bool)
    return dict(n=int(mask.sum()),old=int((old&mask).sum()),new=int((new&mask).sum()),gain=int((~old&new&mask).sum()),loss=int((old&~new&mask).sum()))

def margin(geom,x,y,z):
    p,q,r=(geom.encode(v) for v in (x,y,z));return ((p-r)**2).sum(-1)-((p-q)**2).sum(-1)

def cosine(x,y):
    return (x*y).sum(axis=(-1,-2))/np.maximum(np.sqrt((x*x).sum(axis=(-1,-2))*(y*y).sum(axis=(-1,-2))),1e-15)

def measure(old,new,rows,bins):
    x,y,z=(bins[rows[:,i]] for i in range(3));gap=h.sparse_overlap(x,y)-h.sparse_overlap(x,z)
    mo,mn=margin(old,x,y,z),margin(new,x,y,z);sgn=np.sign(gap)
    def cosdiff(g):
        p,q,r=(g.encode(v) for v in (x,y,z));return cosine(p,q)-cosine(p,r)
    return dict(source_module=metrics(sgn*mo,sgn*mn,gap!=0),source_global=metrics(np.sign(gap.sum(-1))*mo.sum(-1),np.sign(gap.sum(-1))*mn.sum(-1),gap.sum(-1)!=0),lemma_l2=metrics(mo.sum(-1),mn.sum(-1),np.ones(len(rows),bool)),lemma_cos=metrics(cosdiff(old),cosdiff(new),np.ones(len(rows),bool)),sparse_lemma=dict(win=int((gap.sum(-1)>0).sum()),ties=int((gap.sum(-1)==0).sum()),n=len(rows)))

def fresh_vocab_rows(bins,indices,n,rng):
    # Each triplet is of actual unique captured token addresses. Use nearest
    # of 16 alternatives under exact sparse overlap, not generated aliases.
    out=[]
    for _ in range(n):
        pool=rng.choice(indices,17,replace=False);gap=h.sparse_overlap(bins[pool[0]],bins[pool[1:]]).sum(-1)
        if gap.max()==gap.min():continue
        out.append((pool[0],pool[1+gap.argmax()],pool[1+gap.argmin()]))
    return np.asarray(out,dtype=np.int64).reshape(-1,3)

def run(seed,assets):
    vocab=assets/'data/gpt2/vocab.json';merges=assets/'data/gpt2/merges.txt';verify(vocab,VOCAB_SHA);verify(merges,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(vocab),str(merges),seed=seed);rng=np.random.default_rng(seed)
    rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s) for s in SHA}
    groups,ids=allocation(rows,seed)
    pool=np.array(sorted(set(range(enc.vocab_size))-ids));fresh=rng.choice(pool,4096,replace=False)
    allids=sorted(ids|set(map(int,fresh)));lookup={x:i for i,x in enumerate(allids)}
    theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    capture=enc.compile_harmonic_microzones(allids,dtype=np.float64);bins=capture.bins
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    used=set();panels={};counts={}
    for name in ('held','cal','protected','fit'):
        panels[name],counts[name]=triples(groups[name],lookup,bins,used)
    # Independent random retention and held vocab identities, disjoint from
    # all morphology and each other; no repeated exact address across pools.
    freshidx=[]
    for t in fresh:
        j=lookup[int(t)];key=bins[j].tobytes()
        if key not in used:used.add(key);freshidx.append(j)
    half=len(freshidx)//2;old_vocab=fresh_vocab_rows(bins,np.asarray(freshidx[:half]),256,rng);held_vocab=fresh_vocab_rows(bins,np.asarray(freshidx[half:]),512,rng)
    old=a.HarmonicGeometry.fixed();owner='m413-'+str(seed);chem=a.ResonanceChemistry(0,0.,tuple(range(8)),(1.,)*8,(0.,)*8,1.,1.,1.,.3,1.,True,owner)
    proposal=a.propose_morphogenesis(old,batch('fit',panels['fit'],bins,owner,rng),batch('cal',panels['cal'],bins,owner,rng),batch('protected',np.concatenate((panels['protected'],old_vocab)),bins,owner,rng),chem)
    new=proposal.candidate
    results={name:measure(old,new,data,bins) for name,data in panels.items()};results['held_vocab']=measure(old,new,held_vocab,bins)
    # Equal plane budget and same affected modules, random frequency only.
    controls=[]
    for _ in range(32):
        g=old
        for e in proposal.evidence:
            if e.status=='selected':g=g.replace(e.module,e.plane,int(rng.choice([f for f in a.FREQS if f not in old.frequencies[e.module]])))
        controls.append({name:measure(old,g,data,bins) for name,data in [('held',panels['held']),('held_vocab',held_vocab)]})
    return dict(seed=seed,captured=len(allids),split_counts=counts,source_sha=SHA,held_vocab=len(held_vocab),protected_vocab=len(old_vocab),source_state_unchanged=True,selected=proposal.selected,evidence=[asdict(e) for e in proposal.evidence],results=results,random_same_budget=controls)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (413101,413111,413121,413131,413141,413151):
        r=run(seed,args.assets);out.append(r);print(seed,r['selected'],r['split_counts'],r['results']['held'],r['results']['held_vocab'],flush=True)
        args.out.write_text(json.dumps({'complete':len(out)==6,'scope':'UD EWT r2.18 split-file, lemma/token/address disjoint; real BPE encoder; synthetic open chemistry receipt; no native ticks','panels':out},indent=2,sort_keys=True)+'\n')
