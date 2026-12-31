"""M405 actual native GPT2 BPE address capture and corpus morphology test.
UD EWT r2.18 annotations (no source sentences saved); lemma-disjoint
role pairs of single leading-space BPE pieces. Real native address
geometry, not native speech ticks or equivalence of 64D shapes.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from ziwago.app import tokenizer
UD_SHA='d68e06122a702464c613076523d56740f047e5bbe89dd90ec32737e04d952143'
VOCAB_SHA='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
MERGES_SHA='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'
def verify(path,expected):
    if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f'asset pin mismatch {path.name}')
def pairs(path,enc):
    verify(path,UD_SHA);groups={}
    for line in path.read_text().splitlines():
        if not line or line.startswith('#'):continue
        row=line.split('\t')
        if len(row)!=10 or not row[0].isdigit():continue
        word,lemma,upos,feat=row[1],row[2],row[3],set(row[5].split('|'))
        word,lemma=word.lower(),lemma.lower()
        if word==lemma or not (word.isascii() and lemma.isascii() and word.isalpha() and lemma.isalpha()):continue
        role=('plural' if upos=='NOUN' and 'Number=Plur'in feat else 'past' if upos=='VERB' and 'Tense=Past'in feat and 'VerbForm=Fin'in feat else 'gerund' if upos=='VERB' and ('VerbForm=Ger'in feat or 'VerbForm=Part'in feat and word.endswith('ing'))else 'comparative' if upos=='ADJ' and 'Degree=Cmp'in feat else None)
        if role is None:continue
        va=tokenizer._bpe_encode_piece(' '+lemma,enc.vocab,enc.bpe_ranks,{})
        vb=tokenizer._bpe_encode_piece(' '+word,enc.vocab,enc.bpe_ranks,{})
        if len(va)==len(vb)==1 and va[0]!=vb[0]:
            groups.setdefault(role,{}).setdefault(lemma,set()).add((va[0],vb[0]))
    out={}
    for role,lemmas in groups.items():
        seen=set();rows=[]
        for lemma in sorted(lemmas,key=lambda s:sha256((role+s).encode()).hexdigest()):
            a,b=min(lemmas[lemma])
            if a in seen or b in seen:continue
            seen.update((a,b));rows.append((lemma,a,b))
            if len(rows)>=120:break
        if len(rows)>=12:out[role]=rows
    return out
def pin(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def cosine(a,b):
    v=np.sum(a*b,axis=-1);return v/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)
def compare(a,b,negative,fn):
    p=fn(a,b);n=fn(a,negative);d=p-n
    return dict(pos=float(np.mean(p)),neg=float(np.mean(n)),strict_win=int(np.count_nonzero(d>1e-12)),ties=int(np.count_nonzero(abs(d)<=1e-12)),pairs=len(p))
def run(seed,assets):
    vocab=assets/'data/gpt2/vocab.json';merges=assets/'data/gpt2/merges.txt';verify(vocab,VOCAB_SHA);verify(merges,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(vocab),str(merges),seed=seed)
    roles=pairs(assets/'ud-ewt/en_ewt-ud-train.conllu',enc);rng=np.random.default_rng(seed)
    sample=rng.choice(np.arange(enc.vocab_size),2048,replace=False);ids=sorted(set(map(int,sample))|{i for rr in roles.values()for _,a,b in rr for i in (a,b)})
    theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    t=time.perf_counter();table=enc.compile_harmonic_microzones(ids,dtype=np.float64);capture=time.perf_counter()-t
    t=time.perf_counter();legacy=enc.compile_cortical_table(ids).detach().cpu().numpy();legacy_time=time.perf_counter()-t
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    lookup={a:i for i,a in enumerate(ids)};B=table.bins;H=table.flat
    # True captured address aliases vs float64 rounded sketch-only aliases.
    groups={}
    for i,coords in enumerate(H):groups.setdefault(np.round(coords,10).tobytes(),set()).add(B[i].tobytes())
    exact_distinct=len({b.tobytes()for b in B});extra=sum(len(x)-1 for x in groups.values());extra_groups=sum(len(x)>1 for x in groups.values())
    out={}
    for role,rows in roles.items():
        kept=[];used=set()
        for lemma,a,b in rows:
            x,y=lookup[a],lookup[b];k=(B[x].tobytes(),B[y].tobytes())
            if k[0]==k[1]or k[0]in used or k[1]in used:continue
            kept.append((lemma,x,y));used.update(k)
        if len(kept)<12:continue
        q=len(kept)//3;parts=(kept[:q],kept[q:2*q],kept[2*q:])
        def batch(rows,name,shifts=None):
            A=np.asarray([B[x]for _,x,y in rows]);D=np.asarray([B[y]for _,x,y in rows])if shifts is None else h.shift_bins(A,shifts);return h.PairBatch(tuple(name+'-'+str(i)for i in range(len(rows))),A,D,np.ones(A.shape[:2],dtype=bool))
        laws={}
        for min_overlap in (5,4):
            law=h.calibrate_transport(batch(parts[0],'fit'),batch(parts[1],'cal'),min_overlap=min_overlap);held=batch(parts[2],'held');ok=0;count=0
            for m,e in enumerate(law.modules):
                if e.status=='qualified':
                    s=np.zeros(8,dtype=int);s[m]=e.shift;v=h.shift_bins(held.before,s);ok+=int(np.sum(h.sparse_overlap(v,held.after)[:,m]>=min_overlap));count+=len(held.ids)
            laws[str(min_overlap)]=dict(qualified=sum(e.status=='qualified'for e in law.modules),held_supported=ok,held_assigned=count,status=[e.status for e in law.modules])
        x=np.array([i for _,i,j in parts[2]]);y=np.array([j for _,i,j in parts[2]]);negative=np.roll(y,1)
        out[role]=dict(pairs=len(rows),address_distinct=len(kept),split=list(map(len,parts)),laws=laws,hmt=compare(H[x],H[y],H[negative],cosine),legacy=compare(legacy[x],legacy[y],legacy[negative],cosine),sparse=compare(B[x],B[y],B[negative],lambda a,b:h.sparse_overlap(a,b).sum(-1)))
    # Artificial geometric positive using actual real BPE token address rows.
    actual=B[:96];shifts=rng.integers(1,256,8);train=h.PairBatch(tuple('gfit-'+str(i)for i in range(32)),actual[:32],h.shift_bins(actual[:32],shifts),np.ones((32,8),bool));cal=h.PairBatch(tuple('gcal-'+str(i)for i in range(32)),actual[32:64],h.shift_bins(actual[32:64],shifts),np.ones((32,8),bool));law=h.calibrate_transport(train,cal);assert all(e.status=='qualified'for e in law.modules)
    a=h.encode(actual[64:]);b=h.encode(h.shift_bins(actual[64:],shifts));v=law.apply(a,modules=tuple(range(8)));err=np.max(abs(v-b),axis=-1)
    return dict(seed=seed,captured=len(ids),exact_address_distinct=exact_distinct,token_address_aliases=len(ids)-exact_distinct,rounded_hmt_alias_extra=extra,rounded_hmt_alias_groups=extra_groups,capture_seconds=capture,legacy_seconds=legacy_time,theta_unchanged=True,lexical=out,artificial_actual_address_transform_exact=int(np.sum(err<1e-12)),artificial_assigned=int(err.size),max_error=float(err.max()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in (405101,405111,405121):
        r=run(seed,a.assets);panels.append(r);print(seed,r,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual GPT2 BPE encoder source rows and UD EWT r2.18 morphological annotations; artificial shifts separately; no Flat speech ticks or causal semantic evidence',source='https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.18',ud_sha=UD_SHA,vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,torch=torch.__version__,panels=panels),indent=2,sort_keys=True)+'\n')
