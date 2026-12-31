"""One shared owner: acquired literals route to revisable content geometry.

Actual BPE experiment uses pinned native tokenizer primitives and private cache;
all source text, typed categories and numeric navigation cues are authored
synthetic. No cortical state, physical ticks, or autonomous semantic claim.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .experience_core import ExperienceCore, Experience
from .lexical_lease import Example, LexicalLease, input_pin
from ..hkb.body import KnowledgeBody, _receipt
from ..hkb.bound_world import HOME, ROLES, paired, read_packet, report
from ..hkb.contract import Query, decode, encode
from ..hmce.vsa2_projector.morph_benchmark import Stream

AXES = tuple((i, (7*i+1)%64) for i in (8,17,35))
VALUES = ('amber', 'ivory', 'indigo')
CONTEXT = ('north','south','east')
SEEDS = (12301, 12307)
CASES = tuple(product(range(3), repeat=3))
ASSETS = {'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
          'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'}


def H(t):return sha256(t.encode()).hexdigest()


def field(c):
    return {i:tuple(float(j==k) for j in range(3)) for (i,_), k in zip(AXES,c,strict=True)}


def name(c):return 'content-' + ''.join(map(str,c))


def test_text(c, markers, values, contexts):
    i,j,k=c
    a,b,r=markers
    return f'{r} {contexts[k]}, {b} {values[j]} with {a} {values[i]}.'


def panel(seed, enc, dec, tokenizer_pin):
    """Held grammar rearrangements and current M independently witnessed corrections."""
    # Fixed independent literal inventory on each of the two published seeds.
    markers,values,contexts = ((('actor','patient','room'),VALUES,CONTEXT) if seed==12301
                                else (('source','target','zone'),('silver','copper','nickel'),('west','south','east')))
    a,b,r=markers
    train, content = tuple('lex-row-'+str(i) for i in range(len(CASES))), tuple(name(c) for c in CASES)
    body=KnowledgeBody('lexical-world',list(train)+list(content)+['chart','sensor'],
                       {'lexical':ROLES,'sense':ROLES},deep_limit=2048)
    examples=[]
    for i,c in enumerate(CASES):
        x,y,z=c;text=f'{a} {values[x]} receives {b} {values[y]} under {r} {contexts[z]}.';h=H(text)
        q=Query.parse(read_packet(train[i],provenance=h))
        q=replace(q,orientations=(replace(q.orientations[0],predicate='lexical'),))
        # Fixed leave-diagonal lexical combination split; each individual
        # marker/value remains witnessed in other differing combinations.
        for g in ('red','blue'):
            if not x==y==z:
                body.write(paired('text:'+h,f'lex-{i}-{g}','fit',train[i],'lexical','sensor',{},field(c)))
            body.write(report('sense-'+str(i),f'content-{i}-{g}',content[i],field(c)))
        if not x==y==z:
            examples.append(Example(q.wire(),text,tuple(enc(text))))
    c=ExperienceCore(body,'lexical-shared',scope=HOME[0])
    stream=Stream(seed);stream.context=HOME[1]
    def cohort(category,n):
        return tuple(Experience(paired('chart-'+w.group,w.group,'fit','chart','sense','sensor',{},{}),
                                stream.sensor,w.point) for w in stream.samples(category,n))
    c.acquire(HOME[1],stream.sensor,cohort(0,72),cohort(0,32),cohort(4,48),expected_digest=c.digest())
    view=stream.samples(0,1)[0].point
    chart=c.views()[0].digest()
    lease=LexicalLease(c,tuple(examples),AXES,tokenizer_pin,enc,dec,expected_digest=c.digest())
    original_lease=lease.digest()
    input_data={}
    for q in CASES:
        t=test_text(q,markers,values,contexts);ids=tuple(enc(t));input_data[q]=(t,ids,input_pin(tokenizer_pin,t,ids,view))
    def read(q,width,**overrides):
        t,ids,p=input_data[q];kw=dict(expected_pin=original_lease,expected_input_pin=p,expected_digest=c.digest(),
                                    tokenizer_pin=tokenizer_pin,location=HOME,predicate='sense',
                                    from_role=ROLES[0],to_role=ROLES[1],width=width,max_score=1e-8,min_margin=1e-8,
                                    sealed=True,adaptive_bound=True)
        kw.update(overrides)
        return lease.search(t,ids,view,**kw)
    def assert_candidate(r,q,expected):
        assert r.categories==q and r.status=='candidate_only', (r.status,q,r.categories)
        assert r.frame.search.candidate[5]==name(expected) and not r.execution_permitted
        assert not decode(r.frame.wire())['execution_permitted']
        assert r.frame.atlas==chart and r.model_pin==original_lease
    def assess(swapped=False):
        rows={}
        for width in (256,512):
            accepted=0
            for q in CASES:
                expected=(CASES[1] if q==CASES[0] else CASES[0] if q==CASES[1] else q) if swapped else q
                assert_candidate(read(q,width),q,expected);accepted+=1
            rows[str(width)]=accepted
        return rows
    frozen_owner=c.snapshot()
    first=assess()
    assert c.snapshot()==frozen_owner
    # A valid but foreign text repinning cannot become training evidence by
    # reusing the exact directional packet (the HKB event commits text bytes).
    forged=replace(examples[0],text=examples[0].text+' Extra.',ids=tuple(enc(examples[0].text+' Extra.')))
    try:LexicalLease(c,(forged,*examples[1:]),AXES,tokenizer_pin,enc,dec,expected_digest=c.digest())
    except ValueError:pass
    else:raise AssertionError('foreign text as HKB fit witness')
    assert c.snapshot()==frozen_owner
    negatives=0
    for t in (f'{a} {values[0]} {b} {values[1]} {r} {contexts[0]} {a} {values[1]}',
              f'{a} {values[0]} {b} {values[1]} {r} unknown',
              f'{a} {values[0]} {b} {values[1]}',
              f'{a} {contexts[0]} {b} {values[0]} {r} {contexts[2]}'):
        ids=tuple(enc(t));r=lease.search(t,ids,view,expected_pin=original_lease,
             expected_input_pin=input_pin(tokenizer_pin,t,ids,view),expected_digest=c.digest(),
             tokenizer_pin=tokenizer_pin,location=HOME,predicate='sense',from_role=ROLES[0],to_role=ROLES[1])
        assert r.frame is None and r.categories is None;negatives+=1
    p_case=CASES[0];prior=read(p_case,256);old_stamp=c.digest()
    for kw in ({'expected_pin':'0'*64},{'expected_input_pin':'0'*64},{'tokenizer_pin':'0'*64}):
        try:read(p_case,256,**kw)
        except ValueError:pass
        else:raise AssertionError('foreign model/input/tokenizer pin')
    # Swap only the two witnessed content rows. Lexical evidence and A chart
    # stay byte-identical; current read has same text, IDs, numeric input/pin.
    def change(rev,swap):
        packets=tuple(report('sense-'+str(i),f'content-{i}-{g}',content[i],field(CASES[1-i if swap else i]),rev)
                      for i in (0,1) for g in ('red','blue'))
        c.revise(packets,expected_digest=c.digest())
    change(1,True)
    try: read(p_case,256,expected_digest=old_stamp)
    except ValueError: pass
    else: raise AssertionError('stale caller generation')
    swapped=assess(True);again=read(p_case,256)
    assert prior.input_pin==again.input_pin and prior.model_pin==again.model_pin and prior.generation!=again.generation
    change(2,False);restored=assess()
    # Same shared M, but no grammar source trust if a single corroborating
    # witness is revoked. Do not silently refit after this change.
    old_dep=lease._deps[0]
    conflict=paired('text:'+old_dep.text_sha,'new-contradiction','fit',old_dep.address[5],
                    'lexical','sensor',{},field(CASES[-1]))
    pin=c.revise((conflict,),expected_digest=c.digest())[0].receipt
    assert all(read(q,256).status=='stale_lexicon' for q in CASES)
    c.revise(revocations=(pin,),expected_digest=c.digest())
    assert_candidate(read(p_case,256),p_case,p_case)
    c.revise(revocations=(old_dep.pins[0],),expected_digest=c.digest())
    assert all(read(q,256).status=='stale_lexicon' for q in CASES)
    assert c.views()[0].digest()==chart and lease.digest()==original_lease
    # Direct HKB retains separately witnessed facts; a stale grammar never
    # turns candidate output into an authoritative replacement.
    assert c.views()[1].read(read_packet(content[0])).status=='observed'
    return dict(seed=seed, literals=dict(markers=markers,values=values,contexts=contexts),
                fit_combinations=len(examples), unseen_lexical_combinations_per_width=3,lexical_pin=original_lease, atlas_pin=chart, initial=first, swapped=swapped,
                restored=restored, swapped_candidates_per_width=2, protected_per_width=25,
                stale_after_dependent_conflict=27, exact_conflict_repair=True,
                stale_after_dependent_revoke=27, lexical_negatives=negatives,
                invalid_source_pins=4, physical_ticks=0)


def native_tokenizer(assets):
    """Y376 uses exact native tokenizer primitives with private memo cache."""
    from ziwago.app import tokenizer
    from ..yellow.y376.tokenizer import encode as pure
    for f,h in ASSETS.items():assert sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    tokenizer._init_bpe_worker(str(assets/'data/gpt2/vocab.json'),str(assets/'data/gpt2/merges.txt'))
    vocab,merges,cache=tokenizer._worker_bpe_state()
    inv={v:k for k,v in vocab.items()}
    def dec(ids):
        chars=''.join(inv[i] for i in ids)
        return bytes(tokenizer._GPT2_BYTE_DECODER[c] for c in chars).decode('utf8', errors='strict')
    def clean():assert tokenizer._worker_bpe_state()[2] is cache and not cache
    return pure,dec,H(json.dumps(ASSETS,sort_keys=True,separators=(',',':'))),clean


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);a=p.parse_args()
    enc,dec,pin,clean=native_tokenizer(a.assets);rows=[]
    for s in a.seeds:
        r=panel(s,enc,dec,pin);clean();rows.append(r);print(s,r,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual_BPE_primitive_synthetic_external_types_zero_native_ticks',
        assets=ASSETS,tokenizer_pin=pin,cache_unchanged=True,rows=rows),indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':main()
