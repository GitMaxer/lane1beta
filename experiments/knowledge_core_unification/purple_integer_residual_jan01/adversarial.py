"""Last-anchor cross-page retirement, source-only epoch ABA, hard cap and recoding drift."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe,values
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_shared_basis_jan01.codec import Policy,key as tkey
from .gate import IntegerGate
from .fast_gate import FastIntegerGate

def fixture(seed=23681):
    rng=np.random.default_rng(seed);ids=[f'entity-{i:03d}'for i in range(32)];b=KnowledgeBody('anchor-'+str(seed),ids+['sensor','spare'],{'sense':('agent','patient')},deep_limit=4096);f={};p={};r={}
    for i,w in enumerate(ids):
        place=('lab',f'context-{i//8}',7);delta=.0007*(i+1)
        v=(.75,.15,.10)if i in (0,8,16)else(.75+delta,.15-delta/2,.10-delta/2)
        field=Field(((0,12,v),*tuple((j,int(rng.integers(64)),tuple(map(float,rng.dirichlet([3,3,3]))))for j in range(1,5))))
        r[w]=tuple(b.write(write_packet(w,g,field,place),expected_prior=None).receipt for g in ('red','blue'))
        f[w]=factual(b,_probe(key(w,place))).paired;p[w]=place
    return b,f,p,r
def update(g,ops):
    old=g.issued;before={id(p)for p in old.pages};t=perf_counter();d=g.commit(g.prepare(old,ops));assert not old.current();c=g.build_candidate(d);new=g.issue(c,d);return dict(ms=(perf_counter()-t)*1e3,epoch=new.epoch,source=new.source_seal,generation=new.generation,old_generation=old.generation,old_source=old.source_seal,old_epoch=old.epoch,old_pages=len(old.pages),retained=sum(id(p)in before for p in new.pages),metrics=dict(new.metrics),allocation=g.allocation())
def audit(g,keys):
    truth={k:factual(g.owner,_probe(k)).paired for k in keys};out=g.issued.read_batch(tuple(keys));worst=0.;pos=neg=0
    for k,(s,f)in zip(keys,out,strict=True):
        t=truth[k]
        if t.rows:
            assert s=='recovered'and _same_field(f,t);pos+=1;worst=max(worst,float(np.max(np.abs(values(f)-values(t)))))
        else:assert f is None;neg+=1
    return dict(positive=pos,negative=neg,max_error=worst)
def run(mode,lattice=True):
    b,f,p,r=fixture();g=(FastIntegerGate if mode=='fast'else IntegerGate)(b,Policy(('sense',),23681,'geo',True,lattice_bits=40),1<<30,256<<10,64<<10);g.combined_budget=g.allocation()['combined']*3;ids=list(f);keys=[key(w,p[w])for w in f]+[key('spare',('lab','context-0',7))];rare=tkey((.75,.15,.10))
    assert rare in {tkey(q)for _,q in g.issued.memory.templates}
    rows=[dict(phase='initial',audit=audit(g,keys),allocation=g.allocation())]
    witness=Write(write_packet('spare','red',f[ids[0]],('lab','context-0',7)),None);x=update(g,(witness,));assert x['old_generation']==x['generation']and x['old_source']==x['source']and x['old_epoch']<x['epoch'];rows.append(dict(phase='source_only',**x,audit=audit(g,keys)))
    for i in (0,8,16):
        w=ids[i];v=Field(tuple((j,l,(.13,.37,.50))if j==0 else(j,l,q)for j,l,q in f[w].rows));x=update(g,tuple(Write(write_packet(w,z,v,p[w],1),0)for z in ('red','blue')));presence=rare in {tkey(q)for _,q in g.issued.memory.templates};assert presence==(i!=16);rows.append(dict(phase='anchor_'+str(i),**x,rare=presence,audit=audit(g,keys)))
    assert rows[-1]['metrics']['rebased']>=2 and rows[-1]['metrics']['retired_templates']==1
    # Long alternating revisions on one address; neighboring rows are
    # always decoded prior numeric M during local rebuild, not source fetch.
    w=ids[1];old=f[w];worst=0.;churn=[]
    for i in range(1,65):
        field=old if i%2==0 else Field(tuple((j,(l+3)%64,tuple(reversed(q)))if j==0 else(j,l,q)for j,l,q in old.rows));x=update(g,tuple(Write(write_packet(w,z,field,p[w],i),i-1)for z in ('red','blue')));a=audit(g,keys);worst=max(worst,a['max_error']);churn.append(dict(i=i,ms=x['ms'],retained=x['retained'],verification=x['metrics']['verification_fact_reads'],source_fetch=x['metrics']['source_fetch'],audit=a))
    # Corrupted source operation rolls back completely.
    old=g.issued;before=b.dumps()
    try:g.commit(g.prepare(old,(Write(write_packet(w,'red',f[w],p[w],1),0),)))
    except (ValueError,TypeError):pass
    assert g.issued is old and old.current()and b.dumps()==before
    # Actual cap-pending without any automatic cap increase.
    g.combined_budget=g.allocation()['combined'];u=ids[-1];tx=tuple(Write(write_packet(u,z,Field(tuple((j,(l+1)%64,q)for j,l,q in f[u].rows)),p[u],1),0)for z in ('red','blue'));pending=g.commit(g.prepare(g.issued,tx));c=g.build_candidate(pending);refused=False
    try:g.issue(c,pending)
    except ValueError:refused=True
    assert refused and g.pending is pending and not old.current()and all(s=='stale_or_pending'for s,_ in old.read_batch(tuple(keys)))
    return dict(mode=mode,lattice=lattice,rows=rows,churn=churn,worst_churn_error=worst,pending_cap=g.combined_budget,pending_alloc=g.allocation(),pending_refusal=refused)
if __name__=='__main__':
    import sys
    mode=sys.argv[1];x=run(mode);Path(__file__).with_name('adversarial_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x['worst_churn_error'],x['rows'][-1]['metrics'],flush=True)
