"""Fresh actual-source worlds with cross-page motif and entropy controls."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke,Write

def make(seed,n,regime):
    rng=np.random.default_rng(seed);ids=[f'entity-{i:03d}'for i in range(n)]
    b=KnowledgeBody('shared-'+str(seed),ids+['sensor','spare'],{'sense':('agent','patient')},deep_limit=4096)
    # Independent generative motifs reused cross-context, not exposed to codec.
    motifs=rng.dirichlet([3,3,3],12);rare=np.array((.77,.16,.07));fields={};places={};receipts={}
    for j,w in enumerate(ids):
        context=j//8;place=('lab',f'context-{context}',7);count=(8,12,16,24)[j%4]
        facets=tuple(range(4))+tuple(sorted(map(int,rng.choice(np.arange(4,64),count-4,replace=False))))
        rows=[]
        for i in facets:
            l=int(rng.integers(64));m=(i+j%3)%len(motifs)
            if regime=='unstructured':p=rng.dirichlet([1,1,1])
            else:
                p=motifs[m].copy();prob=.10 if regime=='repeated'else .50
                if rng.random()<prob:p=np.maximum(p+rng.normal(0,.018,3),.002);p/=p.sum()
            # Last-anchor control: precisely three actual rows in distinct
            # contexts, plus near variants in other pages.
            if regime!='unstructured'and i==0:
                if j in (0,8,16):p=rare.copy()
                elif j%5==2:p=rare+np.array((.01,-.005,-.005))
            rows.append((int(i),l,tuple(map(float,p))))
        f=Field(tuple(rows));receipts[w]=tuple(b.write(write_packet(w,g,f,place),expected_prior=None).receipt for g in ('red','blue'))
        k=key(w,place);verified=factual(b,_probe(k)).paired;assert verified.rows and verified.mask==f.mask;fields[w]=verified;places[w]=place
    return b,fields,places,receipts

def operations(f,p,r,regime):
    ids=list(f);w=ids[-2]
    first=Field(tuple((i,(l+3)%64,tuple(reversed(q)))if i==f[w].rows[0][0]else(i,l,q)for i,l,q in f[w].rows))
    ops=[('revise',tuple(Write(write_packet(w,g,first,p[w],1),0)for g in ('red','blue'))),
         ('ABA_restore',tuple(Write(write_packet(w,g,f[w],p[w],2),1)for g in ('red','blue'))),
         ('revoke',tuple(Revoke(x)for x in r[ids[-1]])),
         ('reacquire',tuple(Write(write_packet(ids[-1],g,f[ids[-1]],p[ids[-1]],1),0)for g in ('red','blue')))]
    if regime!='unstructured':
        for j in (0,8,16):
            u=ids[j];changed=Field(tuple((i,l,(.13,.37,.50))if i==0 else(i,l,q)for i,l,q in f[u].rows))
            ops.append(('retire_anchor_'+str(j),tuple(Write(write_packet(u,g,changed,p[u],1),0)for g in ('red','blue'))))
    return ops
