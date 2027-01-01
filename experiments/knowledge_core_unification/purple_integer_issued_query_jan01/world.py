"""Fresh correlated/unstructured actual source worlds with large contexts."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.bound_world import read_packet
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .query import Request

def make(seed,n,regime,context_size):
    rng=np.random.default_rng(seed);ids=[f'entity-{i:03d}'for i in range(n)]
    b=KnowledgeBody('query-'+str(seed),ids+['sensor','spare'],{'sense':('agent','patient')},deep_limit=4096)
    motifs=rng.dirichlet([3,3,3],12);fields={};places={};receipts={}
    for j,w in enumerate(ids):
        context=j//context_size;place=('lab',f'context-{context}',7);count=(8,12,16,24)[j%4]
        facets=tuple(range(6))+tuple(sorted(map(int,rng.choice(np.arange(6,64),count-6,replace=False))))
        rows=[]
        for i in facets:
            l=int(rng.integers(64));m=(i+j%3)%len(motifs)
            if regime=='unstructured':p=rng.dirichlet([1,1,1])
            else:
                p=motifs[m].copy();prob=.10 if regime=='repeated'else .50
                if rng.random()<prob:p=np.maximum(p+rng.normal(0,.018,3),.002);p/=p.sum()
            rows.append((int(i),l,tuple(map(float,p))))
        f=Field(tuple(rows))if j!=1 else fields[ids[0]]
        receipts[w]=tuple(b.write(write_packet(w,z,f,place),expected_prior=None).receipt for z in ('red','blue'))
        k=key(w,place);verified=factual(b,_probe(k)).paired;assert verified.rows and verified.mask==f.mask;fields[w]=verified;places[w]=place
    return b,fields,places,receipts

def operations(f,p,r):
    ids=list(f);w=ids[-2];victim=ids[-1];other=ids[len(ids)//3];changed=Field(tuple((i,(l+3)%64,tuple(reversed(q)))if i in (0,1,2)else(i,l,q)for i,l,q in f[w].rows));conflict=Field(tuple((i,(l+7)%64,tuple(reversed(q)))if i in (0,1)else(i,l,q)for i,l,q in f[other].rows));spare=f[ids[3]]
    return [
      ('revision',tuple(Write(write_packet(w,z,changed,p[w],1),0)for z in ('red','blue'))),
      ('weak_witness',(Write(write_packet('spare','red',spare,p[ids[3]],0),None),)),
      ('qualify_spare',(Write(write_packet('spare','blue',spare,p[ids[3]],0),None),)),
      ('conflict',(Write(write_packet(other,'red',conflict,p[other],1),0),)),
      ('restore_conflict',(Write(write_packet(other,'red',f[other],p[other],2),1),)),
      ('revoke',tuple(Revoke(x)for x in r[victim])),
      ('reacquire',tuple(Write(write_packet(victim,z,f[victim],p[victim],1),0)for z in ('red','blue'))),
      ('ABA_restore',tuple(Write(write_packet(w,z,f[w],p[w],2),1)for z in ('red','blue')))]

def panel(f,p,seed,n_batches=8):
    rng=np.random.default_rng(seed+824);ids=list(f);out=[]
    for b in range(n_batches):
        batch=[]
        # Four related queries typically share context and score competitors;
        # rest independent target/context to expose source proof union.
        center=ids[int(rng.integers(len(ids)))]
        for j in range(8):
            w=center if j<4 else ids[int(rng.integers(len(ids)))];field=f[w];place=p[w];common=Field(tuple(x for x in field.rows if x[0]<6))
            cue=common if j%3 else field
            if j in (1,5):cue=Field(tuple((i,l,tuple(.9*x+.1/3 for x in q))for i,l,q in cue.rows))
            routes=(Route(place,'sense','agent','patient',cue),)
            if j==2:routes+=(Route(('lab','absent',7),'sense','agent','patient',cue),)
            if j==3:routes+=(Route(place,'sense','patient','agent',cue),)
            if j==4:routes=(Route(p[ids[0]],'sense','agent','patient',f[ids[0]]),)
            if j==6:routes+=(Route(place,'sense','agent','patient',common),)
            if j==7 and b%2==0:routes=(Route(('lab','absent',7),'sense','agent','patient',cue),)
            batch.append(Request(routes,top_k=(1,2,4,8)[j%4],max_pages=1 if b%4==3 and j==0 else 64,min_coverage=.5,min_margin=.01,max_score=0. if j==5 and b%3==0 else .4))
        out.append(tuple(batch))
    return out

def read_panel(f,p,seed,n=16):
    rng=np.random.default_rng(seed+919);ids=list(f)
    chosen=[ids[int(rng.integers(len(ids)))]for _ in range(n-3)]
    return tuple(read_packet(w,place=p[w])for w in chosen)+(read_packet('spare',place=p[ids[3]]),read_packet(ids[0],place=('lab','absent',7)),read_packet(ids[0],place=p[ids[0]]))
