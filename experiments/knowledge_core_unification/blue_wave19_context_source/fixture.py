"""Wave19A — one current HKB owner, context-dependent observed relational laws.

The same visible pair can have a different third typed factor depending on
the actual source context. Shared topology is discovered from observed FIT,
not given as edges. Independent source GUARD qualifies one hidden factor per
context. Native evaluator truth comes from independent HELD observations,
never the candidate transport. Source HKB evidence is synthetic, not native
spiking learning; this tests potential joint geometry architecture.
"""
import itertools,json
from hashlib import sha256
from collections import Counter
import numpy as np
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave18_context_charts.charts import fit,infer
from ..blue_wave17_hypergraph.native_candidate import req,unit,WORD_A,WORD_B,ANSWER
CONTEXTS=('north','south','east')
FORMS=('Module {a} carries marker {b} in chamber {c}. Report the badge.',
       'Read the badge for marker {b} on module {a} in chamber {c}.')

def source_fixture(seed,n=144,t=48,g=48,h=144):
    rng=np.random.default_rng(seed);st=rng.permutation(6);N=n+t+g+h;xs=[]
    for c in range(3):
        x=rng.integers(0,3,size=(N,6))
        for a,b,d in (st[:3],st[3:]):x[:,d]=(x[:,a]+x[:,b]+c)%3
        xs.append(x)
    names=[f"source-{i:08x}"for i in rng.permutation(3*N)]
    places=[(HOME[0],f'context-{c}',HOME[2])for c in range(3)]
    def make(real):
        ids=[names[c*N+i]for c in range(3)for i in (range(n+t+g)if real else range(n+t+g,N))]
        b=KnowledgeBody('context-native-world',ids+['sensor'],{'sense':ROLES},deep_limit=4096);out=[]
        for c,place in enumerate(places):
            q=[]
            for i in (range(n+t+g)if real else range(n+t+g,N)):
                who=names[c*N+i];state={f:tuple(float(j==int(z))for j in range(3))for f,z in zip(FACETS,xs[c][i])}
                part='fit'if i<n else 'validate'
                for k in ('a','b'):b.write(paired('event-'+who,who+'-'+k,part,who,'sense','sensor',{},state,place=place))
                q.append(read_packet(who,place=place))
            out.append((tuple(q[:n]),tuple(q[n:n+t]),tuple(q[n+t:]))if real else tuple(q))
        return ExperienceCore(b,'context-native-world',scope=HOME[0]),tuple(out)
    owner,cohorts=make(True);held,H=make(False)
    return owner,cohorts,held,H

class Source:
    def __init__(self,owner,model,axes,locations):
        self.owner=owner;self.model=model;self.axes=axes;self.locations=locations
    def posterior(self,visible):
        x,y,c=visible
        req(self.model.current(self.owner),'current canonical source owner')
        a,b,d=self.axes
        status,p=infer(self.owner,self.model,{a:x,b:y},d,self.locations[c])
        req(status=='inferred_candidate_only','qualified contextual source inference')
        return p

def design(seed):
    owner,C,held,H=source_fixture(seed+17000)
    models,audit=fit(owner,C,FACETS);m=models['local_shared_theta']
    triples=[a for a,s in m.topology if len(a)==3];req(bool(triples),'source FIT learned shared triple')
    axes=tuple(FACETS[i]for i in triples[0]);source=Source(owner,m,axes,m.locations)
    guard=[];truth={}
    for c,(cohort,h) in enumerate(zip(C,H)):
        rr=observations(owner,cohort[2],FACETS,'validate')
        actual=[]
        for r in rr:
            x,y,z=(r.labels[FACETS.index(a)]for a in axes);p=source.posterior((x,y,c));actual.append(int(np.argmax(p))==z)
        req(sum(actual)>=.95*len(actual)and audit['local_shared_theta'][c]['gain_lower']>0,'independent context source GUARD refused')
        guard.append(dict(context=c,exact=sum(actual),total=len(actual),gain_lower=audit['local_shared_theta'][c]['gain_lower']))
        for r in observations(held,h,FACETS,'validate'):
            x,y,z=(r.labels[FACETS.index(a)]for a in axes);k=(x,y,c);req(k not in truth or truth[k]==z,'ambiguous deterministic observed law');truth[k]=z
    req(len(truth)==27,'held independent observed relation coverage')
    P={(x,y,c):source.posterior((x,y,c)).tolist()for c in range(3)for x in range(3)for y in range(3)}
    for c in range(3):req(Counter(int(np.argmax(P[x,y,c]))for x in range(3)for y in range(3))==Counter({i:3 for i in range(3)}),'source class balanced')
    # One common source-only Latin transversal across contexts. It never uses
    # actual hidden target labels or the lexical word codebook.
    choices=[]
    for perm in itertools.permutations(range(3)):
        h=tuple(enumerate(perm))
        if all(len({int(np.argmax(P[x,y,c]))for x,y in h})==3 for c in range(3)):choices.append(h)
    req(bool(choices),'common source-only transversal')
    test=frozenset(min(choices,key=lambda p:sha256(f'{seed}:{p}'.encode()).hexdigest()))
    words=tuple(np.random.default_rng(seed+781).permutation(ANSWER));basis=np.linalg.qr(np.random.default_rng(seed+91).normal(size=(64,3)))[0].T
    rows=[]
    for c in range(3):
        for x in range(3):
            for y in range(3):
                for i,f in enumerate(FORMS):
                    prompt=f.format(a=WORD_A[x],b=WORD_B[y],c=CONTEXTS[c]);split='newpair'if (x,y)in test else 'train'if i==0 else 'newform'
                    rows.append(dict(key=f'{c}-{x}-{y}-{i}',prompt=prompt,split=split,answer=words[truth[x,y,c]],visible=(x,y,c)))
        for s in ('train','newpair'):
            cnt=Counter(r['answer']for r in rows if r['visible'][2]==c and r['split']==s);req(len(cnt)==3 and set(cnt.values())=={2},'complete independently checked native codebook after split')
    opposed=sum(len({int(np.argmax(P[x,y,c]))for c in range(3)})==3 for x in range(3)for y in range(3))
    req(opposed==9,'context-specific acquired source law')
    prov=dict(source_model=m.digest(),source_pin=m.source_pin,owner=owner.digest(),shared_theta=m.topology,axes=axes,guard=guard,held_transversal=sorted(test),
              context_opposed_pairs=opposed,context_locations=m.locations,actual_hkb_sources=2*3*(144+48+48+144),posterior_rows=[dict(visible=k,posterior=v)for k,v in sorted(P.items())],codebook=words)
    return rows,source,basis,prov
