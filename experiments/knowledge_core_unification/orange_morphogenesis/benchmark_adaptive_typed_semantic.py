"""M165 nested typed relation microzone: degree-aware CAL and source-proof
adaptive qualification on actual OEWN relations. No inferred candidate
substituted by source table. Equal role-isolated control and logical
prefix cost; no runtime energy/semantic generalization claim.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationSource,RelationAtlas,RelationMicrozone
from .numeric_leaf_support import threshold,qualify

def graph(assets):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(path.read_bytes()).hexdigest()==OEWN_SHA
    observed={};sense={};ant=[]
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if f.startswith(('noun.','verb.','adj.','adv.')):
                for sid,s in json.load(z.open(f)).items():observed[sid]={r:tuple(s[r]) for r in REL if r in s}
            elif f.startswith('entries-'):
                for entry in json.load(z.open(f)).values():
                    for e in entry.values():
                        for s in e.get('sense',[]):
                            sense[s['id']]=s['synset'];ant.extend((s['id'],t) for t in s.get('antonym',()))
    antonyms=defaultdict(set)
    for a,b in ant:
        x,y=sense.get(a),sense.get(b)
        if x in observed and y in observed and x!=y:antonyms[x].add(y);antonyms[y].add(x)
    sources={}
    for sid,rs in observed.items():
        edges={(r,t) for r,targets in rs.items() for t in targets if t in observed};edges|={('antonym',t) for t in antonyms[sid]};raw=sha256(repr((OEWN_SHA,sid,tuple(sorted(edges)))).encode()).hexdigest()
        if edges:sources[sid]=RelationSource.observe(sid,raw,edges)
    return tuple(sorted(observed)),sources

BINS=((1,3),(4,10),(11,100000));WIDTHS=(256,512,1024)
def bucket(degree):
    return next(i for i,(l,h) in enumerate(BINS) if l<=degree<=h)
def run(assets):
    ids,sources=graph(assets);rng=np.random.default_rng(165101);atlas=RelationAtlas(ids,REL,165101)
    pairs={'cal':[],'held':[]}
    for l,h in BINS:
        values=sorted(s for s,x in sources.items() if l<=len(x.edges)<=h)
        cal=[v for v in values if int(sha256(v.encode()).hexdigest()[:8],16)%2==0];calset=set(cal);held=[v for v in values if v not in calset]
        for name,group in [('cal',cal),('held',held)]:
            sampled=[group[i] for i in rng.choice(len(group),min(18,len(group)),replace=False)]
            for s in sampled:
                roles=sorted({r for r,t in sources[s].edges})
                for r in roles[:2]:pairs[name].append((s,r))
    # Separate held synsets from calibration, not just relation queries.
    assert not set(x for x,r in pairs['cal'])&set(x for x,r in pairs['held'])
    results={}
    for layout in ('joint','split'):
        def make(rows):
            out=[]
            for sid,role in rows:
                m=RelationMicrozone(atlas,sources[sid],layout=layout);p=m.pin();expected=tuple(sorted(t for r,t in sources[sid].edges if r==role));degree=m.degree()
                variants={w:m.hypotheses(role,w,expected_pin=p) for w in WIDTHS}
                z={w:dict(correct=q.targets==expected and q.margin>0,hits=len(set(q.targets)&set(expected)),support=q.support,margin=q.margin) for w,q in variants.items()}
                out.append((sid,role,degree,m,variants,z,expected))
            return out
        c=make(pairs['cal']);h=make(pairs['held']);gates={};choice={}
        for i in range(len(BINS)):
            rows=[r for r in c if bucket(r[2] if layout=='joint' else len(r[-1]))==i]
            gates[i]={w:threshold([(r[5][w]['margin'],r[5][w]['support'],int(r[5][w]['correct'])) for r in rows],min_good=4) for w in WIDTHS}
            choice[i]=next((w for w in WIDTHS if rows and np.mean([r[5][w]['correct'] for r in rows])>=.95),1024)
        metrics={}
        for w in WIDTHS:
            metrics[str(w)]=dict(queries=len(h),targets=sum(len(z[-1]) for z in h),hits=sum(z[5][w]['hits'] for z in h),exact=sum(z[5][w]['correct'] for z in h))
        results0={m:dict(exact=0,refused=0,wrong_gate=0,attempted_coordinates=0,unique_prefix_coordinates=0,width_counts={str(w):0 for w in WIDTHS}) for m in ('cal_width','cal_gate_then_proof','proof_progressive')}
        revocations=stale=0
        for sid,role,degree,m,variants,z,expected in h:
            b=bucket(degree if layout=='joint' else len(expected));pin=m.pin()
            for mode in results0:
                a=results0[mode];selected=None;last=0
                for w in ([choice[b]] if mode=='cal_width' else WIDTHS):
                    last=w;a['attempted_coordinates']+=w
                    if mode=='cal_gate_then_proof' and not qualify(gates[b][w],z[w]['margin'],z[w]['support']):continue
                    if not z[w]['correct']:a['wrong_gate']+=1
                    receipt=m.qualify(variants[w],expected_pin=pin)
                    if receipt is not None:selected=w;break
                a['unique_prefix_coordinates']+=last
                if selected is None:a['refused']+=1
                else:a['exact']+=1;a['width_counts'][str(selected)]+=1
            q=variants[1024];target=expected[0];old=sources[sid]
            newpin=m.revoke(role,target,expected_pin=pin,expected_source=old.digest())
            ref=RelationMicrozone(atlas,RelationSource.observe(sid,old.raw_pin,[r for r in old.edges if r!=(role,target)]),layout=layout)
            assert m.diagnostic()==ref.diagnostic();revocations+=1
            assert m.qualify(q,expected_pin=pin) is None and m.qualify(q,expected_pin=newpin) is None;stale+=1
        results[layout]=dict(cal_queries=len(c),held_queries=len(h),fixed=metrics,cal_width={str(k):v for k,v in choice.items()},cal_gates={str(k):g for k,g in gates.items()},adaptive=results0,revocations_exact=revocations,stale_rejected=stale)
        print(layout,results[layout],flush=True)
    return dict(scope='actual typed source relation hypervector nested prefixes, degree-aware CAL and exact proof progressive qualification, isolated-role control',sources=[OEWN_URL,'https://doi.org/10.1111/cogs.12261'],oewn_sha=OEWN_SHA,atlas_identites=len(ids),sources_with_edges=len(sources),cal_source_count=len(set(x for x,r in pairs['cal'])),held_source_count=len(set(x for x,r in pairs['held'])),results=results,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
