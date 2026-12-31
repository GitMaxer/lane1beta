"""M305 actual OEWN typed HDC relation composition, full atlas competition.
Observed 80% synset roots; withheld subjects may be retrieved as targets
but cannot produce further observed edges. Complete and unresolved path
strata selected before decoding. After one real edge revoke, verify fixed
queries and exact unaffected local receipts. No lexical input/output claim.
"""
import argparse,json,zipfile,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationSource,RelationAtlas
from .typed_relation_composition import TypedRelationComposition

def load(path):
    if sha256(path.read_bytes()).hexdigest()!=OEWN_SHA:raise ValueError('OEWN pin')
    graph={};sense={};ant=[]
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if f.startswith(('noun.','verb.','adj.','adv.')):
                for a,s in json.load(z.open(f)).items():graph[a]={(k,t) for k in REL for t in s.get(k,())}
            elif f.startswith('entries-'):
                for w,entry in json.load(z.open(f)).items():
                    for tag,e in entry.items():
                        for s in e.get('sense',[]):
                            sense[s['id']]=s['synset'];ant.extend((s['id'],b) for b in s.get('antonym',()))
    ids=tuple(sorted(graph));known=set(ids);fit={a for a in ids if int(sha256(a.encode()).hexdigest()[:8],16)%5!=0}
    for a,b in ant:
        aa,bb=sense.get(a),sense.get(b)
        if aa in fit and bb in fit and aa!=bb:graph[aa].add(('antonym',bb));graph[bb].add(('antonym',aa))
    active={a:{(r,t) for r,t in graph[a] if t in known} for a in fit};src=[RelationSource.observe(a,sha256(repr((OEWN_SHA,a,sorted(active[a]))).encode()).hexdigest(),active[a]) for a in sorted(fit)];return ids,active,src

def oracle(graph,root,roles):
    front=[(root,)];unresolved=[]
    for depth,role in enumerate(roles):
        nxt=[]
        for p in front:
            if p[-1] not in graph:unresolved.append((depth,p));continue
            nxt.extend(p+(t,) for r,t in graph[p[-1]] if r==role)
        front=sorted(set(nxt))
        if len(front)>64:return (),True
    return tuple(front),bool(unresolved)

def run(seed,ids,graph,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);source={s.subject:s for s in sources};rng=np.random.default_rng(seed+305011);roots=list(rng.permutation(sorted(graph)));spec=[];counts={}
    for root in roots:
        for roles in (('hypernym','hypernym'),('hypernym','hypernym','hypernym'),('hypernym','mero_part')):
            paths,un=oracle(graph,root,roles)
            if not paths and not un:continue
            key=(roles,un)
            if counts.get(key,0)>=4:continue
            spec.append((root,roles));counts[key]=counts.get(key,0)+1
        if len(spec)>=24:break
    o=TypedRelationComposition(atlas,sources,split_fallback=True);p=o.pin();results=[];before=[];t0=time.perf_counter()
    for root,roles in spec:
        gold,un=oracle(graph,root,roles);x=o.query(root,roles,expected_pin=p);assert o.verify(x,expected_pin=p) and x.inferred and not x.execution_permitted;want=set(gold);got=set(x.paths);assert got<=want
        results.append(dict(hops=len(roles),oracle_unresolved=un,actual_unresolved=x.status=='unresolved',target_paths=len(want),qualified_paths=len(got),exact=want==got and un==(x.status=='unresolved'),false_complete=un and x.status!='unresolved',witnesses=len(x.witnesses),split_witnesses=sum(v.candidate.layout=='split' for _,v in x.witnesses),max_width=max([v.candidate.width for _,v in x.witnesses],default=0)));before.append(x)
    elapsed=time.perf_counter()-t0;target=next(x for x in before if x.paths and len(x.paths[0])>=3);path=target.paths[0];sub=path[1];role=target.roles[1];dest=path[2];new=o.revoke(sub,role,dest,expected_pin=p,expected_source=source[sub].digest());mut=graph.copy();mut[sub]=graph[sub]-{(role,dest)};unchanged=affected=exact=stale=0
    for old in before:
        assert not o.verify(old,expected_pin=new) and o.query(old.subject,old.roles,expected_pin=p) is None;stale+=1;x=o.query(old.subject,old.roles,expected_pin=new);gold,un=oracle(mut,old.subject,old.roles);assert set(x.paths)<=set(gold);exact+=int(x.paths==gold and un==(x.status=='unresolved'))
        if all(subject!=sub for (subject,r),w in old.witnesses):
            # A previously unresolved frontier at the changed subject might
            # now qualify, so only wholly unrelated traversals require parity.
            if not any(path1 and path1[-1]==sub for depth,path1,status in old.unresolved):assert x.paths==old.paths and x.witnesses==old.witnesses and x.unresolved==old.unresolved;unchanged+=1
        else:affected+=1
    return dict(seed=seed,queries=len(spec),results=results,decode_seconds=elapsed,source_withdrawal=dict(stale_refusals=stale,unaffected_exact=unchanged,affected=affected,updated_exact=exact),competition=len(ids))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (305101,305111,305121):
        x=run(seed,ids,g,s);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual typed OEWN graph, composed source-qualified HDC traversal with full atlas and observed/withheld subject separation',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),observed_subjects=len(s),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
