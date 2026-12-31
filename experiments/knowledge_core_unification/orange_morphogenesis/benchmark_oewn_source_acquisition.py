"""M319 observed new source rows expand existing HDC knowledge geometry.
80% initial source subjects; remaining actual source rows withheld from
owner. Reveal one real previously absent subject at a time (source record
from same pinned archive), query identical atlas identities/roles before
and after. Atlas, typed binding, unrelated edges and weights unchanged.
"""
import argparse,json,zipfile
from hashlib import sha256
from pathlib import Path
from collections import Counter
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_hierarchical_source_field import reference
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField

def held_rows(path,ids,observed):
    known=set(ids);held={}
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                if sid in observed:continue
                edges={(r,t) for r in REL for t in s.get(r,()) if t in known};pin=sha256(json.dumps((OEWN_SHA,sid,s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();held[sid]=RelationSource.observe(sid,pin,edges)
    return held

def run(seed,ids,graph,sources,held):
    atlas=RelationAtlas(ids,REL,seed,1024);o=TypedRelationComposition(atlas,sources,split_fallback=True,prepared_prefix=True,shard_fallback=True);f=HierarchicalSourceField(o,one_hop_limit=256);rng=np.random.default_rng(seed+319000);candidates=[];roles=('hypernym','hypernym')
    for root,edges in sorted(graph.items()):
        ts={t for r,t in edges if r=='hypernym'}
        if len(ts)!=1:continue
        t=next(iter(ts));s=held.get(t)
        if s is not None and 1<=sum(r=='hypernym' for r,_ in s.edges)<=8:candidates.append((root,t))
    chosen=[];seen=set()
    for i in rng.permutation(len(candidates)):
        root,t=candidates[i]
        if t in seen:continue
        seen.add(t);chosen.append((root,t))
        if len(chosen)>=12:break
    exclude={t for _,t in chosen};controls=[]
    for root in rng.permutation(sorted(graph)):
        p,un=oracle(graph,root,roles)
        if p and not un and all(t not in exclude for path in p for t in path):controls.append(root)
        if len(controls)>=4:break
    current=dict(graph);results=[];atlas_pin=atlas.pin
    for root,t in chosen:
        g=o.pin();x=o.query(root,roles,expected_pin=g);h=f.read(root,expected_pin=g,width=1024,mode='specific');assert x is not None and h is not None and t not in current and x.status=='unresolved';assert f.verify(h,expected_pin=g);before=[o.query(c,roles,expected_pin=g) for c in controls];before_fields=[f.read(c,expected_pin=g,width=1024,mode='specific') for c in controls]
        # Exactly one actual source publication; no held row was previously
        # stored or decoded by the owner. Its source pin binds archive row.
        newsource=held[t];g2=o.admit_source(newsource,expected_pin=g);current[t]=set(newsource.edges);assert atlas.pin==atlas_pin and o.query(root,roles,expected_pin=g) is None and not f.verify(h,expected_pin=g2)
        y=o.query(root,roles,expected_pin=g2);z=f.read(root,expected_pin=g2,width=1024,mode='specific');gold,un=oracle(current,root,roles);assert set(y.paths)<=set(gold);oracle_field=reference(atlas,current,root,'specific',1024,Counter(q for edges in current.values() for r,q in edges if r=='hypernym'));unaffected=field_same=0
        for c,b0,h0 in zip(controls,before,before_fields):
            v=o.query(c,roles,expected_pin=g2);assert v.paths==b0.paths and v.witnesses==b0.witnesses and v.unresolved==b0.unresolved;unaffected+=1
            h1=f.read(c,expected_pin=g2,width=1024,mode='specific');field_same+=int(np.array_equal(h0.field,h1.field))
        admitted=set(y.paths)-set(x.paths);results.append(dict(new_paths=len(admitted),expected_new=len(gold)-len(x.paths),exact_path=y.paths==gold and un==(y.status=='unresolved'),new_field_changed=not np.array_equal(h.field,z.field),field_delta=float(np.linalg.norm(h.field-z.field)),field_oracle_exact=np.array_equal(z.field,oracle_field),stale_refusals=2,unrelated_path_exact=unaffected,unrelated_field_exact=field_same,atlas_unchanged=True,source_subject_added=True))
    return dict(seed=seed,cases=results,new_sources=len(chosen),control_queries=len(controls),atlas_identities=len(ids))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);panels=[]
    for seed in (319101,319111,319121):
        x=run(seed,ids,g,s,h);panels.append(x);print(seed,{k:sum(v[k] for v in x['cases']) for k in ('new_paths','expected_new','exact_path','new_field_changed','field_oracle_exact','stale_refusals','unrelated_path_exact','unrelated_field_exact')},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual previously withheld OEWN source row acquisition into current typed HDC M, fixed atlas query, prospective path and hierarchy geometry update, unrelated control',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),initial_observed=len(s),initial_held=len(h),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
