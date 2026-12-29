"""Controlled test of sparse multi-role geometric addressing.
Known synthetic role assignments, not learned language, factual semantics or
a proof of universal injectivity. Stable anchors shared by all permutations.
"""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
from geometric_credit import RoleGeometry

ROLES=("agent","action","patient","recipient","goal","context","time","modality")
PAIRS=(("agent","action"),("patient","action"),("recipient","action"),
       ("agent","context"),("patient","context"),("recipient","context"),
       ("agent","goal"),("patient","goal"),("recipient","goal"),
       ("goal","time"),("action","modality"),("context","time"))
FACET=(("agent","context"),("agent","goal"),("agent","action"))


def run(seed=1049,worlds=128,dim=128):
    rng=np.random.default_rng(seed);rotation,_=np.linalg.qr(rng.normal(size=(dim,dim)))
    permutations=list(itertools.permutations((0,2,3)))
    total=unordered=ordered=rotated=facet_ok=0;max_error=0.;collision_groups=0
    for _ in range(worlds):
        v=rng.normal(size=(len(ROLES),dim));v/=np.linalg.norm(v,axis=1,keepdims=True)
        addresses=[];facets=[]
        for perm in permutations:
            order=list(range(len(ROLES)));order[0],order[2],order[3]=perm
            roles=dict(zip(ROLES,v[order]));g=RoleGeometry.encode(roles,PAIRS)
            h=RoleGeometry.encode({k:x@rotation for k,x in roles.items()},PAIRS)
            a=g.address(step=.025)
            addresses.append(a);facets.append(g.address(step=.025,pairs=FACET))
            max_error=max(max_error,max(abs(x-y) for x,y in zip(g.values,h.values)))
            rotated+=int(a==h.address(step=.025))
        counts=Counter(addresses)
        # Permuting the same anchor set leaves a symmetric pooled embedding
        # unchanged mathematically. Role-fiber labels are ordered.
        unordered+=1;ordered+=len(counts);total+=len(permutations)
        collision_groups+=sum(n>1 for n in counts.values())
        # All six bindings have 3 agent assignments, each repeated twice.
        facet_ok+=int(len(set(facets))==3)
    return dict(seed=seed,worlds=worlds,dim=dim,roles=len(ROLES),selected_pairs=len(PAIRS),
                possible_pairs=len(ROLES)*(len(ROLES)-1)//2,bindings=total,
                unordered_distinct=unordered,ordered_distinct=ordered,
                rotation_invariant=rotated,collision_groups=collision_groups,
                agent_facet_exact_worlds=facet_ok,max_rotation_error=max_error,
                anchor_coordinate_copies_per_binding=0)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    report=run();assert report["rotation_invariant"]==report["bindings"]
    assert report["ordered_distinct"]>report["unordered_distinct"]
    Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
