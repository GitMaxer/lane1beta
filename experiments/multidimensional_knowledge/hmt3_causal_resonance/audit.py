"""Reproducible HMT-3 synthetic contract audit; no native scores or activation."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import numpy as np
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from test_native_causal_resonance import setup,make_probe


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    parity=0.
    locality=0.
    decomposition=0.
    n_planes=0
    cases=Counter()
    routing=Counter()
    linear_effects=[]
    wrong_direction=[]
    for seed in seeds:
        r,w,before,after,receipt,actions=setup(seed)
        rng=np.random.default_rng(seed+1000)
        for m in range(8):
            b=a._basis(r.geometry.frequencies[m]).reshape(256,8)
            for p in range(4):
                pair=rng.normal(size=2)
                source=np.zeros(2048)
                source[m*256:(m+1)*256]=b[:,2*p:2*p+2]@pair
                parity=max(parity,float(np.max(np.abs(w@source-r.maps[m,p]@pair))))
                code=b.T@source[m*256:(m+1)*256]
                code[2*p:2*p+2]-=pair
                locality=max(locality,float(np.linalg.norm(code)))
                n_planes+=1
        exact=(r.geometry.rotate(before.coordinates,receipt.transport)-before.coordinates)
        exact*=((1-np.asarray(receipt.injection))*np.asarray(receipt.decay))[:,None]
        observed=np.concatenate([q.harmonic_delta/q.scale for q in actions])
        decomposition=max(decomposition,float(np.max(np.abs(exact[2]-observed))))
        q=actions[1]
        # An independently defined linear scoring function in the *receiver*
        # space. Directed and opposite controls are intentional constructions,
        # not learned native language effects.
        d=q.native_delta
        grad=d/np.linalg.norm(d)**2
        effect=float(grad@d)*.05
        linear_effects.append(effect)
        wrong_direction.append(float(grad@(-d))*.05)
        for kind in ("ok","missing","silence","recurrence","decoy","boundary",
                     "route","sleep","rival","tie","sham","erased","rollback"):
            res=h.assess_probe(r,q,make_probe(r,q,effect=effect,kind=kind),target=10)
            cases[res.status]+=1
        for e,c in ((-effect,0),(0,0),(effect,effect)):
            res=h.assess_probe(r,q,make_probe(r,q,effect=e,even=c),target=10)
            cases[res.status]+=1
        def trial(i,e):
            action=replace(q,source_id=f"case-{i}",source_tick=i+2)
            return h.Trial(action,make_probe(r,action,effect=e),10)
        fit=[trial(i,effect) for i in range(2)]
        held=[trial(i,effect) for i in range(2,4)]
        protected=[trial(i,0.) for i in range(4,6)]
        candidate=replace(q,source_id="future",source_tick=10)
        for args,origin in (((fit,held,protected),"synthetic"),
                            ((fit,held,protected),"native"),
                            ((fit,[trial(i,-effect) for i in range(2,4)],protected),"synthetic"),
                            ((fit,held,[trial(i,-effect) for i in range(4,6)]),"synthetic"),
                            ((fit,fit,protected),"synthetic")):
            route=h.route_credit(r,candidate,*args,origin=origin,target=10)
            routing[route.status]+=1
            assert np.count_nonzero(route.routing)==int(route.status=="candidate_for_reprobe")
    assert n_planes==256 and parity<5e-14 and locality<5e-14 and decomposition<5e-14
    assert cases["qualified"]==len(seeds) and sum(cases.values())==16*len(seeds)
    assert routing["candidate_for_reprobe"]==len(seeds) and sum(routing.values())==5*len(seeds)
    return {
        "origin":"synthetic_only",
        "native_execution":False,
        "native_credit_qualified":False,
        "seeds":seeds,
        "receiver_planes_checked":n_planes,
        "max_projection_absolute_error":parity,
        "max_outside_plane_l2_residual":locality,
        "max_frozen_gain_decomposition_error":decomposition,
        "constructed_linear_gain_range":[min(linear_effects),max(linear_effects)],
        "constructed_reverse_gain_range":[min(wrong_direction),max(wrong_direction)],
        "response_status_counts":dict(sorted(cases.items())),
        "route_status_counts":dict(sorted(routing.items())),
        "note":"Synthetic trials reuse controlled event fixtures and directed score functions; these are neither independent biological data nor language quality."
    }

if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
