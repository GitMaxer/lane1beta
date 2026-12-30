"""Constructed identifiability exercise, not language or generalization proof.
Same scalar p encodes neutral and opposing-role superposition; test whether the
simplex and mask preserve the distinction under group-held noisy retrieval.
"""
import argparse,json,pathlib
import numpy as np
from .geometry import Microfield,fit_attractor,rank_attractors
from ..hmce.schema import LABELS,INDEX


def w_for_p(p):return (max(0.,1.-2*p),1.-abs(2*p-1.),max(0.,2*p-1.))

def scalar(f):
    p=np.zeros(64)
    for name in LABELS:
        w=f.weights(name)
        if w is not None:p[INDEX[name]]=w[1]*.5+w[2]
    return p


def run(seed):
    r=np.random.default_rng(seed); facets=tuple(r.choice(LABELS,size=8,replace=False));tc=facets[:4];mc=facets[4:]
    def paired(kind, mask=False, remove_mixture=False):
        wp={k:w_for_p(float(np.clip((.18 if kind==0 else .82)+r.normal(0,.045),.02,.98))) for k in tc}
        known_t=[k for k in tc if not mask or r.random()>.35]
        if not known_t:known_t=[tc[0]]
        known_m=[] if remove_mixture else [k for k in mc if not mask or r.random()>.35]
        if not known_m and not remove_mixture:known_m=[mc[0]]
        shared={k:wp[k] for k in known_t}; out=[]
        for mix in (False,True):
            v=dict(shared)
            for k in known_m:
                outer=float(r.uniform(.02,.10) if not mix else r.uniform(.39,.48))
                v[k]=(outer,1.-2*outer,outer)
            out.append(Microfield.from_weights(v))
        return out
    obs={f'{kind}-{mix}':[] for kind in (0,1) for mix in (0,1)}
    for k in (0,1):
        for group in range(4):
            for _ in range(3):
                for mix,f in enumerate(paired(k)):
                    obs[f'{k}-{mix}'].append((f'train{k}-{group}',f))
    bank=tuple(fit_attractor(name,rows,min_groups=3) for name,rows in obs.items())
    baseline={a.name:scalar(a.field) for a in bank}; base_max_pair_diff=max(float(np.max(np.abs(baseline[f'{k}-0']-baseline[f'{k}-1']))) for k in (0,1))
    results=dict(correct=0,total=0,scalar_unique_correct=0,scalar_tie_contains_true=0,scalar_total=0,geometry_tie_no_mixture=0,no_mixture_total=0)
    for kind in (0,1):
        for group in range(8):
            for _ in range(2):
                for mix,q in enumerate(paired(kind,mask=True)):
                    label=f'{kind}-{mix}'; rank=rank_attractors(q,bank);best=rank[0]; runner=rank[1]
                    results['correct']+=int(best[0]==label and runner[2]-best[2]>1e-9);results['total']+=1
                    sq=scalar(q); scores={a.name:float(np.square(sq[q.known]-baseline[a.name][q.known]).mean()) for a in bank};m=min(scores.values());wins=[k for k,v in scores.items() if abs(v-m)<1e-12]
                    results['scalar_unique_correct']+=int(wins==[label]);results['scalar_tie_contains_true']+=int(label in wins and len(wins)>1);results['scalar_total']+=1
        for _ in range(4):
            for mix,q in enumerate(paired(kind,mask=True,remove_mixture=True)):
                rank=rank_attractors(q,bank);results['geometry_tie_no_mixture']+=int(abs(rank[1][2]-rank[0][2])<1e-12);results['no_mixture_total']+=1
    return {'seed':seed,'max_scalar_pair_prototype_delta':base_max_pair_diff,**results}


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path);a=p.parse_args();rows=[run(s)for s in(4057,4813,5021,5023,5029,5039,5051,5059)]
    keys=('correct','total','scalar_unique_correct','scalar_tie_contains_true','scalar_total','geometry_tie_no_mixture','no_mixture_total');r={'scope':'constructed held-group identifiability, same scalar p by design; candidate geometry only, not a native organism',**{k:sum(v[k]for v in rows) for k in keys},'rows':rows};s=json.dumps(r,sort_keys=True,indent=2)+'\n';print(s,end='')
    if a.out:a.out.write_text(s)
if __name__=='__main__':main()
