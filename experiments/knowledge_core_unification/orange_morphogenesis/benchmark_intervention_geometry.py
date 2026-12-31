"""M20 controlled artificial sensor world + real GPT2 BPE intervention phrases.
No target class enters fit; oracle axes are only used by the evaluator. Equal
information flat regression uses exactly the same fit/cal observations.
"""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from .intervention_geometry import Observation,fit
from .benchmark_scope_operator import Native,ASSETS

PHRASES=(('raise', 'lift', 'lower', 'push down'),('open','unseal','close','shut tight'),
         ('warm','heat up','cool','chill'),('brighten','light up','dim','darken'),
         ('stretch','extend','shorten','contract'),('rotate right','turn clockwise','rotate left','turn counterclockwise'))
UNKNOWN=('inspect','watch closely','walk away','say hello','do nothing','touch lightly')


def run(seed,width,n,noise):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)}
    assert len(specs)==24
    unknown=[tuple(n.ids(w)) for w in UNKNOWN];assert not set(unknown)&set(specs)
    ambiguous=tuple(n.ids('adjust'));assert ambiguous not in specs and ambiguous not in unknown
    counter=0
    def generate(key,d):
        nonlocal counter
        counter+=1;before=rng.normal(0,.3,width);eps=rng.normal(0,noise/np.sqrt(width),width)
        return Observation(f'{seed}:{width}:{counter}',key,tuple(map(float,before)),tuple(map(float,before+d+eps)))
    fr=[];cr=[]
    for key,(i,s,m) in specs.items():
        fr.extend(generate(key,s*m*basis[i]) for _ in range(4))
        cr.extend(generate(key,s*m*basis[i]) for _ in range(3))
    fr.extend(generate(ambiguous,basis[j%2]) for j in range(4));cr.extend(generate(ambiguous,basis[j%2]) for j in range(3))
    # A null intervention and a correlated mixed transition have no lexical support.
    fr.extend(generate(unknown[j],np.zeros(width) if j==0 else .7*(basis[0]+basis[1])) for j in (0,1) for _ in range(4))
    # Withhold the mixed phrase from CAL: the direction can appear in raw data,
    # yet no phrase should become available without independent validation.
    cr.extend(generate(unknown[0],np.zeros(width)) for _ in range(3))
    rng.shuffle(fr);rng.shuffle(cr);model=fit(fr,cr);pin=model.digest()
    # Equal-information direct lexical means with the SAME qualification. This
    # deliberately prevents a favorable comparison from mere conservative gating.
    grouped=defaultdict(list)
    for r in fr:grouped[r.key].append(r.delta())
    flat={r[0]:np.mean(grouped[r[0]],axis=0) for r in model.rows}
    def target(keys):return sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in keys),np.zeros(width))
    keys=list(specs);sets=[(k,) for k in keys]
    sets += [tuple(keys[int(i)] for i in rng.choice(len(keys),size=j,replace=False)) for j in (2,3,4) for _ in range(64)]
    errors=[];flat_errors=[];exact=0;refused=0
    for ks in sets:
        true=target(ks);p=model.predict(ks,expected_digest=pin)
        if p.status!='candidate':refused+=1;continue
        error=float(np.linalg.norm(np.asarray(p.vector)-true));errors.append(error)
        flat_errors.append(float(np.linalg.norm(sum((flat[k] for k in ks),np.zeros(width))-true)))
        exact+=int(error<=.15)
    negatives=[(k,) for k in unknown+[ambiguous]]+[(keys[j],unknown[j%len(unknown)]) for j in range(24)]
    false=sum(model.predict(ks,expected_digest=pin).status=='candidate' for ks in negatives)
    # Model replacement with same cue after current observation correction. All
    # source groups for one lexical phrase changed coherently; axes re-discover.
    corrected_key=keys[0];j,s,m=specs[corrected_key];newvec=-s*m*basis[j]
    def correct(rows):return [generate(r.key,newvec) if r.key==corrected_key else r for r in rows]
    changed=fit(correct(fr),correct(cr));cp=changed.digest()
    corrected=changed.predict((corrected_key,),expected_digest=cp)
    protected_errors=[]
    for k in keys[1:]:
        a=model.predict((k,),expected_digest=pin);b=changed.predict((k,),expected_digest=cp)
        if a.vector is not None and b.vector is not None:protected_errors.append(float(np.linalg.norm(np.asarray(a.vector)-b.vector)))
    assert n.initial==n.pins()
    dense_values=len(flat)*width;axis_values=len(model.axes)*width+3*len(model.rows)
    return dict(seed=seed,width=width,noise=noise,fit=len(fr),cal=len(cr),discovered_axes=len(model.axes),
        known_aliases=len(model.rows),held_count=len(sets),correct_within_015=exact,refused=refused,
        chart_median_error=float(np.median(errors)) if errors else None,flat_median_error=float(np.median(flat_errors)) if flat_errors else None,
        false_ood=false,ood=len(negatives),dense_numeric_values=dense_values,chart_numeric_values=axis_values,
        source_inventory=len(model.source_pins),correction_error=None if corrected.vector is None else float(np.linalg.norm(np.asarray(corrected.vector)-newvec)),
        protected_count=len(protected_errors),protected_max_drift=max(protected_errors,default=None),
        obsolete_generation_refusal=changed.predict((corrected_key,),expected_digest=pin).status=='foreign_generation', encoder_pins=n.pins())

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    results=[]
    for seed in (20101,20107,20113):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.03,.12,.30):
                r=run(seed,width,n,noise);results.append(r);print({k:v for k,v in r.items() if k!='encoder_pins'},flush=True)
    a.out.write_text(json.dumps(dict(scope='controlled artificial sensor interventions, real BPE phrase IDs, detached numeric candidate geometry',assets=ASSETS,panels=results),indent=2,sort_keys=True)+'\n')
