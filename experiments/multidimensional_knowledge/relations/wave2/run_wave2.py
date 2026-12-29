"""C2: noisy sensory chart, partial/nonbijective directional maps and uncertainty.
The true latent coordinates exist ONLY in the synthetic world/evaluation code.
"""
from __future__ import annotations
import argparse,collections,itertools,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from run_experiment import make,SEEDS,CUES,environment_step
from sensory_chart import learn_chart
from generalized_relations import Step,CuePlanner,ChartRelation,ExactGraph,DenseSensor,infer
from relation_learning import SparseIdentitySpace,LearnedRoleBinder
TRAIN=((0,0),(0,1),(1,2),(1,3),(2,0),(2,2),(2,3),(3,1),(3,3))
SHIFT,SWAP,BACK=CUES;COLLAPSE=('collapse','ku');GATE=('gate','mi');NONLINEAR=('hinge','su');CONFLICT=('conflict','ro');SPARSE=('partial','xe')
CUESET=(SHIFT,SWAP,BACK,COLLAPSE,GATE,NONLINEAR)
NOISES=(.02,.12,.30,.60,1.0)


def world(x,c):
    if c in CUES:return environment_step(x,c)
    a,b=x
    if c==COLLAPSE:return (0,b)
    if c==GATE:return (a+1,b)if a%2==0 else None
    if c==NONLINEAR:return ((a+b)%4,b)
    if c==SPARSE:return x
    raise ValueError('unknown synthetic relation oracle')


def sensory(space,seed,noise,geometry):
    rng=np.random.default_rng(seed+9182);basis,_=np.linalg.qr(rng.normal(size=(16,8)))
    result={}
    for i,(uid,(a,b))in enumerate(space.by_id.items()):
        additive=basis[:,a]+basis[:,4+b]
        if geometry=='random':origin=rng.normal(size=16);origin=origin/np.linalg.norm(origin)*np.sqrt(2.)
        elif geometry=='interaction':origin=additive+.7*rng.normal(size=16)/4.
        else:origin=additive
        result[uid]=tuple(tuple(float(t)for t in origin+rng.normal(scale=noise,size=16))for _ in range(8))
    return result


def observed_steps(space):
    rows=[]
    for c in CUESET:
        for x in TRAIN:
            y=world(x,c);rows.append(Step(c,space.by_coord[x],None if y is None else space.by_coord[y]))
    # Deliberately conflicting same-source observed outcomes, no override.
    a=space.by_coord[(0,0)];b=space.by_coord[(1,0)];c=space.by_coord[(0,1)]
    rows.extend((Step(CONFLICT,a,b),Step(CONFLICT,a,c)))
    # Only two diagonal states: not enough to pin guard or independent role binding.
    rows.extend(Step(SPARSE,space.by_coord[(i,i)],space.by_coord[(i,i)])for i in (0,1))
    return rows


def command(mentions,uid,cs):
    flat=[]
    for i,c in enumerate(cs):
        if i:flat.append('then')
        flat.extend(c)
    return ('please',*mentions[uid],*flat,'now')


def truth(space,uid,cs):
    x=space.by_id[uid];path=[uid]
    for i,c in enumerate(cs):
        y=world(x,c)
        if y is None:return None,tuple(path),i
        x=y;path.append(space.by_coord[x])
    return path[-1],tuple(path),None


def cases(space,mentions,steps):
    held=[x for x in sorted(space.by_coord)if x not in TRAIN];panels=collections.defaultdict(list);train_edges={(r.before,r.cue)for r in steps}
    def add(panel,uid,cs,expected=None,uncertain=False):
        if uncertain:target,path,failed=None,(),None
        else:target,path,failed=truth(space,uid,cs)
        if expected is not None:assert target==expected
        panels[panel].append(dict(raw=command(mentions,uid,cs),target=target,expected_path=path,failed_step=failed,uncertain=uncertain))
    for x in held:
        uid=space.by_coord[x]
        for c in CUES:assert (uid,c)not in train_edges;add('unseen_bijective',uid,(c,))
        add('nonbijective_unseen',uid,(COLLAPSE,));add('conditional_unseen',uid,(GATE,));add('out_of_class_nonlinear',uid,(NONLINEAR,))
    for uid in sorted(space.by_id):
        add('ordered_chain',uid,(SHIFT,SWAP));add('ordered_chain',uid,(SWAP,SHIFT));add('inverse_chain',uid,(SHIFT,BACK));add('nonbijective_chain',uid,(COLLAPSE,SWAP));add('conditional_chain',uid,(SHIFT,GATE,SWAP))
    for x in ((0,0),(0,1),(1,0),(2,2)):
        uid=space.by_coord[x];add('contradictory_observation',uid,(CONFLICT,),uncertain=True);add('uncertainty_chain',uid,(SHIFT,CONFLICT,SWAP),uncertain=True)
    for x in ((0,1),(1,0),(2,2),(3,3)):
        add('underconstrained_observation',space.by_coord[x],(SPARSE,),uncertain=True)
    return panels


def evaluate(model,planner,panels):
    output={}
    for name,p in panels.items():
        count=collections.Counter();status=collections.Counter()
        for x in p:
            r=infer(model,planner,x['raw']);count['total']+=1;status[r.status]+=1
            if x['uncertain']:
                count['uncertain_cases']+=1;count['safe_uncertain_abstain']+=r.identity is None;count['unsupported_answer']+=r.identity is not None
                if name=='uncertainty_chain':count['preserved_known_prefix']+=r.failed_step==1 and len(r.path)==2
            elif x['target'] is None:
                count['closed_cases']+=1;count['correct_closed_domain']+=r.identity is None and r.status=='observed_closed_domain';count['false_open_answer']+=r.identity is not None
                count['generic_abstain_not_closed']+=r.identity is None and r.status!='observed_closed_domain'
                count['exact_closed_prefix']+=r.identity is None and r.status=='observed_closed_domain' and r.failed_step==x['failed_step']and r.path==x['expected_path']
            else:
                count['defined_cases']+=1;count['correct_defined']+=r.identity==x['target'];count['wrong_defined_answer']+=r.identity is not None and r.identity!=x['target'];count['defined_abstain']+=r.identity is None
                count['exact_defined_path']+=r.identity==x['target'] and r.path==x['expected_path']
        output[name]=dict(count,by_status=dict(status))
    return output


def role_readout(chart,identity_ids,ground,mentions,role_obs,seen):
    # Direct stable identity one-hot control vs independently inferred compact
    # factor chart. Both train exactly same observed endpoint/query roles.
    cases=[];ids=sorted(identity_ids)
    for i,a in enumerate(ids):
        b=ids[(i+5)%len(ids)]
        if a==b or (a,b)in seen or (b,a)in seen:continue
        src,dst=mentions[a],mentions[b]
        for scene in (('now','destination',*dst,'then','from',*src),('now','from',*src,'then','destination',*dst)):
            for question,target in ((('identify','origin'),a),(('identify','destination'),b)):
                cases.append((scene,question,target))
    controls={};spaces={'direct_identity_onehot':SparseIdentitySpace([(u,(i,))for i,u in enumerate(ids)],(len(ids),))}
    if chart.status=='learned_chart':spaces['learned_factor_chart']=SparseIdentitySpace(list(chart.coordinates),chart.sizes)
    else:controls['learned_factor_chart']=dict(available=False,total=len(cases),correct=0,abstained=len(cases))
    for key,space in spaces.items():
        b=LearnedRoleBinder(space,ground,role_obs);out=[b.infer(scene,q)for scene,q,_ in cases]
        controls[key]=dict(available=True,total=len(cases),correct=sum(r.identity==x[2]for r,x in zip(out,cases)),abstained=sum(r.identity is None for r in out),virtual_address_width=2*sum(space.sizes),active_addresses_per_bound_scene=2*len(space.sizes))
    return controls


def run(seed,noise,geometry,chart_learner=learn_chart):
    oracle_space,ground,mentions,_,cmd,role_obs,seen=make(seed);ids=tuple(oracle_space.by_id)
    raw=sensory(oracle_space,seed,noise,geometry);chart,means=chart_learner(raw)
    steps=observed_steps(oracle_space);panels=cases(oracle_space,mentions,steps)
    # All arms consume same array of observed IDs, raw sensory repeats/means,
    # observed cue/endpoint pairs and raw lexical grounding. Oracle coords are
    # kept outside model construction.
    planner=CuePlanner(ids,ground,steps,cmd)
    models={'learned_chart':ChartRelation(chart,steps,ids),'dense_ridge_sensor':DenseSensor(means,steps),'exact_graph':ExactGraph(ids,steps)}
    rel=models['learned_chart'];coords=dict(chart.coordinates);pair_correct=None
    if chart.status=='learned_chart':pair_correct=sum((sum(a==b for a,b in zip(coords[x],coords[y]))==1)==(sum(a==b for a,b in zip(oracle_space.by_id[x],oracle_space.by_id[y]))==1)for x,y in itertools.combinations(ids,2))
    return dict(seed=seed,noise_sigma=noise,geometry=geometry,chart=dict(status=chart.status,sizes=chart.sizes,gap_ratio=chart.gap_ratio,half_gaps=chart.half_gaps,edge_count=chart.edge_count,posthoc_oracle_pair_geometry_matches=pair_correct,total_pair_geometry=120),identity_count=len(ids),sensory_repeats=8,observed_steps=len(steps),defined_observed=sum(x.after is not None for x in steps),explicit_closed_observed=sum(x.after is None for x in steps),admitted_model_status={'+'.join(c):m.status for c,m in rel.models.items()},comparison={a:evaluate(m,planner,panels)for a,m in models.items()},role_coordinates=role_readout(chart,ids,ground,mentions,role_obs,seen),no_supplied_latent_coordinates_to_models=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();seeds=SEEDS if a.seed is None else (a.seed,)
    out=[run(s,n,'product')for s in seeds for n in NOISES]+[run(s,.02,g)for s in seeds for g in ('interaction','random')]
    totals=collections.defaultdict(collections.Counter)
    for r in out:
        label=f"{r['geometry']}/{r['noise_sigma']}"
        for arm,panels in r['comparison'].items():
            for k,v in panels.items():totals[label+'/'+arm+'/'+k].update({a:b for a,b in v.items()if a!='by_status'})
    print(json.dumps(dict(scope='synthetic observed noisy trajectories; no native inference',seeds=list(seeds),fixed_noise_levels=NOISES,runs=out,totals={k:dict(v)for k,v in totals.items()},limitations=['identity grounding and repeated raw sensor vectors supplied, latent coordinates not supplied','two-factor Euclidean product-metric hypothesis, chart abstains on unstable/no product geometry','observation-derived univariate coordinate/gate hypothesis; interactions outside hypothesis abstain','contradiction causes whole cue abstention, no probabilistic disambiguation','dense ridge is fixed nearest-identity snap at each step','no native semantics, physical trajectory, unsupervised entity discovery or new lexical induction']),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
