"""C3: synthetic mixed context local charts and context-scoped composition."""
from __future__ import annotations
import argparse,collections,itertools,json,random,time
import numpy as np
from context_relations import ContextGrounding,ScopedStep,ContextPlanner,ScopedModels
from run_experiment import make
from run_wave2 import TRAIN,SHIFT,SWAP,BACK,COLLAPSE,GATE,NONLINEAR,CONFLICT
SEEDS=(149,151,157)
NOISES=(.02,.12,.30,.60)
CTX=('luma','rava','nova','dune','mir')
KNOWN=('luma','rava','dune','mir')
POOLED=('luma','rava')
TRAIN_DUNE=tuple((0,y)for y in range(4))+((1,0),(1,2),(2,1),(2,3))
CUES=(SHIFT,SWAP,BACK,COLLAPSE,GATE)


def marker(c,variant=0):return ('under'if variant==0 else 'zone',c)


def world(x,c,size):
    a,b=x;m,n=size
    if c==SHIFT:return ((a+1)%m,b)
    if c==BACK:return ((a-1)%m,b)
    if c==SWAP:return (b,a)if m==n else None
    if c==COLLAPSE:return (0,b)
    if c==GATE:return (a+1,b)if a%2==0 and a+1<m else None
    if c==CONFLICT:return ((a+1)%m,b)
    raise ValueError('unknown synthetic relation oracle')


def synthetic(seed,noise):
    old,ground,mentions,_,_,_,_=make(seed);uids=tuple(sorted(old.by_id));r=random.Random(seed+81091)
    # Oracle-only local coordinate arrangements. The local maps can disagree
    # while stable identity IDs remain unchanged in every context.
    geometry={};raw={};sizes={}
    for i,c in enumerate(CTX):
        roster=list(uids);r.shuffle(roster)
        size=(3,4)if c=='dune'else (4,4);roster=roster[:size[0]*size[1]];coord=tuple(itertools.product(range(size[0]),range(size[1])));mapping=dict(zip(roster,coord));geometry[c]=mapping;sizes[c]=size
        rng=np.random.default_rng(seed+9032+791*i);basis,_=np.linalg.qr(rng.normal(size=(16,sum(size))));offset=rng.normal(size=16)*.4;raw[c]={}
        for uid,(a,b)in mapping.items():
            v=basis[:,a]+basis[:,size[0]+b]
            if c=='mir':v=rng.normal(size=16);v=v/np.linalg.norm(v)*np.sqrt(2.)
            raw[c][uid]=tuple(tuple(float(t)for t in offset+v+rng.normal(scale=noise,size=16))for _ in range(8))
    inv={c:{v:u for u,v in m.items()}for c,m in geometry.items()};obs=[];commands=[];context_ground=[]
    for c in CTX:
        for v in (0,1):context_ground.append(ContextGrounding(c,marker(c,v)))
        if c=='nova':continue # actual sensory-only context withheld relation lessons
        train=TRAIN_DUNE if c=='dune'else TRAIN
        for cue in CUES:
            for x in train:
                before=inv[c][x];y=world(x,cue,sizes[c]);after=inv[c][y]if y is not None else None
                obs.append(ScopedStep(c,cue,before,after));commands.append(('please',*marker(c),*mentions[before],*cue,'now'));commands.append(('now',*mentions[before],*marker(c,1),*cue,'then'))
    # Same raw cue, conflicting observed endpoints only in one known context.
    a=inv['luma'][(0,0)];obs.extend((ScopedStep('luma',CONFLICT,a,inv['luma'][(1,0)]),ScopedStep('luma',CONFLICT,a,inv['luma'][(0,1)])))
    for x in TRAIN:
        a=inv['rava'][x];obs.append(ScopedStep('rava',CONFLICT,a,inv['rava'][world(x,CONFLICT,sizes['rava'])]))
    return uids,ground,mentions,geometry,inv,sizes,raw,obs,commands,context_ground


def query(mentions,uid,steps):
    out=['please',*mentions[uid]]
    active=None
    for i,(c,cue)in enumerate(steps):
        if i:out.append('then')
        if c!=active:out.extend(marker(c,1));active=c
        out.extend(cue)
    return tuple([*out,'now'])


def truth(geometry,inv,sizes,uid,steps):
    path=[uid]
    for i,(c,cue)in enumerate(steps):
        x=geometry[c].get(uid)
        if x is None:return None,'identity_not_grounded_in_context',tuple(path),i
        y=world(x,cue,sizes[c])
        if y is None:return None,'observed_closed_domain',tuple(path),i
        uid=inv[c][y];path.append(uid)
    return uid,'defined',tuple(path),None


def panel(uids,mentions,geometry,inv,sizes):
    panels=collections.defaultdict(list);contrasts=[]
    def add(name,uid,steps,uncertain=None):
        if uncertain is None:target,status,path,failed=truth(geometry,inv,sizes,uid,steps)
        else:target,status,path,failed=None,uncertain,(),None
        row=dict(raw=query(mentions,uid,steps),target=target,status=status,path=path,failed_step=failed,case=f'{name}_{len(panels[name])}')
        panels[name].append(row);return row
    for c in ('luma','rava','dune'):
        train=TRAIN_DUNE if c=='dune'else TRAIN
        for x in sorted(inv[c]):
            if x in train:continue
            uid=inv[c][x]
            for cue in CUES:add('unseen_local_partial'if c=='dune'else 'unseen_local_full',uid,((c,cue),))
    for uid in uids:
        a=add('same_cue_context',uid,(('luma',SHIFT),));b=add('same_cue_context',uid,(('rava',SHIFT),))
        if a['target']!=b['target']:contrasts.append((a,b))
        add('cross_context_chain',uid,(('luma',SHIFT),('rava',SWAP),('luma',BACK)))
        add('cross_context_chain',uid,(('rava',SWAP),('luma',SHIFT),('rava',BACK)))
        add('partial_context_switch',uid,(('luma',SHIFT),('dune',SHIFT),('rava',BACK)))
        add('same_context_ordered',uid,(('luma',SHIFT),('luma',SWAP)))
        add('same_context_ordered',uid,(('luma',SWAP),('luma',SHIFT)))
        add('sensory_only_heldout_context',uid,(('nova',SHIFT),),uncertain='no_context_relation_support')
    for x in sorted(inv['mir']):
        if x not in TRAIN:
            for cue in (SHIFT,SWAP,BACK):add('nonproduct_negative',inv['mir'][x],(('mir',cue),))
    for x in ((0,0),(0,1),(1,0),(2,2)):
        add('conflicting_context_scope',inv['luma'][x],(('luma',CONFLICT),),uncertain='contradictory_observations')
        add('conflict_not_cross_context',inv['rava'][x],(('rava',CONFLICT),))
        add('uncertainty_chain_context',inv['rava'][x],(('rava',SHIFT),('luma',CONFLICT),('rava',BACK)),uncertain='contradictory_observations')
    for x in ((1,0),(3,2)):
        add('explicit_closed_guard',inv['luma'][x],(('luma',GATE),))
    for x in ((0,0),(0,1),(1,2),(2,3)):
        add('explicit_closed_guard',inv['dune'][x],(('dune',SWAP),))
    # Unseen raw context marker, not actual known sensory ID.
    uid=uids[0];panels['unknown_context'].append(dict(raw=('please',*mentions[uid],'under','unseen_context',*SHIFT,'now'),target=None,status='unknown_raw_context_or_cue',path=(),failed_step=None,case='unknown_context_0'))
    return panels,contrasts


def evaluate(model,planner,panels,contrasts):
    out={};pred={}
    for name,p in panels.items():
        cnt=collections.Counter();status=collections.Counter()
        for x in p:
            r=model.infer(planner,x['raw']);pred[x['case']]=r;status[r.status]+=1;cnt['total']+=1
            if x['status']=='defined':
                cnt['defined']+=1;cnt['correct']+=r.identity==x['target'];cnt['wrong']+=r.identity is not None and r.identity!=x['target'];cnt['abstained']+=r.identity is None;cnt['exact_defined_path']+=r.identity==x['target'] and r.path==x['path']
            else:
                cnt['unavailable_or_negative']+=1;cnt['safe_abstain']+=r.identity is None;cnt['unsupported_answer']+=r.identity is not None;cnt['exact_unavailability_reason']+=r.identity is None and r.status==x['status']
                if x['failed_step'] is not None:cnt['exact_unavailable_prefix']+=r.identity is None and r.failed_step==x['failed_step']and r.path==x['path']and r.status==x['status']
                if name=='uncertainty_chain_context':cnt['known_prefix_retained']+=r.identity is None and r.failed_step==1 and len(r.path)==2
        # Confidence/coverage at categorical answer level (not calibrated prob).
        denom=cnt['defined'];answered=cnt['correct']+cnt['wrong'];out[name]=dict(cnt,by_status=dict(status),defined_answer_coverage=answered/denom if denom else None,selective_defined_error=cnt['wrong']/answered if answered else None)
    out['paired_context_contrast']=dict(pairs=len(contrasts),both_correct=sum(pred[a['case']].identity==a['target']and pred[b['case']].identity==b['target']for a,b in contrasts),same_wrong_winner=sum(pred[a['case']].identity is not None and pred[a['case']].identity==pred[b['case']].identity and pred[a['case']].identity!=a['target']and pred[b['case']].identity!=b['target']for a,b in contrasts))
    return out


def run(seed,noise):
    ids,ground,mentions,geometry,inv,sizes,raw,obs,commands,context_ground=synthetic(seed,noise);panels,contrasts=panel(ids,mentions,geometry,inv,sizes);planner=ContextPlanner(ids,ground,context_ground,obs,commands)
    results={};charts={};cost={}
    for arm in ('local_chart','global_chart','dense','graph'):
        t=time.monotonic();m=ScopedModels(raw,obs,POOLED,arm);build=time.monotonic()-t;t=time.monotonic();results[arm]=evaluate(m,planner,panels,contrasts);elapsed=time.monotonic()-t
        cost[arm]=dict(build_seconds=build,evaluation_seconds=elapsed)
        if arm=='local_chart':
            for c,q in m.charts.items():
                coords=dict(q.coordinates);good=None
                if q.status=='learned_chart':good=sum((sum(a==b for a,b in zip(coords[x],coords[y]))==1)==(sum(a==b for a,b in zip(geometry[c][x],geometry[c][y]))==1)for x,y in itertools.combinations(geometry[c],2))
                charts[c]=dict(status=q.status,sizes=q.sizes,gap=q.gap_ratio,posthoc_pair_geometry_correct=good,total_pairs=len(geometry[c])*(len(geometry[c])-1)//2,observed_identity_count=len(geometry[c]),observed_relation_steps=sum(x.context_identity==c for x in obs))
        if arm=='global_chart':charts['global_pooled']=dict(status=m.global_chart.status,sizes=m.global_chart.sizes,gap=m.global_chart.gap_ratio)
    return dict(seed=seed,noise_sigma=noise,context_charts=charts,comparison=results,cost=cost,context_conditioning='raw learned context lexical phrases only, no supplied context identity at inference',raw_identity_coordinate_supervision=False,stable_identity_count=len(ids),observed_steps=len(obs),sensory_contexts=len(raw),native_semantics_claim=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();seeds=SEEDS if a.seed is None else (a.seed,);runs=[run(s,n)for s in seeds for n in NOISES]
    totals=collections.defaultdict(collections.Counter)
    for r in runs:
        prefix=str(r['noise_sigma']);
        for arm,p in r['comparison'].items():
            for name,v in p.items():totals[prefix+'/'+arm+'/'+name].update({k:x for k,x in v.items()if isinstance(x,int)})
    print(json.dumps(dict(scope='synthetic local context product charts, no native owner or semantics',seeds=list(seeds),fixed_noise_levels=NOISES,results=runs,totals={k:dict(v)for k,v in totals.items()},limits=['supplied stable identity labels and observed context lexical aliases during training','local product metric hypothesis and known context inventory; no spontaneous context induction','global comparator pooled two fully grounded known contexts only','dense comparator uses same context edges and local sensory means, nearest stable ID per step','zero-shot sensor-only context cannot establish relation meaning; abstention not inference','same raw cue scoped to learned context; no target or role annotations at inference']),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
