"""Deterministic synthetic trajectory/role experiment (no native semantics)."""
from __future__ import annotations
import argparse,collections,hashlib,itertools,json,random
from relation_learning import SparseIdentitySpace,Grounding,Transition,RoleObservation,LearnedRelations,LearnedRoleBinder

SEEDS=(101,107,113)
TRAIN_COORDS=((0,0),(0,1),(1,2),(1,3),(2,0),(2,2),(3,1),(3,3))
CUES=(('dax',),('turn','az'),('back','ri'))
NAMES=('cedar','flint','iris','maple','nova','opal','pine','quill','reed','sable','tulip','umber','vireo','willow','echo','echo')
# Actual synthetic environment (labels/outputs solely generated here, not inference).
def environment_step(coord,cue):
    x,y=coord
    if cue==CUES[0]:return ((x+1)%4,y)
    if cue==CUES[1]:return (y,x)
    if cue==CUES[2]:return ((x-1)%4,y)
    raise ValueError('unknown simulated environmental action')


def make(seed):
    r=random.Random(seed);coords=list(itertools.product(range(4),repeat=2));names=list(range(16));r.shuffle(names)
    inv=[];ground=[];mentions={}
    for k,coord in enumerate(coords):
        n=names[k];uid='id-'+hashlib.sha256(f'{seed}:{n}:synthetic-observed-address'.encode()).hexdigest()[:10];alias=NAMES[n];tag=('amber'if n==14 else 'violet'if n==15 else 'grounded')
        inv.append((uid,coord));ground.append(Grounding(uid,alias,(tag,)))
        mentions[uid]=(alias,tag) if alias=='echo' else (alias,)
    space=SparseIdentitySpace(inv,(4,4));obs=[];cmd=[]
    for cue in CUES:
        for x in TRAIN_COORDS:
            a=space.by_coord[x];b=space.by_coord[environment_step(x,cue)];obs.append(Transition(cue,a,b));cmd.append(('please',*mentions[a],*cue,'now'));cmd.append(('apply',*cue,'to',*mentions[a],'then'))
    # Separate actual observed role scenes: endpoint roles are known only in these
    # supplied training observations. Templates alternate surface mention order.
    role_obs=[];seen=set();train_uids=[space.by_coord[x]for x in TRAIN_COORDS]
    # Ensure both homonym identities can be grounded in role training; not every
    # relation transition must be observed to ground an entity's alias.
    homonym=[g.identity for g in ground if g.alias=='echo'];train_uids=list(dict.fromkeys(train_uids+homonym))
    for i,a in enumerate(train_uids):
        b=train_uids[(i+1)%len(train_uids)];seen.add((a,b))
        src,dst=mentions[a],mentions[b]
        scenes=(('from',*src,'then','to',*dst),('to',*dst,'then','from',*src),('origin',*src,'now','destination',*dst),('destination',*dst,'now','origin',*src))
        for scene in scenes:
            for q,ans in ((('which','origin'),a),(('which','destination'),b),(('identify','from'),a),(('identify','to'),b)):
                role_obs.append(RoleObservation(scene,q,a,b,ans))
    return space,ground,mentions,obs,cmd,role_obs,seen


def summarize(model,cases,modes,call):
    out={}
    for mode in modes:
        count=collections.Counter();details=[]
        for inp,expected,label in cases:
            res=call(model,inp,mode);correct=res.identity==expected if expected is not None else res.identity is None
            count['total']+=1;count['correct']+=correct;count['abstained']+=res.identity is None;count['wrong_answer']+=res.identity is not None and res.identity!=expected
            details.append(dict(case=label,expected_available=expected is not None,correct=correct,status=res.status))
        out[mode]=dict(count,rows=details)
    return out


def oracle_chain(space,start,cues):
    x=space.by_id[start]
    for cue in cues:x=environment_step(x,cue)
    return space.by_coord[x]


def run(seed):
    space,ground,mention,obs,cmd,roleobs,seen=make(seed)
    rel=LearnedRelations(space,ground,obs,cmd);role=LearnedRoleBinder(space,ground,roleobs)
    # Matched negative control: same observed endpoint IDs and cue records,
    # random permutation of supplied observed coordinate geometry only.
    shuffled=list(space.by_coord);random.Random(seed+100003).shuffle(shuffled)
    sham_space=SparseIdentitySpace(list(zip(space.by_id,shuffled)),space.sizes)
    sham=LearnedRelations(sham_space,ground,obs,cmd)
    assert all(v is not None for v in rel.models.values());assert all(rel.models[r.cue].apply(space.by_id[r.start])==space.by_id[r.end]for r in obs)
    # Fixed disjoint source × cue transitions; surface form differs from both train command forms.
    held=[x for x in sorted(space.by_coord)if x not in TRAIN_COORDS]
    single=[];inverse=[];noncommute=[];roles=[];abstain=[]
    for x in held:
        uid=space.by_coord[x]
        for c in CUES:single.append((('now',*mention[uid],'apply',*c),oracle_chain(space,uid,(c,)),f'unseen_transition_{len(single)}'))
    for uid in sorted(space.by_id):
        for cs in ((CUES[0],CUES[2]),(CUES[2],CUES[0])):
            inverse.append((('please',*mention[uid],*cs[0],'then',*cs[1],'now'),uid,f'inverse_{len(inverse)}'))
        # Distinct chain order, same bag, both native directional maps composed in inference.
        for cs in ((CUES[0],CUES[1]),(CUES[1],CUES[0])):
            noncommute.append((('please',*mention[uid],*cs[0],'then',*cs[1],'now'),oracle_chain(space,uid,cs),f'order_{len(noncommute)}'))
    assert all(noncommute[i][1]!=noncommute[i+1][1]for i in range(0,len(noncommute),2))
    # Withhold entire templates (source marker mixture, reversed query form) and
    # source×destination combinations, not just exact text duplicates.
    all_ids=sorted(space.by_id);pairs=[]
    for i,a in enumerate(all_ids):
        b=all_ids[(i+5)%len(all_ids)]
        if a!=b and (a,b) not in seen and (b,a)not in seen:pairs.append((a,b))
    for a,b in pairs:
        src,dst=mention[a],mention[b]
        for scene in (('now','destination',*dst,'then','from',*src),('now','to',*dst,'then','origin',*src),('now','from',*src,'then','destination',*dst),('now','origin',*src,'then','to',*dst)):
            for q,expected in ((('identify','origin'),a),(('identify','destination'),b),(('which','from'),a),(('which','to'),b)):
                assert not any(o.scene==scene and o.question==q for o in roleobs)
                roles.append(((scene,q),expected,f'heldout_role_{len(roles)}'))
    # Deliberate unknown cues and unresolved/contradictory lexical grounding.
    uid=all_ids[0];abstain.extend([
        (('please','unseen_identity','dax','now'),None,'unknown_name'),
        (('please',*mention[uid],'never_seen_action','now'),None,'unknown_action'),
        (('please','echo','dax','now'),None,'unresolved_homonym'),
        (('please','amber','echo','violet','dax','now'),None,'conflicting_homonym_context'),
        (('please',*mention[uid],'turn','now'),None,'partial_relation_cue'),
    ])
    homonym=[]
    for g in ground:
        if g.alias=='echo':
            for c in CUES:homonym.append((('please',*mention[g.identity],*c,'now'),oracle_chain(space,g.identity,(c,)),f'grounded_homonym_{len(homonym)}'))
    query_abstain=[((('from',*mention[all_ids[0]],'then','to',*mention[all_ids[1]]),('which','origin','destination')),None,'conflicting_query'),((('from','echo','then','to',*mention[all_ids[1]]),('which','origin')),None,'unknown_homonym')]
    action=lambda m,x,mode:m.infer(x,mode=mode)
    rcall=lambda m,x,mode:m.infer(*x,mode=mode)
    return dict(seed=seed,identity_count=len(space.by_id),sparse_coordinate_width=sum(space.sizes),active_per_identity=len(space.sizes),observed_transition_count=len(obs),learned_map_count=sum(x is not None for x in rel.models.values()),shuffled_geometry_learned_maps=sum(x is not None for x in sham.models.values()),observed_role_records=len(roleobs),heldout_transition_sources=len(held),heldout_role_pairs=len(pairs),
        learned_directional_maps={'+'.join(k):{'choices':v.choices,'support':v.support}for k,v in rel.models.items()},
        controls=dict(single_unseen=summarize(rel,single,('ordered','bag','exact'),action),inverse_chain=summarize(rel,inverse,('ordered','bag','exact'),action),noncommutative_chain=summarize(rel,noncommute,('ordered','bag','exact'),action),role_paraphrase=summarize(role,roles,('learned','position','exact'),rcall),grounded_homonym=summarize(rel,homonym,('ordered','bag','exact'),action),shuffled_geometry_single=summarize(sham,single,('ordered',),action),shuffled_geometry_chain=summarize(sham,noncommute,('ordered',),action),unknown_actions=summarize(rel,abstain,('ordered','bag','exact'),action),unknown_roles=summarize(role,query_abstain,('learned','position','exact'),rcall)),
        no_true_role_or_operator_ids_at_inference=True,synthetic_sensor_coordinates_supplied=True,native_semantics_claim=False,actual_native_physical_trajectory=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();results=[run(s)for s in (SEEDS if a.seed is None else (a.seed,))]
    totals=collections.defaultdict(collections.Counter)
    for r in results:
        for panel,arms in r['controls'].items():
            for arm,x in arms.items():totals[panel+'/'+arm].update({k:v for k,v in x.items()if k!='rows'})
    print(json.dumps(dict(scope='detached synthetic observed trajectory prototype; no native inference or owner',seeds=[r['seed']for r in results],totals={k:dict(v)for k,v in totals.items()},results=results,limitations=['supplied sparse categorical sensor coordinates; not learned by organism','deterministic bijective per-slot hypothesis class; other relation types abstain','raw lexical cues seen in training; withheld templates rearrange learned cues','grounded identities, unseen relation combinations, not unseen identity acquisition','synthetic environmental oracle is training/evaluation only; no role/operator annotations at inference']),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
