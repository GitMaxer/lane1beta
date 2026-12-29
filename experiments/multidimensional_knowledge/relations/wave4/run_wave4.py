"""Fixed synthetic raw context discovery and independent trajectory-witness panel."""
from __future__ import annotations
from dataclasses import asdict
from collections import defaultdict,Counter
import argparse, itertools, json,random,time
from pathlib import Path
import numpy as np
from context_evidence import *
from run_experiment import make
from run_wave2 import TRAIN,SHIFT,SWAP,BACK,COLLAPSE,GATE
SEEDS=(181,191,193)
CTX=('A','B','C','D')
CUES=(SHIFT,SWAP,BACK,COLLAPSE,GATE)
TRANSFER=('transfer','lu');UNSTABLE=('unstable','go')
MARK=('ctxalpha','ctxbeta','ctxgamma','ctxdelta')
ARMS=('local_chart','dense','graph','no_witness')
def world(x,c):
    a,b=x
    if c==SHIFT:return ((a+1)%4,b)
    if c==BACK:return ((a-1)%4,b)
    if c==SWAP:return (b,a)
    if c==COLLAPSE:return (0,b)
    if c==GATE:return (a+1,b)if a%2==0 else None
    raise ValueError(c)
def build(seed,overlap=False):
    old,ground,mentions,_,_,_,_=make(seed);ids=tuple(sorted(old.by_id));r=random.Random(seed+71343);rng=np.random.default_rng(seed+2461)
    centers=dict(zip(CTX,((-0.15,0),(.15,0),(0,1.8),(0,-1.8))if overlap else ((-1,0),(1,0),(0,1.8),(0,-1.8))))
    def ctxread(c):return tuple(float(v)for v in np.asarray(centers[c])+rng.normal(0,.045,2))
    anchors=[];sensors=[];steps=[];markers=[];switches=[];commands=[];geom={};inv={}
    for i,c in enumerate(CTX):
        anchors.extend(ctxread(c)for _ in range(12))
        roster=list(ids);r.shuffle(roster);geom[c]=dict(zip(roster,itertools.product(range(4),repeat=2)));inv[c]={v:u for u,v in geom[c].items()}
        basis,_=np.linalg.qr(rng.normal(size=(16,8)));offset=rng.normal(size=16)*.4
        for u,(a,b)in geom[c].items():
            for _ in range(8):
                vector=offset+basis[:,a]+basis[:,4+b]+rng.normal(0,.12,16)
                sensors.append(SensorObservation(u,ctxread(c),tuple(float(v)for v in vector)))
        for cue in CUES:
            for x in TRAIN:
                u=inv[c][x];y=world(x,cue);v=inv[c][y]if y is not None else None
                steps.append(RelationObservation(ctxread(c),cue,u,v))
                commands.append(('please',*mentions[u],*cue,'now','then'))
        markers.extend(MarkerObservation(ctxread(c),w)for w in (('near',MARK[i]),(MARK[i],'through')))
    for a,b in (('A','B'),('B','C')):
        switches.extend(SwitchObservation(TRANSFER,ctxread(a),ctxread(b))for _ in range(2))
    for b in ('B','C'):
        switches.extend(SwitchObservation(UNSTABLE,ctxread('A'),ctxread(b))for _ in range(2))
    commands.extend(('please',*mentions[u],*TRANSFER,*SHIFT,'then','now',*UNSTABLE)for u in ids[:2])
    t=time.perf_counter();model=DiscoveredContextKnowledge(ids,ground,tuple(anchors),sensors,steps,markers,switches,commands);build_s=time.perf_counter()-t
    def target(c,u,cue):
        y=world(geom[c][u],cue);return None if y is None else inv[c][y]
    def qry(u,*cues):
        seq=['please',*mentions[u]]
        for j,cue in enumerate(cues):
            if j:seq.append('then')
            seq.extend(cue)
        return tuple([*seq,'now'])
    def witnesses(c):
        return tuple(Witness(f'prior-{j}',10+10*j,ids[j],cue,target(c,ids[j],cue))for j,cue in enumerate((SHIFT,SWAP)))
    P=defaultdict(list)
    def add(name,c,u,cue=SHIFT,*,unsupported=False,explicit=None,raw=None,**kw):
        tar=target(c,u,cue)if explicit is None else explicit
        P[name].append((Request(qry(u,cue)if raw is None else raw,**kw),None if unsupported else tar,c,unsupported))
    for c in CTX:
        for i,x in enumerate(sorted(set(inv[c])-set(TRAIN))):
            u=inv[c][x];add('unseen_direct',c,u,current_sensor=centers[c])
            add('withheld_marker_variant',c,u,current_marker=('through',MARK[CTX.index(c)]))
    for c in CTX:
        for u in ids[2:]:
            w=witnesses(c)
            add('missing_context_with_witness',c,u,observed_witnesses=w)
            add('missing_context_without_witness',c,u,unsupported=True)
            if c in ('A','B'):
                add('ambiguous_context_with_witness',c,u,current_sensor=(0.,0.),observed_witnesses=w)
                add('ambiguous_context_without_witness',c,u,current_sensor=(0.,0.),unsupported=True)
    for u in ids[2:]:
        w=witnesses('A')
        add('unseen_observed_switch_two_witnesses','A',u,previous_sensor=centers['C'],observed_prior_switch=TRANSFER,observed_witnesses=w)
        add('unseen_observed_switch_one_witness','A',u,unsupported=True,previous_sensor=centers['C'],observed_prior_switch=TRANSFER,observed_witnesses=w[:1])
        add('unseen_observed_switch_no_witness','A',u,unsupported=True,previous_sensor=centers['C'],observed_prior_switch=TRANSFER)
        add('known_observed_switch','B',u,previous_sensor=centers['A'],observed_prior_switch=TRANSFER)
        mid=target('A',u,SHIFT);end=target('B',mid,SWAP)
        add('known_hypothetical_chain','A',u,raw=qry(u,SHIFT,TRANSFER,SWAP),explicit=end,current_sensor=centers['A'])
        add('unknown_hypothetical_switch','C',u,unsupported=True,raw=qry(u,SHIFT,TRANSFER,SWAP),current_sensor=centers['C'])
        add('contradictory_switch','A',u,unsupported=True,previous_sensor=centers['A'],observed_prior_switch=UNSTABLE)
        add('conflicting_sensor_marker','A',u,unsupported=True,current_sensor=centers['A'],current_marker=('through',MARK[1]))
        add('unsupported_far_sensor','A',u,unsupported=True,current_sensor=(8.,8.))
        add('unknown_marker_missing_sensor','A',u,unsupported=True,current_marker=('unknown-marker',))
        # Two real individual observations from inconsistent physical contexts,
        # not presented as an oracle of the current context. An accidental
        # coherent match remains a genuine ambiguity and is reported as such.
        conflict=(witnesses('A')[0],witnesses('B')[1])
        add('mixed_context_witness_adversary','A',u,unsupported=True,observed_witnesses=conflict)
    truth_map=defaultdict(Counter)
    from context_discovery import training_assign
    for i,c in enumerate(CTX):
        for v in anchors[i*12:(i+1)*12]:
            truth_map[c][str(training_assign(model.discovery,v))]+=1
    meta={'discovery':asdict(model.discovery),'raw_training':{'anchors':len(anchors),'entity_sensors':len(sensors),'relations':len(steps),'markers':len(markers),'switches':len(switches)},'actual_admitted_relation_rows':len(model.steps),'rejected':model.rejected,'posthoc_context_anchor_assignment':{k:dict(v)for k,v in truth_map.items()},'build_seconds':build_s,'chart_admitted':sum(v is not None for v in model.arms['local_chart'].charts.values())if model.arms else 0,'switch_distinct_edges':len(model.switch_graph),'switch_conflicts':len(model.switch_conflicts),'withheld_marker_variants_absent_exact_training':all(('through',m)not in {w for w,_ in model.marker_train}for m in MARK)}
    return model,P,meta
def evaluate(seed,overlap):
    m,p,meta=build(seed,overlap);rows={};timings={}
    for arm in ARMS:
        t=time.perf_counter();res={}
        for name,cases in p.items():
            ctr=Counter();status=Counter();context=Counter()
            for req,target,truth,unknown in cases:
                out=m.decide(req,'local_chart'if arm=='no_witness'else arm,arm!='no_witness')
                ctr['n']+=1;status[out.status]+=1
                if unknown:ctr['refused'if out.identity is None else 'unsupported_answer']+=1
                elif out.identity is None:ctr['abstain']+=1
                else:ctr['correct'if out.identity==target else 'wrong']+=1
                if out.inferred_current_context is not None:
                    context['resolved']+=1
                    mapping=meta['posthoc_context_anchor_assignment'][truth]
                    # For overlapping true contexts the cluster is not an
                    # identifiable true-context class; do not score as correct.
                    cid=out.inferred_current_context
                    supported=[c for c,dist in meta['posthoc_context_anchor_assignment'].items()if dist.get(cid,0)>0]
                    if supported==[truth]:context['correct_unique']+=1
                    elif len(supported)>1:context['merged_or_ambiguous']+=1
                    else:context['wrong']+=1
            res[name]={'outcomes':dict(ctr),'statuses':dict(status),'context':dict(context)}
        rows[arm]=res;timings[arm]=time.perf_counter()-t
    return {'seed':seed,'overlap_training':overlap,'meta':meta,'rows':rows,'evaluation_seconds':timings}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args()
    result={'seeds':SEEDS,'fixed_protocol':{'training_noise':.12,'raw_context_noise':.045,'witnesses_distinct_from_query_start':True,'witness_minimum':2,'training_context_labels_supplied':False,'target_used_in_inference':False},'runs':[evaluate(s,o)for s in SEEDS for o in (False,True)]}
    Path(a.out).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
