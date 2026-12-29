"""Fresh synthetic producer journals, no supplied context labels to resolver."""
from __future__ import annotations
import argparse,json,time,resource
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import replace
from episode_lease import *
from run_wave4 import build,CTX
SEEDS=(197,199,211)
ARMS=('leased_chart','leased_dense','unleased_chart','unleased_dense')
def new_stream(sensor=None):
    s=PhysicalSource();j=EpisodeJournal(s);j.append(s.observe('begin',1,(sensor,)));return s,j
def emit(s,j,kind,tick,payload):
    x=s.observe(kind,tick,payload);j.append(x);return x
def add_witness(s,j,w,tick):
    return emit(s,j,'relation',tick,(w.before,w.cue,w.observed_after))
def evaluate(seed):
    m,p,meta=build(seed);out=defaultdict(lambda:defaultdict(Counter));nobs=0
    def evaluate_case(name,req,s,j,q,handles,expect,unknown=False,raw_override=None):
        nonlocal nobs;nobs+=1
        for arm in ARMS:
            model_arm='local_chart'if arm.endswith('chart')else 'dense'
            if arm.startswith('leased'):
                d=decide(m,j,q,handles,model_arm)
            else:
                try:d=m.decide(raw_override or req,model_arm)
                except ValueError:d=Decision(None,'unleased_schema_refusal')
            key=('refused'if d.identity is None else 'unsupported_answer')if unknown else ('abstain'if d.identity is None else ('correct'if d.identity==expect else 'wrong'))
            out[name][arm][key]+=1
    for name in ('missing_context_with_witness','ambiguous_context_with_witness','unseen_observed_switch_two_witnesses','unseen_observed_switch_one_witness'):
        for req,target,_,unknown in p[name]:
            s,j=new_stream(req.previous_sensor)
            if req.observed_prior_switch is not None:emit(s,j,'switch',2,(req.observed_prior_switch,req.current_sensor))
            handles=tuple(add_witness(s,j,w,w.tick)for w in req.observed_witnesses)
            q=emit(s,j,'query',100,(req.raw_query,req.current_sensor,req.current_marker))
            evaluate_case(name,req,s,j,q,handles,target,unknown)
    # Independent actual foreign producer witnesses from a distinct segment;
    # caller submits same raw surface tuple that C4 accepted in some seeds.
    for req,_,_,_ in p['mixed_context_witness_adversary']:
        w1,w2=req.observed_witnesses
        s,j=new_stream();a=add_witness(s,j,w1,10)
        t,k=new_stream();b=add_witness(t,k,w2,20)
        q=emit(s,j,'query',100,(req.raw_query,None,()))
        evaluate_case('mixed_source_foreign_handle',req,s,j,q,(a,b),None,True)
        # Same source, but actual independent context boundary is recorded.
        s,j=new_stream();a=add_witness(s,j,w1,10)
        emit(s,j,'begin',15,(None,));b=add_witness(s,j,w2,20)
        q=emit(s,j,'query',100,(req.raw_query,None,()))
        evaluate_case('same_source_distinct_episode',req,s,j,q,(a,b),None,True)
        # Same source and episode but actual conflicting observations, with no
        # recorded boundary. Honest chronology can't prove a constant latent context.
        s,j=new_stream();a=add_witness(s,j,w1,10);b=add_witness(s,j,w2,20)
        q=emit(s,j,'query',100,(req.raw_query,None,()))
        evaluate_case('same_source_unmarked_latent_switch',req,s,j,q,(a,b),None,True)
    for req,target,_,_ in p['missing_context_with_witness']:
        s,j=new_stream();a,b=(add_witness(s,j,w,w.tick)for w in req.observed_witnesses);q=emit(s,j,'query',100,(req.raw_query,None,()))
        evaluate_case('duplicated_handle',req,s,j,q,(a,a),None,True,replace(req,observed_witnesses=(req.observed_witnesses[0],)*2))
        evaluate_case('omitted_current_handle',req,s,j,q,(a,),None,True,replace(req,observed_witnesses=req.observed_witnesses[:1]))
        evaluate_case('reversed_delivery',req,s,j,q,(b,a),None,True,replace(req,observed_witnesses=req.observed_witnesses[::-1]))
        copied=replace(b)
        evaluate_case('copied_receipt_same_bytes',req,s,j,q,(a,copied),None,True)
        emit(s,j,'begin',110,(None,))
        evaluate_case('stale_query_after_new_episode',req,s,j,q,(a,b),None,True)
    # Same observed source/cue from independently generated A/B trajectories.
    # Do not synthesize conflicting endpoints; select no outcomes, test all.
    pA=[q for q,_,c,_ in p['missing_context_with_witness'] if c=='A']
    pB=[q for q,_,c,_ in p['missing_context_with_witness'] if c=='B']
    for qa,qb in zip(pA,pB,strict=True):
        w1=qa.observed_witnesses[0];w2=replace(qb.observed_witnesses[0],tick=20,event_id='other-actual-source-read')
        s,j=new_stream();a=add_witness(s,j,w1,10);b=add_witness(s,j,w2,20);q=emit(s,j,'query',100,(qa.raw_query,None,()))
        raw=replace(qa,observed_witnesses=(w1,w2))
        name='same_key_actual_conflict'if w1.observed_after!=w2.observed_after else 'same_key_actual_agreement_not_independent'
        evaluate_case(name,raw,s,j,q,(a,b),None,True,raw)
    return {'seed':seed,'case_count':nobs,'rows':{k:{a:dict(v)for a,v in groups.items()}for k,groups in out.items()},'training_contexts':len(m.discovery.clusters)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();t=time.monotonic()
    runs=[evaluate(s)for s in SEEDS];Path(a.out).write_text(json.dumps({'seeds':SEEDS,'runs':runs},sort_keys=True,indent=2)+'\n')
    print('wall',time.monotonic()-t,'peakKiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
