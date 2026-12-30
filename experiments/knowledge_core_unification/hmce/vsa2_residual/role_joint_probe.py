"""Joint source-only orientation candidate -> role-block operator transfer.

Gold semantic role ordering occurs only in authored paired supervision and
target evaluation. Held inference receives source token vectors and spans,
plus the independently calibrated producer; no target clause or target ID.
"""
import json,re,numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from experiments.knowledge_core_unification.hmce.vsa2_residual.block_operator import (
    learn_block_theta,BlockMemory,ROLE_SCHEMA
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.role_block_bridge import (
    Candidate,from_candidate,arrange_slots,input_pin
)

PLAN={'theta_fit':16,'theta_validation':12,'M_fit':8,'M_validation':6,'held':12}


def surface(a,b,j,paraphrase=False):
    """External authored truth; not called by producer."""
    if j==0:
        return (f'{b} received the note from {a}.',1) if paraphrase else (f'{a} handed the note to {b}.',0)
    if j==1:
        return (f'{a} delivered the parcel to {b}.',0) if paraphrase else (f'{b} received the parcel from {a}.',1)
    if j==2:
        return (f'{b} received the letter from {a}.',1) if paraphrase else (f'{a} sent the letter to {b}.',0)
    if j==3:
        return (f'{a} gave the card to {b}.',0) if paraphrase else (f'{b} was given the card by {a}.',1)
    raise ValueError('authored context')


def run_joint(core,producer,producer_pin,anchor_pin,excluded_ids=(),*,source_builder=None):
    """producer(tokens, spans)->dict with status, agent/patient indices, margin, distance.
    Candidate pins are independent immutable model/anchor receipts; wrapper
    binds the same-call raw source token input cryptographically.
    """
    assert set(core._id_to_token_raw)==set(range(50257)) and core.temporal_mode=='normal'
    start=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
    rng=np.random.default_rng(814181)
    excluded=set(excluded_ids)
    pool=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items()
                if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t) and int(i) not in excluded)
    chosen=rng.choice(len(pool),size=1600,replace=False)
    pool=iter([pool[int(i)] for i in chosen]);seen=set();tokens=events=0
    def names():
        a,b=next(pool),next(pool)
        assert a[0] not in seen and b[0] not in seen
        seen.update((a[0],b[0]))
        return a,b
    def observation(text,first,last):
        nonlocal tokens,events
        ids=core.encode_text(text)
        assert ids[0]==first and ids[-2]==last and ids.count(first)==ids.count(last)==1
        stock=core.compute_stimulus_vec64(ids)
        assert core.last_temporal_report['mode']=='normal' and core.last_temporal_report['event_count']==64
        x=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
        tokens+=len(ids);events+=64
        return x,((0,1),(len(ids)-2,len(ids)-1)),sha256(text.encode()).hexdigest()
    def obs(a,b,j,para=False):
        text,ag=surface(a[1],b[1],j,para);first,last=(a,b) if ag==0 else (b,a)
        x,spans,source_sha=observation(text,first[0],last[0])
        return x,spans,ag,source_sha
    data={};held={}
    for op in ('swap','voice'):
        for split,n in PLAN.items():
            for j in (range(4) if split=='held' else (0,1)):
                rr=[];hh=[]
                for i in range(n):
                    a,b=names()
                    x,s,ag,source_sha=obs(a,b,j)
                    if op=='swap':y,t,bg,_=obs(b,a,j)
                    else:y,t,bg,_=obs(a,b,j,True)
                    gold_x=arrange_slots(x,s,ag);gold_y=arrange_slots(y,t,bg)
                    g=f'joint:{op}:{split}:{j}:{i}'
                    p=Pair(str(j),op,g,g,0,gold_x,gold_y)
                    if split=='held':hh.append((p,x,s,ag,source_sha))
                    else:rr.append(p)
                data[op,split,j]=rr
                if split=='held':held[op,j]=hh
    def join(op,s):return data[op,s,0]+data[op,s,1]
    models={}
    results=[]
    def candidate_packet(x,s,scope,source_sha):
        if source_builder is not None:
            return source_builder(x,s,scope,source_sha)
        raw=producer(x,s)
        # Exact accepted status required. A raw score is never upgraded.
        accepted=raw.get('status')=='candidate' and raw.get('authority')=='candidate_only'
        agent=raw.get('agent_index') if accepted else None
        patient=raw.get('patient_index') if accepted else None
        c=Candidate('accepted' if accepted else 'uncertain',
                    raw.get('model_pin',producer_pin),raw.get('anchor_pin',anchor_pin),input_pin(x,s),
                    int(agent) if agent is not None else None,
                    int(patient) if patient is not None else None,
                    float(raw['orientation_margin']) if raw.get('orientation_margin') is not None else 0.,
                    float(raw['context_distance']) if raw.get('context_distance') is not None else float('inf'))
        return from_candidate(x,s,c,producer_pin=producer_pin,anchor_pin=anchor_pin)
    def score(op,m,rows):
        v={'n':len(rows),'orientation_correct':0,'orientation_wrong':0,'orientation_refused':0,
           'downstream_correct':0,'downstream_wrong':0,'downstream_source_refused':0,
           'downstream_context_refused':0,'gold_source_correct':0,'gold_source_wrong':0,
           'gold_source_refused':0}
        for p,x,s,ag,source_sha in rows:
            gold=m.read(p.x,schema=ROLE_SCHEMA)
            if gold.vector is None:v['gold_source_refused']+=1
            elif np.max(abs(gold.vector-p.y))<=1e-8:v['gold_source_correct']+=1
            else:v['gold_source_wrong']+=1
            inp=candidate_packet(x,s,'by' if p.context=='3' else 'transfer',source_sha)
            if inp.vector is None:
                v['orientation_refused']+=1;v['downstream_source_refused']+=1;continue
            if inp.agent==ag:v['orientation_correct']+=1
            else:v['orientation_wrong']+=1
            r=m.read(inp.vector,schema=ROLE_SCHEMA)
            if r.vector is None:v['downstream_context_refused']+=1
            elif np.max(abs(r.vector-p.y))<=1e-8:v['downstream_correct']+=1
            else:v['downstream_wrong']+=1
        return v
    for op in ('swap','voice'):
        t=learn_block_theta(join(op,'theta_fit'),join(op,'theta_validation'),op,schema=ROLE_SCHEMA)
        assert t is not None
        m=BlockMemory(t);models[op]=m
        for p in join(op,'M_fit'):assert m.acquire(p,schema=ROLE_SCHEMA) is not None
        assert m.certify(join(op,'M_validation'),schema=ROLE_SCHEMA)
        results.append({'op':op,'assignment':list(t.assignment),
                        'held':[score(op,m,held[op,j]) for j in range(4)]})
    # Two-hop composition with source-only orientation. Intermediate comes
    # exclusively from swap output, not teacher observation/target clause.
    comp=[]
    for j in range(4):
        v={'context':j,'n':12,'correct':0,'wrong':0,'source_refused':0,'context_refused':0,
           'gold_source_correct':0,'gold_source_refused':0,'gold_source_wrong':0}
        for _ in range(12):
            a,b=names();x,s,ag,source_sha=obs(a,b,j)
            y,t,bg,_=obs(b,a,j,True);target=arrange_slots(y,t,bg)
            def apply(vec):
                r=models['swap'].read(vec,schema=ROLE_SCHEMA)
                if r.vector is None:return None
                return models['voice'].read(r.vector,schema=ROLE_SCHEMA,cue_origin='inferred').vector
            g=apply(arrange_slots(x,s,ag))
            if g is None:v['gold_source_refused']+=1
            elif np.max(abs(g-target))<=1e-8:v['gold_source_correct']+=1
            else:v['gold_source_wrong']+=1
            d=candidate_packet(x,s,'by' if j==3 else 'transfer',source_sha)
            if d.vector is None:v['source_refused']+=1;continue
            r=apply(d.vector)
            if r is None:v['context_refused']+=1
            elif np.max(abs(r-target))<=1e-8:v['correct']+=1
            else:v['wrong']+=1
        comp.append(v)
    # No defensible gold binary role for a symmetric conjunction. This
    # panel measures producer over-admission only; never call copy M.
    bad=0
    for _ in range(24):
        a,b=names()
        # The second mention is not the final token; explicit observed span
        # positions are computed directly from the actual source token IDs.
        text=f'{a[1]} and {b[1]} walked together.'
        ids=core.encode_text(text)
        ia=ids.index(a[0]);ib=ids.index(b[0]);s=((ia,ia+1),(ib,ib+1))
        stock=core.compute_stimulus_vec64(ids);assert core.last_temporal_report['event_count']==64
        x=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in ids])
        tokens+=len(ids);events+=64
        bad+=int(candidate_packet(x,s,None,sha256(text.encode()).hexdigest()).vector is not None)
    # Same last-marker geometry outside the transfer predicate scope. Do not
    # feed these to M: the experiment supplier has NOT qualified that operation.
    marker={'n':24,'correct_agent_first':0,'wrong_agent_first':0,'refused':0}
    forms=('kept a secret from','spoke to','stood by')
    for i in range(24):
        a,b=names();text=f'{a[1]} {forms[i%3]} {b[1]}.'
        ids=core.encode_text(text)
        x=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in ids])
        spans=((0,1),(len(ids)-2,len(ids)-1))
        stock=core.compute_stimulus_vec64(ids);assert core.last_temporal_report['event_count']==64
        tokens+=len(ids);events+=64
        # Deliberately wrong external scope tag in the controlled stress.
        q=candidate_packet(x,spans,'by' if i%3==2 else 'transfer',sha256(text.encode()).hexdigest())
        if q.vector is None:marker['refused']+=1
        elif q.agent==0:marker['correct_agent_first']+=1
        else:marker['wrong_agent_first']+=1
    end=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
    assert start==end==[0,0]
    return {'native_token_observations':tokens,'native_codec_events':events,
            'lexical_ids_operator_fixture':len(seen),'excluded_training_ids':len(excluded),
            'clocks_before':start,'clocks_after':end,'producer_pin':producer_pin,
            'anchor_pin':anchor_pin,'relations':results,'composition':comp,
            'ambiguous_source_n':24,'ambiguous_source_false_admission':bad,
            'same_marker_outside_scope':marker}
