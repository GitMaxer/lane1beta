"""Actual Flat sensory mention-slot law acquisition and context-gated composition.

This is conditional on authored mention positions, not learned native parsing.
"""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from experiments.knowledge_core_unification.hmce.vsa2_residual.block_operator import (
    learn_block_theta,BlockMemory,SCHEMA
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe import extract,ASSETS,SOURCE_FILES

TEMPLATES=(('handed','note'),('delivered','parcel'),('sent','letter'),('passed','card'))
PLAN={'theta_fit':16,'theta_validation':12,'M_fit':8,'M_validation':6,'held':12}


def text_for(a,b,j,voice=False):
    verb,obj=TEMPLATES[j]
    return f'{b} received the {obj} from {a}.' if voice else f'{a} {verb} the {obj} to {b}.'


def run(seed,assets):
    torch.set_num_threads(1);torch.manual_seed(seed)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
              speech_representation='coincidence',collect_telemetry=False)
    try:
        if set(core._id_to_token_raw)!=set(range(50257)) or core.temporal_mode!='normal':
            raise ValueError('full native BPE/normal mode')
        start=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        rng=np.random.default_rng(814141)
        ids=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items()
                   if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
        pool=iter([ids[i] for i in rng.choice(len(ids),size=2000,replace=False)])
        seen=set();tokens=events=0
        def namepair():
            (a,at),(b,bt)=next(pool),next(pool)
            assert a not in seen and b not in seen;seen.update((a,b))
            return a,at,b,bt
        def obs(text,a,b):
            nonlocal tokens,events
            f,n=extract(core,text,a,b);tokens+=n;events+=64
            return f['mention_slots256']
        def rows(op,split,j,n):
            out=[]
            for i in range(n):
                aid,a,bid,b=namepair()
                x=obs(text_for(a,b,j),aid,bid)
                y=obs(text_for(b,a,j) if op=='swap' else text_for(a,b,j,True),bid,aid)
                g=f'{op}:{split}:{j}:{i}'
                out.append(Pair(str(j),op,g,g,0,x,y))
            return out
        data={}
        for op in ('swap','voice'):
            for split,n in PLAN.items():
                for j in (range(4) if split=='held' else (0,1)):
                    data[op,split,j]=rows(op,split,j,n)
        def joined(op,split):return data[op,split,0]+data[op,split,1]
        thetas={op:learn_block_theta(joined(op,'theta_fit'),joined(op,'theta_validation'),op,schema=SCHEMA)
                for op in ('swap','voice')}
        assert all(thetas.values())
        models={op:BlockMemory(thetas[op]) for op in ('swap','voice')}
        def metric(mem,rs):
            right=wrong=denied=0;worst=0.
            for p in rs:
                r=mem.read(p.x,schema=SCHEMA)
                if r.vector is None:denied+=1;continue
                assert not r.execution_permitted and r.witnessed is None
                e=float(np.max(abs(r.vector-p.y)));worst=max(worst,e)
                if e<=1e-8:right+=1
                else:wrong+=1
            return {'correct':right,'wrong':wrong,'refused':denied,'max_abs_error':worst}
        swap=models['swap'];voice=models['voice']
        for p in joined('swap','M_fit'):assert swap.acquire(p,schema=SCHEMA) is not None
        assert len(swap.certify(joined('swap','M_validation'),schema=SCHEMA))==1
        swap_report={'assignment':list(thetas['swap'].assignment),
                     'held':[metric(swap,data['swap','held',j]) for j in range(4)]}
        for p in data['voice','M_fit',0]:assert voice.acquire(p,schema=SCHEMA) is not None
        assert len(voice.certify(data['voice','M_validation',0],schema=SCHEMA))==1
        voice_before=[metric(voice,data['voice','held',j]) for j in range(4)]
        q0=data['voice','held',0][0].x;pt0=voice.read(q0,schema=SCHEMA)
        theta0=voice.theta.pin
        for p in data['voice','M_fit',1]:assert voice.acquire(p,schema=SCHEMA) is not None
        assert len(voice.certify(data['voice','M_validation',1],schema=SCHEMA))==1
        pt1=voice.read(q0,schema=SCHEMA)
        assert pt0.memory_pin==pt1.memory_pin and np.array_equal(pt0.vector,pt1.vector)
        assert theta0==voice.theta.pin
        voice_after=[metric(voice,data['voice','held',j]) for j in range(4)]
        # Conditional scope conflict: actual observed source and wrong object
        # target, not a fabricated numeric vector. The copied names still match.
        aid,a,bid,b=namepair()
        x=obs(text_for(a,b,0),aid,bid);y=obs(text_for(a,b,1,True),bid,aid)
        p=Pair('0','voice','conflict-g','conflict-s',0,x,y)
        pin=voice.acquire(p,schema=SCHEMA);assert pin
        q1=data['voice','held',1][0].x;protected=voice.read(q1,schema=SCHEMA)
        assert not voice.certify(rows('voice','conflict-val',0,6),schema=SCHEMA)
        conflict=voice.read(q0,schema=SCHEMA).vector is None
        assert np.array_equal(protected.vector,voice.read(q1,schema=SCHEMA).vector) and protected.memory_pin==voice.read(q1,schema=SCHEMA).memory_pin
        assert voice.revoke(pin)
        assert len(voice.certify(rows('voice','restored-val',0,6),schema=SCHEMA))==1
        restored=voice.read(q0,schema=SCHEMA)
        assert np.array_equal(pt0.vector,restored.vector)
        # Shuffled lexical targets retain template context only, but cannot
        # demonstrate name transfer. True M training data is not sabotaged.
        shuffled=[]
        for j in (0,1):
            rs=data['swap','theta_fit',j]
            shuffled.extend(Pair(p.context,p.role,p.group,p.source,p.revision,p.x,rs[(i+1)%len(rs)].y) for i,p in enumerate(rs))
        st=learn_block_theta(shuffled,joined('swap','theta_validation'),'swap',schema=SCHEMA)
        sham_correct=sham_wrong=0
        if st is not None:
            sham=BlockMemory(st)
            for p in joined('swap','M_fit'):sham.acquire(p,schema=SCHEMA)
            sham.certify(joined('swap','M_validation'),schema=SCHEMA)
            q=metric(sham,joined('swap','held'))
            sham_correct=q['correct'];sham_wrong=q['wrong']
        # Actual novel composition, separate lexical groups. Copy output is
        # intermediate prediction, not a witness or externally supplied target.
        comp=[]
        for j in range(4):
            right=wrong=denied=intermediate_exact=0
            for i in range(12):
                aid,a,bid,b=namepair()
                x=obs(text_for(a,b,j),aid,bid)
                mid=obs(text_for(b,a,j),bid,aid)
                target=obs(text_for(b,a,j,True),aid,bid)
                r=swap.read(x,schema=SCHEMA);assert r.vector is not None
                intermediate_exact+=int(np.array_equal(r.vector,mid))
                y=voice.read(r.vector,schema=SCHEMA,cue_origin='inferred')
                assert y.cue_origin=='inferred' and y.witnessed is None
                if y.vector is None:denied+=1
                elif np.max(abs(y.vector-target))<=1e-8:right+=1
                else:wrong+=1
            comp.append({'context':j,'correct':right,'wrong':wrong,'refused':denied,'intermediate_exact':intermediate_exact})
        end=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        assert start==end==[0,0]
        return {'seed':seed,'native_token_observations':tokens,'native_codec_events':events,
                'distinct_lexical_ids':len(seen),'clocks_before':start,'clocks_after':end,
                'swap':swap_report,'voice':{'assignment':list(thetas['voice'].assignment),
                    'before_context1':voice_before,'after_context1':voice_after,
                    'protected_context_exact':True,'theta_unchanged':True,
                    'conflict_refused':conflict,'revocation_restored':True},
                'shuffled_assignment':list(st.assignment) if st is not None else None,
                'shuffled_held_correct':sham_correct,'shuffled_held_wrong':sham_wrong,
                'composition':comp}
    finally:core.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    for f,h in ASSETS.items():
        assert sha256((a.assets/'data'/'gpt2'/f).read_bytes()).hexdigest()==h
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    report={'scope':'actual native sensory feature blocks with authored mention positions; no physical learning',
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,'assets':ASSETS,
            'source_sha256':hashes,'rows':[run(s,a.assets) for s in a.seeds]}
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
