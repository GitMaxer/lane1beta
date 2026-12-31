"""Actual native ordered multi-BPE span slots (authored spans, not a parser)."""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from experiments.knowledge_core_unification.hmce.vsa2_residual.block_operator import (
    learn_block_theta,BlockMemory,SPAN_SCHEMA,SCHEMA
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe import unit,ASSETS,SOURCE_FILES

TEMPLATES=(('handed','note'),('delivered','parcel'),('sent','letter'),('passed','card'))
PLAN={'theta_fit':16,'theta_validation':12,'M_fit':8,'M_validation':6,'held':12}


def pool(v,ordered=True):
    v=np.asarray(v,dtype=float)
    a=v.mean(0)
    if ordered:
        a+=.25*np.mean(np.linspace(-1,1,len(v))[:,None]*v,axis=0)
    return unit(a)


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
        rng=np.random.default_rng(814159)
        lex=sorted(t[1:] for t in core.vsa_encoder.vocab if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
        names=iter([lex[i] for i in rng.choice(len(lex),size=3000,replace=False)])
        seen_names=set();seen_ids=set();lengths=[];tokens=events=0
        def name():
            a,b=next(names),next(names)
            mode=len(seen_names)%3
            # Explicit source mention spans include spaces, hyphens and
            # non-ASCII merged words, all encoded by the genuine tokenizer.
            text=(a+' '+b if mode==0 else a+'-'+b if mode==1 else a+'é'+b)
            ids=tuple(core.encode_text(text))
            assert len(ids)>=2 and text not in seen_names and ids not in seen_ids
            seen_names.add(text);seen_ids.add(ids);lengths.append(len(ids))
            return text,ids
        def obs(text,first,last):
            nonlocal tokens,events
            a,ai=first;b,bi=last;ids=tuple(core.encode_text(text))
            if ids[:len(ai)]!=ai or ids[-1-len(bi):-1]!=bi:
                raise ValueError('native span segmentation does not match explicit fixture')
            stock=core.compute_stimulus_vec64(list(ids)).detach().float().cpu().numpy()
            if core.last_temporal_report['mode']!='normal' or core.last_temporal_report['event_count']!=64 or not np.isfinite(stock).all():
                raise ValueError('native normal temporal receipt')
            v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
            av=v[:len(ai)];bv=v[-1-len(bi):-1]
            other=np.concatenate((v[len(ai):-1-len(bi)],v[-1:]),axis=0)
            context=(unit(other.mean(0)),unit(np.mean(np.linspace(-1,1,len(other))[:,None]*other,axis=0)))
            ordered=np.concatenate([pool(av),pool(bv),*context])/2.
            naive=np.concatenate([unit(v[0]),unit(v[-2]),*context])/2.
            tokens+=len(ids);events+=64
            return ordered,naive
        def rows(op,split,j,n):
            out=[];naive_exact=0
            for i in range(n):
                a,ai=name();b,bi=name()
                x,xn=obs(text_for(a,b,j),(a,ai),(b,bi))
                y,yn=obs(text_for(b,a,j) if op=='swap' else text_for(a,b,j,True),(b,bi),(a,ai))
                g=f'{op}:{split}:{j}:{i}'
                out.append(Pair(str(j),op,g,g,0,x,y))
                if op=='swap':
                    naive_exact+=int(np.array_equal(np.r_[xn[64:128],xn[:64],xn[128:]],yn))
            return out,naive_exact
        data={};naive_held=0
        for op in ('swap','voice'):
            for split,n in PLAN.items():
                for j in (range(4) if split=='held' else (0,1)):
                    rr,nn=rows(op,split,j,n);data[op,split,j]=rr
                    if op=='swap' and split=='held':naive_held+=nn
        def join(op,s):return data[op,s,0]+data[op,s,1]
        models={}
        reports={}
        for op in ('swap','voice'):
            theta=learn_block_theta(join(op,'theta_fit'),join(op,'theta_validation'),op,schema=SPAN_SCHEMA)
            assert theta
            m=BlockMemory(theta);models[op]=m
            for p in join(op,'M_fit'):assert m.acquire(p,schema=SPAN_SCHEMA) is not None
            assert m.certify(join(op,'M_validation'),schema=SPAN_SCHEMA)
            correct=wrong=denied=0;worst=0.
            for j in range(4):
                for p in data[op,'held',j]:
                    r=m.read(p.x,schema=SPAN_SCHEMA)
                    if r.vector is None:denied+=1;continue
                    e=float(np.max(abs(r.vector-p.y)));worst=max(worst,e)
                    if e<=1e-8:correct+=1
                    else:wrong+=1
            q=data[op,'held',0][0].x
            try:m.read(q,schema=SCHEMA)
            except ValueError:cross_schema_refused=True
            else:cross_schema_refused=False
            reports[op]={'assignment':list(theta.assignment),'correct':correct,
                         'wrong':wrong,'refused':denied,'worst':worst,
                         'cross_schema_refused':cross_schema_refused}
        comp={'correct':0,'wrong':0,'refused':0,'intermediate_exact':0}
        for j in range(4):
            for i in range(8):
                a,ai=name();b,bi=name()
                x,_=obs(text_for(a,b,j),(a,ai),(b,bi))
                mid,_=obs(text_for(b,a,j),(b,bi),(a,ai))
                y,_=obs(text_for(b,a,j,True),(a,ai),(b,bi))
                m=models['swap'].read(x,schema=SPAN_SCHEMA)
                assert m.vector is not None
                comp['intermediate_exact']+=int(np.array_equal(m.vector,mid))
                r=models['voice'].read(m.vector,schema=SPAN_SCHEMA,cue_origin='inferred')
                if r.vector is None:comp['refused']+=1
                elif np.max(abs(r.vector-y))<=1e-8:comp['correct']+=1
                else:comp['wrong']+=1
        # Order collision diagnostic using actual native two-word tokens.
        # It is separate from all operator fit/validation and held IDs.
        bag_alias=ordered_alias=0;minimum=1e9
        for _ in range(48):
            a,b=next(names),next(names)
            i=core.encode_text(a+' '+b);j=core.encode_text(b+' '+a)
            assert len(i)==len(j)==2 and i==j[::-1]
            x=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in i])
            y=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in j])
            bag_alias+=int(np.array_equal(pool(x,False),pool(y,False)))
            e=float(np.max(abs(pool(x)-pool(y))));ordered_alias+=int(e<=1e-8);minimum=min(minimum,e)
        end=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        assert start==end==[0,0]
        return {'seed':seed,'operator_name_spans':len(seen_names),
                'unique_span_id_sequences':len(seen_ids),'min_bpe_span':min(lengths),
                'max_bpe_span':max(lengths),'native_token_observations':tokens,
                'native_codec_events':events,'clocks_before':start,'clocks_after':end,
                'relations':reports,'composition':comp,'naive_first_last_exact':naive_held,
                'naive_first_last_total':48,'separate_order_alias':{'pairs':48,
                    'bag_alias':bag_alias,'ordered_alias':ordered_alias,
                    'minimum_ordered_difference':minimum}}
    finally:core.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    report={'scope':'actual native token vectors, supplied ordered multi-BPE spans, no native parser or physical learning',
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,'assets':ASSETS,
            'source_sha256':hashes,'rows':[run(s,a.assets) for s in a.seeds]}
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
