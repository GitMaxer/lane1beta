"""Source predicate scope qualification on actual native BPE/VSA context spans.

Authored observed span boundaries only. Learn scope from numeric context,
not a hardcoded marker or target clause. Unknown classes are experimental
domain annotations, not factual negative assertions.
"""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe import unit,ASSETS,SOURCE_FILES

# Separate predicate families across fit/cal/held. Active/passive variants
# of one verb share their family and receive one aggregate training weight.
TRANSFER={
 'fit':('sent a note to','delivered a parcel to','handed a letter to','passed a card to','gave a gift to','mailed a package to','forwarded a message to','offered a ticket to',
        'received a note from','got a parcel from','obtained a letter from','accepted a card from','collected a gift from','took a package from','acquired a message from','borrowed a ticket from'),
 'cal':('shipped a note to','brought a parcel to','donated a letter to','returned a card to','transmitted a gift to','supplied a package to',
        'retrieved a note from','gained a parcel from','picked a letter from','inherited a card from','reclaimed a gift from','purchased a package from'),
 'held':('furnished a note to','conveyed a parcel to','presented a letter to','loaned a card to','remitted a gift to','dispatched a package to','bequeathed a message to','awarded a ticket to',
         'secured a note from','claimed a parcel from','recovered a letter from','fetched a card from','procured a gift from','redeemed a package from','earned a message from','extracted a ticket from')
}
ORDINARY={
 'fit':('greeted','called','visited','noticed','watched','recognized','followed','welcomed'),
 'cal':('observed','encouraged','contacted','assisted','invited','met'),
 'held':('encountered','congratulated','telephoned','approached','questioned','embraced','thanked','admired')
}
UNKNOWN={
 'fit':('kept a secret from','hid the truth from','heard a rumor from','ran away from',
        'spoke to','walked to','listened to','turned to','stood by','sat by','lingered by','parked by',
        'and','waited near','joked with','looked at'),
 'cal':('concealed a secret from','withheld a note from','escaped from','learned a rumor from',
        'moved to','talked to','pointed to','nodded to','slept by','posed by','paused by','crouched by'),
 'held':('protected a secret from','barred a note from','prevented a letter from','saved a card from','sheltered a gift from','masked a message from',
         'apologized to','replied to','objected to','whispered to','bowed to','hurried to',
         'rested by','strolled by','camped by','stopped by')
}
ARMS=('marker64','mean64','whole256','whole_repeat512')


def templates(split):
    rows=[(0,p.split()[0],p) for p in TRANSFER[split]]
    for verb in ORDINARY[split]:rows.extend(((1,verb,verb),(1,verb,'was '+verb+' by')))
    rows.extend((2,p.split()[0],p) for p in UNKNOWN[split])
    return rows


def features(v):
    v=np.stack([unit(x) for x in v]);rel=np.linspace(-1,1,len(v))
    mean=unit(v.mean(0));whole=np.concatenate([unit(v[0]),unit(v[-1]),mean,
                                                unit(np.mean(rel[:,None]*v,axis=0))])/2.
    return {'marker64':unit(v[-1]),'mean64':mean,'whole256':whole,
            'whole_repeat512':np.tile(whole,2)/np.sqrt(2.)}


def raw_fit(rows,mode,kind):
    x=np.stack([r['feature'][mode] for r in rows]);y=np.array([r['label'] for r in rows])
    counts={f:sum(r['family']==f for r in rows) for f in {r['family'] for r in rows}}
    w=np.array([1/counts[r['family']] for r in rows])
    if kind=='ridge':
        mean=np.average(x,axis=0,weights=w);b=np.average(np.eye(3)[y],axis=0,weights=w)
        a=(x-mean)*np.sqrt(w[:,None]);z=(np.eye(3)[y]-b)*np.sqrt(w[:,None])
        coef=a.T@np.linalg.solve(a@a.T+.1*np.eye(len(a)),z)
        def scores(q):return (q-mean)@coef+b
    else:
        def scores(q):return -np.array([np.min(np.square(x[y==k]-q).sum(1)) for k in range(3)])
    def predict(q):
        s=scores(q);order=np.argsort(s)[::-1];k=int(order[0]);margin=float(s[k]-s[order[1]])
        dist=float(np.min(np.linalg.norm(x[y==k]-q,axis=1)))
        return k,margin,dist
    return predict


def calibrate(rows,mode,fn):
    pred=[fn(r['feature'][mode]) for r in rows];known=sum(r['label']<2 for r in rows)
    good=[(m,d) for r,(k,m,d) in zip(rows,pred) if r['label']<2 and k==r['label']]
    best=None
    for margin in sorted({m for m,d in good}):
        for radius in sorted({d for m,d in good}):
            ok=[(k<2 and m>=max(margin,1e-10)-1e-12 and d<=radius+1e-12) for k,m,d in pred]
            if any(a and (r['label']==2 or k!=r['label']) for a,r,(k,m,d) in zip(ok,rows,pred)):continue
            correct=sum(ok)
            if correct<.5*known:continue
            q=(-int(correct),float(radius),-float(margin))
            if best is None or q<best:best=q
    return None if best is None else {'margin':-best[2],'radius':best[1],'coverage':-best[0]/known}


def score(rows,mode,fn,gate):
    out={'known':0,'unknown':0,'raw_correct':0,'raw_wrong_known':0,'raw_false_unknown':0,
         'correct':0,'wrong':0,'refused_known':0,'false_unknown':0,'refused_unknown':0}
    for r in rows:
        k,m,d=fn(r['feature'][mode]);y=r['label'];known=y<2
        out['known' if known else 'unknown']+=1
        if known:
            out['raw_correct']+=int(k==y);out['raw_wrong_known']+=int(k!=y)
        else:out['raw_false_unknown']+=int(k<2)
        ok=gate is not None and k<2 and m>=max(gate['margin'],1e-10)-1e-12 and d<=gate['radius']+1e-12
        if known:
            out['correct']+=int(ok and k==y);out['wrong']+=int(ok and k!=y);out['refused_known']+=int(not ok)
        else:out['false_unknown']+=int(ok);out['refused_unknown']+=int(not ok)
    return out


def run(seed,assets):
    torch.set_num_threads(1);torch.manual_seed(seed)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
              speech_representation='coincidence',collect_telemetry=False)
    try:
        if set(core._id_to_token_raw)!=set(range(50257)) or core.temporal_mode!='normal':raise ValueError('native source')
        start=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        rng=np.random.default_rng(814201)
        pool=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items() if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
        pool=iter([pool[int(i)] for i in rng.choice(len(pool),size=2000,replace=False)])
        seen=set();tokens=events=0
        def obs(label,family,phrase):
            nonlocal tokens,events
            (ai,a),(bi,b)=next(pool),next(pool)
            assert ai not in seen and bi not in seen;seen.update((ai,bi))
            ids=core.encode_text(f'{a} {phrase} {b}.');assert ids[0]==ai and ids[-2]==bi
            stock=core.compute_stimulus_vec64(ids);assert core.last_temporal_report['event_count']==64
            v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids[1:-2]])
            if not len(v):raise ValueError('predicate context empty')
            tokens+=len(ids);events+=64
            return {'label':label,'family':family,'phrase':phrase,
                    'pin':sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest(),'feature':features(v)}
        families={s:{r[1] for r in templates(s)} for s in ('fit','cal','held')}
        if any(families[a]&families[b] for a,b in (('fit','cal'),('fit','held'),('cal','held'))):
            raise ValueError('predicate family overlap')
        data={s:[obs(*r) for r in templates(s)] for s in ('fit','cal','held')}
        repeated=[obs(*r) for r in templates('fit')]
        seen_held=[obs(*r) for r in templates('fit')]
        exact={}
        for p,q in zip(data['fit'],repeated):
            assert p['pin']==q['pin'] and p['label']==q['label']
            exact.setdefault(p['pin'],set()).add(p['label'])
        def exact_score(rows):
            out={'known':0,'unknown':0,'correct':0,'wrong':0,'refused_known':0,'false_unknown':0,'refused_unknown':0}
            for r in rows:
                known=r['label']<2;out['known' if known else 'unknown']+=1
                choices=exact.get(r['pin'],set())
                k=next(iter(choices)) if len(choices)==1 else 2
                ok=k<2
                if known:
                    out['correct']+=int(ok and k==r['label']);out['wrong']+=int(ok and k!=r['label']);out['refused_known']+=int(not ok)
                else:out['false_unknown']+=int(ok);out['refused_unknown']+=int(not ok)
            return out
        results={}
        for mode in ARMS:
            for kind in ('ridge','nearest'):
                f=raw_fit(data['fit'],mode,kind);g=calibrate(data['cal'],mode,f)
                results[f'{mode}:{kind}']={'gate':g,'cal':score(data['cal'],mode,f,g),
                     'held_seen':score(seen_held,mode,f,g),'held_new':score(data['held'],mode,f,g)}
        end=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)];assert start==end==[0,0]
        return {'seed':seed,'predicate_templates':{s:len(rows) for s,rows in data.items()},
                'predicate_family_counts':{s:len(f) for s,f in families.items()},
                'distinct_lexical_ids':len(seen),'native_tokens':tokens,'native_codec_events':events,
                'clocks_before':start,'clocks_after':end,
                'exact_context':{'held_seen':exact_score(seen_held),'held_new':exact_score(data['held'])},
                'models':results}
    finally:core.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8347,8353]);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    report={'scope':'native observed predicate spans, authored domains, independent lexical predicate families',
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,'assets':ASSETS,
            'source_sha256':hashes,'rows':[run(s,a.assets) for s in a.seeds]}
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
