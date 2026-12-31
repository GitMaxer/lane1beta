"""Actual native sensory pair relation transfer; no spike-learning or generation.

Uses the complete pinned GPT2 BPE vocabulary, actual disposable Flat owners,
and unmodified get_vec64/compute_stimulus_vec64 (normal temporal path).
Only authored input relations and detached numerical predictions are tested.
"""
import argparse,json,re,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Pair,Memory,Theta,learn_theta
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.adaptive_basis import select_theta

MODES=('stock_repeat256','ordered256','ordered_repeat512','extended512','mention_slots256')
RANKS=(4,8,16,24,32)
SPLITS={'basis_fit':48,'basis_selection':40,'M_fit':64,'M_validation':40,'held_same':24,'held_new':24}
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
        'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCE_FILES=('ziwago/core/sdr.py','ziwago/organism/flat.py',
              'ziwago/cortex/genesis_engine.py','ziwago/app/tokenizer.py')


def unit(x):
    x=np.asarray(x,dtype=float);n=np.linalg.norm(x)
    return x/n if n>1e-12 else np.zeros_like(x)


def extract(core,text,first_id,last_id):
    ids=core.encode_text(text)
    # The explicitly separated mention control receives these positions
    # from the authored grammar, NOT a trained parser or target oracle.
    if ids[0]!=first_id or ids[-2]!=last_id or ids.count(first_id)!=1 or ids.count(last_id)!=1:
        raise ValueError('single-BPE held-name fixture mismatch')
    stock=core.compute_stimulus_vec64(ids).detach().float().cpu().numpy()
    report=core.last_temporal_report
    if report['mode']!='normal' or report['event_count']!=64 or not np.isfinite(stock).all():
        raise ValueError('native normal temporal receipt')
    v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    n=len(v); rel=np.linspace(-1,1,n)
    signed=np.mean(rel[:,None]*v,axis=0)
    first=np.mean(v[:max(1,n//2)],axis=0)
    trans=np.mean(v[:-1]*np.roll(v[1:],7,axis=1),axis=0)
    primary=[unit(stock),unit(signed),unit(first),unit(trans)]
    order=np.concatenate(primary)/2.
    late=np.mean(v[n//2:],axis=0)
    quad=np.mean((np.square(rel)-np.square(rel).mean())[:,None]*v,axis=0)
    lag2=np.mean(v[:-2]*np.roll(v[2:],11,axis=1),axis=0)
    boundary=v[-1]-v[0]
    ext=np.concatenate(primary+[unit(late),unit(quad),unit(lag2),unit(boundary)])/np.sqrt(8.)
    other=np.concatenate((v[1:-2],v[-1:]),axis=0)
    other_rel=np.linspace(-1,1,len(other))
    mention=np.concatenate([unit(v[0]),unit(v[-2]),unit(other.mean(0)),
                            unit(np.mean(other_rel[:,None]*other,axis=0))])/2.
    return {'stock_repeat256':np.tile(unit(stock),4)/2.,
            'ordered256':order,'ordered_repeat512':np.tile(order,2)/np.sqrt(2.),
            'extended512':ext,'mention_slots256':mention},len(ids)


def sentences(a,b,mode,new):
    verb,obj=('delivered','parcel') if new else ('handed','note')
    src=f'{a} {verb} the {obj} to {b}.'
    swap=f'{b} {verb} the {obj} to {a}.'
    voice=f'{b} received the {obj} from {a}.'
    if mode=='swap': return src,swap
    if mode=='voice': return src,voice
    if mode=='compose': return src,swap,f'{a} received the {obj} from {b}.'
    raise ValueError('mode')


def corpus(core):
    rng=np.random.default_rng(814121)
    # Opaque capitalized, single-BPE lexical IDs. Not all are human names.
    pool=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items()
                if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
    need=2*(2*sum(SPLITS.values())+48)
    chosen=rng.choice(len(pool),size=need,replace=False)
    pool=iter([pool[int(i)] for i in chosen]);seen=set();rows=[];comp=[];tokens=0
    for op in ('swap','voice','compose'):
        buckets=SPLITS if op!='compose' else {'held_same':24,'held_new':24}
        for split,n in buckets.items():
            for i in range(n):
                (aid,a),(bid,b)=next(pool),next(pool)
                if aid in seen or bid in seen:raise ValueError('lexical identity leakage')
                seen.update((aid,bid))
                texts=sentences(a,b,op,split=='held_new')
                source,nt=extract(core,texts[0],aid,bid);tokens+=nt
                target,nt=extract(core,texts[1],bid,aid);tokens+=nt
                group=f'{op}:{split}:{i}'
                if op=='compose':
                    final,nt=extract(core,texts[2],aid,bid);tokens+=nt
                    comp.append((split,group,source,target,final))
                else:rows.append((op,split,group,source,target))
    return rows,comp,tokens,len(seen)


def relation_rows(rows,mode,op,split):
    return [Pair('relation',op,g,g,0,x[mode],y[mode]) for o,s,g,x,y in rows if (o,s)==(op,split)]


def linear(u,rows,*,shuffled=False):
    a=np.stack([p.x@u for p in rows])
    y=np.stack([p.y for p in rows])
    if shuffled:y=np.roll(y,1,axis=0)
    d=y-np.stack([p.x for p in rows]);b=d@u
    m=np.linalg.solve(a.T@a+1e-8*np.eye(u.shape[1]),a.T@b)
    return lambda x:x+(x@u@m)@u.T


def lowrank_affine(u,rows):
    a=np.stack([p.x@u for p in rows]);d=np.stack([(p.y-p.x)@u for p in rows])
    am=a.mean(0);dm=d.mean(0);a=a-am;d=d-dm
    m=np.linalg.solve(a.T@a+.01*np.eye(u.shape[1]),a.T@d)
    return lambda x:x+((x@u-am)@m+dm)@u.T


def dense_affine(rows):
    a=np.stack([p.x for p in rows]);d=np.stack([p.y-p.x for p in rows])
    am=a.mean(0);dm=d.mean(0);a=a-am;d=d-dm
    coef=np.linalg.solve(a@a.T+.01*np.eye(len(a)),d)
    return lambda x:x+(x-am)@a.T@coef+dm


def metrics(rows,predict):
    n=len(rows);count=correct=wrong=zero=0;num=den=0.;abs_errors=[]
    for p in rows:
        d=float(np.square(p.y-p.x).sum())
        if d<=1e-12:zero+=1 # semantically changed but sensory collision
        z=predict(p.x)
        if z is None:continue
        count+=1;e=float(np.square(z-p.y).sum())
        num+=e;den+=d;abs_errors.append(e)
        if d>1e-12 and e/d<=.1:correct+=1
        else:wrong+=1
    return {'n':n,'accepted':count,'correct_relative_point1':correct,'not_correct':wrong,
            'refused':n-count,'sensory_collisions':zero,
            'mean_squared_vector_distance':float(np.mean(abs_errors)) if abs_errors else None,
            'relative_squared_error':num/den if den>1e-12 else None}


def train_relation(rows,mode,op,seed):
    data={s:relation_rows(rows,mode,op,s) for s in SPLITS}
    cal=data['basis_fit'];sel=data['basis_selection'];fit=data['M_fit'];val=data['M_validation']
    width=len(cal[0].x)
    # Basis selection and M validation never use held target identities.
    try:choice=select_theta(width,RANKS,cal,sel,relative=.02,worst=.10)
    except ValueError as exc:
        choice=None;selection_error=str(exc)
    else:selection_error=None
    adaptive=choice.theta if choice else None
    status=choice.status if choice else 'basis_rejected'
    # Fixed rank32 raw diagnostic irrespective of adaptive admission.
    try:raw_theta=learn_theta(width,32,cal)
    except ValueError:raw_theta=None
    mem=None;cert=None
    if adaptive is not None:
        mem=Memory(adaptive)
        for p in fit:mem.acquire(p)
        cert=mem.certify('relation',op,val)
    def admitted(x):
        return mem.read(x,'relation',op).vector if mem is not None else None
    funcs={'identity':lambda x:x,
           'mean_delta':lambda x:x+np.mean([p.y-p.x for p in fit],axis=0),
           'dense_affine':dense_affine(fit),
           'dense_affine_more':dense_affine(cal+fit),
           'admitted':admitted}
    if raw_theta is not None:
        u=raw_theta.basis;funcs['raw_rank32']=linear(u,fit)
        funcs['lowrank_affine32']=lowrank_affine(u,fit)
        funcs['shuffled_target32']=linear(u,fit,shuffled=True)
        random_u=np.linalg.qr(np.random.default_rng(seed+width+333).normal(size=(width,32)))[0]
        funcs['random_basis32']=linear(random_u,fit)
    if mode=='mention_slots256' and op=='swap':
        # Explicit position-slot oracle: known mention roles, no predicted answer.
        funcs['explicit_block_swap']=lambda x:np.r_[x[64:128],x[:64],x[128:]]
    out={'mode':mode,'operation':op,'width':width,
         'basis_status':status,'basis_rank':adaptive.rank if adaptive else None,
         'selection_error':selection_error,
         'rank_probes':[p.__dict__ for p in choice.probes] if choice else [],
         'qualifies':bool(cert and cert.passed),
         'certificate':{'fit_relative':cert.fit_relative,'validation_relative':cert.validation_relative,
                        'worst_relative':cert.worst_relative} if cert else None,
         'raw_rank32':raw_theta is not None,
         'delta_statistics':{s:{'mean_norm':float(np.mean([np.linalg.norm(p.y-p.x) for p in rr])),
                                'exact_collisions':int(sum(np.array_equal(p.x,p.y) for p in rr))}
                             for s,rr in data.items()},
         'metrics':{s:{name:metrics(data[s],f) for name,f in funcs.items()}
                    for s in ('M_validation','held_same','held_new')}}
    return out,funcs


def run(seed,assets):
    torch.set_num_threads(1);torch.manual_seed(seed)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
              speech_representation='coincidence',collect_telemetry=False)
    try:
        if set(core._id_to_token_raw)!=set(range(50257)) or core.temporal_mode!='normal':
            raise ValueError('native full BPE/normal mode required')
        start=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        rows,comp,tokens,identities=corpus(core)
        print(f'seed {seed}: {len(rows)} paired rows + {len(comp)} two-hop, lexical IDs {identities}',flush=True)
        out=[];models={}
        for mode in MODES:
            for op in ('swap','voice'):
                r,f=train_relation(rows,mode,op,seed);out.append(r);models[mode,op]=f
                d=r['metrics']['held_same']
                print(seed,mode,op,r['basis_status'],r['basis_rank'],r['qualifies'],
                      {k:round(v['relative_squared_error'],4) if v['relative_squared_error'] is not None else None
                       for k,v in d.items()},flush=True)
        compositions=[]
        for mode in MODES:
            aa,bb=models[mode,'swap'],models[mode,'voice']
            common=set(aa)&set(bb)
            def compose(name,x):
                z=aa[name](x)
                return bb[name](z) if z is not None else None
            for split in ('held_same','held_new'):
                rr=[Pair('relation','composition',g,g,0,x[mode],y[mode]) for s,g,x,i,y in comp if s==split]
                compositions.append({'mode':mode,'split':split,
                    'metrics':{n:metrics(rr,lambda x,n=n:compose(n,x)) for n in sorted(common)}})
        end=[int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)]
        if start!=end or start!=[0,0]:raise ValueError('physical clock changed')
        return {'seed':seed,'native_pair_rows':len(rows),'twohop_rows':len(comp),
                'disjoint_single_bpe_lexical_ids':identities,'native_token_observations':tokens,
                'native_temporal_events':64*(2*len(rows)+3*len(comp)),
                'native_clocks_before':start,'native_clocks_after':end,
                'relations':out,'composition':compositions}
    finally:core.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317])
    a=p.parse_args()
    for f,h in ASSETS.items():
        if sha256((a.assets/'data'/'gpt2'/f).read_bytes()).hexdigest()!=h:
            raise ValueError('original GPT2 hash mismatch')
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    report={'scope':'actual native sensory pairs, authored syntax; no physiological learning or generation',
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,
            'assets':ASSETS,'source_sha256':hashes,'rows':[]}
    for seed in a.seeds:report['rows'].append(run(seed,a.assets))
    print('RESULT_JSON_BEGIN')
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
