"""Role-injective refinement after rank localization; independent confirmation.
Original FIT/CAL retained. New actual C owner/source, fresh typed external
owners, stationary and shifted synthetic owners. Near-boundary role-mix and
higher noise tests against exact explicit outer; no target in calibration.
"""
from __future__ import annotations
import argparse,json,lzma,itertools,collections
from pathlib import Path
from hashlib import sha256
import numpy as np
from .collision_hash_design import roles,outer_full,make_candidate,WIDTHS
from .benchmark_collision_hash_design import (need,sha,typed_owner,synthetic,kernel_metrics,conditioning,hash_exact,collision_metrics,descriptor,cosmatrix,STEPS,RESTARTS)
from .split_native_query_evidence import verify
from .native_operator import corpus_plan
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry

INJ_SPECS=('injective_random','injective_balanced','support_injective','covariance_injective')

def reconstruct_c(seed,assets,folder):
    raw=verify(folder/f'native_query_session_evidence_{seed}_index.json');core=base.make_core(seed,assets);clock=int(core.chemistry.tick)
    try:
        rows,prov,words,*_=corpus_plan(core,seed,compact=True);need(prov['input_hash']==raw['source']['input_hash'],'exact archived source pin')
        geo=Geometry(seed+12150);fr={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows}
        lookup={base.prompt(r,j):fr[tuple(r['key'])]for r in rows for j in (0,1)}
        logs=list(raw['training_transport'])+[x for c in raw['cases'] for x in c['arms']['reference']['logs']]
        seen=set();hs=[];qual=0;rows=[]
        for r in logs:
            if r.get('kind')!='post_read':continue
            f=lookup[r['prompt']];need(f.digest==r['frame'],'exact actual observed C frame');qual+=1
            if f.digest not in seen:
                seen.add(f.digest);hs.append(f.h);rows.append(dict(prompt=r['prompt'],frame_digest=f.digest,h_sha=sha(f.h)))
        need(int(core.chemistry.tick)==clock,'source reconstruction advanced native clock')
    finally:core.close()
    return np.stack(hs),dict(archive=seed,source_hash=prov['input_hash'],observed_frame_qualifications=qual,unique_observed_frames=len(hs),clock_unchanged=True,source_records=rows)

def from_source(src):
    frames=np.asarray(src['frames']);f=roles(frames)
    return np.stack([np.concatenate([f[j][k]for j,k in enumerate(t)])for t in src['composition']['tuples']])

def unique_gallery(pool,seed,n=96):
    rng=np.random.default_rng(seed);f=roles(pool);banks=[];source_indices=[]
    for a in f:
        seen={};rows=[];ii=[]
        for i,row in enumerate(a):
            k=row.tobytes()
            if k not in seen:seen[k]=len(rows);rows.append(row);ii.append(i)
        banks.append(np.asarray(rows));source_indices.append(ii)
    counts=tuple(map(len,banks));total=int(np.prod(counts));want=min(n,total);used=set();unique=set();out=[];keys=[]
    def add(key):
        key=tuple(map(int,key))
        if key in used:return
        used.add(key);x=np.concatenate([b[i]for b,i in zip(banks,key,strict=True)]);z=outer_full(x[None,:])[0]
        if not np.any(z)or z.tobytes()in unique:return
        unique.add(z.tobytes());out.append(x);keys.append(key)
    if total<=n:
        for k in itertools.product(*(range(c)for c in counts)):add(k)
    else:
        for g in range((n+7)//8):
            k=[int(rng.integers(c))for c in counts];j=g%3
            for z in rng.choice(counts[j],min(8,counts[j]),replace=False):
                kk=k.copy();kk[j]=z;add(kk)
                if len(out)>=want:break
            if len(out)>=want:break
        for _ in range(n*64):
            if len(out)>=want:break
            add([int(rng.integers(c))for c in counts])
    need(len(out)>=2,'at least two distinct exact product compositions')
    return np.stack(out),dict(seed=seed,role_bank_counts=counts,total_cartesian_combinations=total,distinct_exact_gallery=len(out),keys=keys,source_indices=source_indices)

def add_noise(fr,level,rng):
    return np.concatenate([a+rng.normal(size=a.shape)*np.linalg.norm(a,axis=1,keepdims=True)*level/np.sqrt(a.shape[1])for a in roles(fr)],axis=1)

def challenge(fr,meta,seed):
    rng=np.random.default_rng(seed);z=outer_full(fr);sim=cosmatrix(z,z);np.fill_diagonal(sim,-np.inf);keys=meta['keys'];pairs=[]
    for i,k in enumerate(keys):
        others=[j for j,t in enumerate(keys)if sum(a!=b for a,b in zip(k,t))==1]
        if others:
            j=max(others,key=lambda j:sim[i,j]);role=next(k for k,(a,b)in enumerate(zip(keys[i],keys[j]))if a!=b);pairs.append((i,j,role))
    f=roles(fr);panels={}
    for alpha in (.55,.60):
        q=[]
        for i,j,which in pairs:q.append(np.concatenate([a[i]if k!=which else alpha*a[i]+(1-alpha)*a[j]for k,a in enumerate(f)]))
        if q:
            q=add_noise(np.stack(q),.03,rng);panels[f'mix{alpha:.2f}']=dict(queries=q,target=np.array([i for i,j,k in pairs]),competitor=np.array([j for i,j,k in pairs]))
    for level in (.6,1.,1.5):panels[f'noise{level:.1f}']=dict(queries=add_noise(fr,level,rng),target=np.arange(len(fr)),competitor=None)
    for k,p in panels.items():
        score=cosmatrix(outer_full(p['queries']),z);pred=score.argmax(1);p['ref_pred']=pred
        if p['competitor'] is not None:
            v=np.arange(len(pred));p['ref_margin']=score[v,p['target']]-score[v,p['competitor']]
    return panels

def assess(m,fr,panels):
    z=m.encode(fr);need(z.shape==(len(fr),m.width),'fixed output width');out={}
    for k,p in panels.items():
        sco=cosmatrix(m.encode(p['queries']),z);pred=sco.argmax(1);target=p['target'];ref=p['ref_pred'];rr=dict(n=len(pred),target_correct=int(np.sum(pred==target)),reference_target_correct=int(np.sum(ref==target)),exact_outer_agreement=int(np.sum(pred==ref)),retains_reference_correct=int(np.sum((ref==target)&(pred==target))),pred=pred.tolist(),ref_pred=ref.tolist())
        if p['competitor'] is not None:
            v=np.arange(len(pred));margin=sco[v,target]-sco[v,p['competitor']];known=np.abs(p['ref_margin'])>1e-12
            rr.update(pairwise_sign_agreement=int(np.sum(known&(np.sign(margin)==np.sign(p['ref_margin'])))),pairwise_sign_den=int(np.sum(known)),reference_margin_median=float(np.median(p['ref_margin'])),candidate_margin_median=float(np.median(margin)),margin_mae=float(np.mean(abs(margin-p['ref_margin']))))
        out[k]=rr
    return dict(kernel=kernel_metrics(outer_full(fr),z),known_factor=conditioning(m,fr),collision=collision_metrics(m,fr),hash_exact=hash_exact(m,fr),challenge=out,output_sha=sha(z),cost=m.cost(fr))

def new_owners(name,assets,folder):
    if name=='native_c':
        out={}
        for s in (13843,13853):
            fr,info=reconstruct_c(s,assets,folder);out[f'owner{s}']=(fr,info)
        return out
    if name=='typed_hkb':
        out={}
        for s in (14087,14089):
            fr,pin,pins=typed_owner(s);out[f'owner{s}']=(fr,dict(body_sha=pin,pins=pins))
        return out
    return {f'{kind}{seed}':(synthetic(seed,kind=='shift'),dict(generator_seed=seed,support_shift=kind=='shift'))for kind,seed in (('stationary',14119),('stationary',14121),('shift',14123),('shift',14129))}

def trial(name,orig,assets,folder):
    fit=from_source(orig['sources']['fit']);cal=from_source(orig['sources']['cal']);owners=new_owners(name,assets,folder);data={}
    for i,(tag,(pool,info))in enumerate(owners.items()):
        g,meta=unique_gallery(pool,orig['seed']+700+i);p=challenge(g,meta,orig['seed']+800+i);data[tag]=(g,meta,p,pool,info)
    widths=[]
    for w in orig['widths']:
        alloc=w['allocation'];total=w['total_width'];c=w['candidates'];selected=w['selected_cal'];old_names=[selected['random'],selected['balanced'],'support','covariance','multi2','multi4','orthogonal','pca','flat_top']
        models={};results={};srcseed=orig['seed']+total*17+801
        for tag in old_names:
            k='random'if tag.startswith('random')else'balanced'if tag.startswith('balanced')else tag
            m,_=make_candidate(k,fit,alloc,c[tag]['seed'],steps=STEPS,restarts=RESTARTS);need(m.pin==c[tag]['model']['pin'],'original static FIT model reconstructed exactly')
            models[tag]=m;results[tag]=dict(seed=c[tag]['seed'],model=descriptor(m),original_static=True,fit_kernel=c[tag]['fit_kernel'],cal_kernel=c[tag]['cal_kernel'],held={})
        specs=[(f'injective_random{j}','injective_random',srcseed+j*101)for j in range(4)]+[(f'injective_balanced{j}','injective_balanced',srcseed+1001+j*101)for j in range(4)]+[(k,k,srcseed+2001+j*101)for j,k in enumerate(('support_injective','covariance_injective'))]
        for tag,k,s in specs:
            m,meta=make_candidate(k,fit,alloc,s,steps=STEPS,restarts=RESTARTS);models[tag]=m;results[tag]=dict(seed=s,model=descriptor(m),original_static=False,fit_info=meta,fit_kernel=kernel_metrics(outer_full(fit),m.encode(fit)),cal_kernel=kernel_metrics(outer_full(cal),m.encode(cal)),held={})
        picks={k:min((tag for tag in models if tag.startswith(k)),key=lambda tag:results[tag]['cal_kernel']['kernel_rel'])for k in ('injective_random','injective_balanced')}
        # All candidate variants preserved; no held selection by target labels.
        for tag,m in models.items():
            for owner,(fr,meta,p,_,_)in data.items():results[tag]['held'][owner]=assess(m,fr,p)
        widths.append(dict(total_width=total,allocation=alloc,original_cal_picks=selected,injective_cal_picks=picks,candidates=results))
        print(name,total,picks,flush=True)
    return dict(name=name,scope='independent new collision-test owner confirmation; original FIT CAL reused unchanged; no physical ticks',new_physical_ticks=0,original_fit_owner=orig['sources']['fit']['owner'],original_cal_owner=orig['sources']['cal']['owner'],
        new_owners={tag:dict(pool=pool.tolist(),gallery_meta=meta,gallery_h_sha=sha(fr),source_info=info,challenge_panels={k:dict(n=len(p['queries']),target=p['target'].tolist(),competitor=p['competitor'].tolist()if p['competitor'] is not None else None,queries_sha=sha(p['queries']),ref_pred=p['ref_pred'].tolist())for k,p in pp.items()})for tag,(fr,meta,pp,pool,info)in data.items()},widths=widths)

def summary(rows):
    out=[]
    for r in rows:
        rr=dict(name=r['name'],new_owners={k:{'gallery_meta':v['gallery_meta'],'challenge_n':{a:b['n']for a,b in v['challenge_panels'].items()}}for k,v in r['new_owners'].items()},widths=[])
        for w in r['widths']:
            c=w['candidates'];p=list(w['original_cal_picks'].values())+['support','covariance','multi2','multi4','orthogonal','pca','flat_top']+list(w['injective_cal_picks'].values())+['support_injective','covariance_injective']
            hh={owner:{tag:dict(kernel=c[tag]['held'][owner]['kernel'],known_factor=c[tag]['held'][owner]['known_factor'],hash_exact=c[tag]['held'][owner]['hash_exact'],cost=c[tag]['held'][owner]['cost'],nbytes=c[tag]['model']['nbytes'],challenge={k:{a:b for a,b in v.items()if a not in ('pred','ref_pred')}for k,v in c[tag]['held'][owner]['challenge'].items()})for tag in p}for owner in r['new_owners']}
            rr['widths'].append(dict(total_width=w['total_width'],original_cal_picks=w['original_cal_picks'],injective_cal_picks=w['injective_cal_picks'],fit_kernel={k:v['fit_kernel']['kernel_rel']for k,v in c.items()},cal_kernel={k:v['cal_kernel']['kernel_rel']for k,v in c.items()},held=hh))
        out.append(rr)
    return dict(domains=out,new_physical_ticks=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args();rows=[]
    for name in ('native_c','typed_hkb','structured_shift'):
        orig=json.loads(lzma.decompress((a.folder/f'collision_hash_evidence_{name}.json.xz').read_bytes()));r=trial(name,orig,a.assets,a.folder);rows.append(r)
        (a.folder/f'collision_hash_injective_evidence_{name}.json.xz').write_bytes(lzma.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),preset=6))
    (a.folder/'collision_hash_injective_evidence_summary.json').write_text(json.dumps(summary(rows),indent=2,allow_nan=False));print('complete',flush=True)
if __name__=='__main__':main()
