"""M122 first-wave shared physical spectral atlas capacity stress, 18 witnessed domains.
Chart pairs physically measured disjoint windows; activity annotation
selects source domain (not autonomous classification). Train participant
cohorts disjoint from chart fit/CAL and held. Six three-domain waves,
analytic chart guard, native inverse-physics solve at fixed 256/512 slots.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .goal_context_owner import Chart
from .lowrank_source_chart import fit_lowrank
from .shared_physical_atlas import fit_atlas
from .cue_grounded_refinement import relmse
from .local_dendritic_intervention import Receiver,interaction,unit
from .branch_local_credit import measured_voltage
from .compact_chart_guard import CompactChartGuard,compact_chart_guard,structural_chart_guard
from .protected_branch_solve import fit_protected_branch

def fit_chart(code,cache,fit,cal,width):
    def data(part):
        x=np.stack([cache[s,code]['signature'][0] for s in part]);y=np.stack([cache[s,code]['signature'][1] for s in part])
        if width==512:
            x=np.concatenate((x,np.stack([cache[s,code]['temporal'][0] for s in part])),axis=1)
            y=np.concatenate((y,np.stack([cache[s,code]['temporal'][1] for s in part])),axis=1)
        return x,y
    x,y=data(fit);q,z=data(cal);return fit_lowrank('observed',code,x,y,q,z,tuple(f'witnessed-{code}-{s}' for s in fit+cal))

def run(seed,width,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));fit=u[:12];cal=u[12:20];train=u[20:28];held=u[28:32]
    assert len(set(fit+cal+train+held))==32
    codes=list(PHRASES);rng.shuffle(codes);waves=[codes[i:i+3] for i in range(0,len(codes),3)]
    fitted={c:fit_chart(c,cache,fit,cal,width) for c in codes};charts={c:v[0] for c,v in fitted.items()};chart_cal={c:v[1] for c,v in fitted.items()};cues={c:unit(np.asarray(feature(n.views(tuple(n.ids(PHRASES[c]))),'position_map'))) for c in codes}
    rows={}
    for c in codes:
        rows[c]={}
        for part,people in (('train',train),('held',held)):
            pairs=[]
            for s in people:
                x=cache[s,c]['signature'][0];y=cache[s,c]['signature'][1]
                if width==512:x=np.r_[x,cache[s,c]['temporal'][0]];y=np.r_[y,cache[s,c]['temporal'][1]]
                pairs.append(dict(cue=cues[c],bound=charts[c].predict(x),teacher=y,code=c,source=s))
            rows[c][part]=pairs
    # Atlas and amplitude calibration have no future wave or HELD access.
    source=[]
    for c in waves[0]:
        for person in fit:
            x=cache[person,c]['signature'][0]
            if width==512:x=np.r_[x,cache[person,c]['temporal'][0]]
            source.append(charts[c].predict(x))
    a95=fit_atlas(source,seed,energy=.95);a99=fit_atlas(source,seed,energy=.999)
    first_train=[q for c in waves[0] for q in rows[c]['train']]
    scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in first_train],.90));rngseed=seed+118000
    def aff(q,z):return torch.from_numpy((12.*interaction(q['cue'],z,field_scale=scale)).astype(np.float32))[None,:]
    teacher=Receiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    for c in codes:
        for q in rows[c]['train']+rows[c]['held']:q['target']=measured_voltage(t,aff(q,q['teacher']))
    truth={}
    for c in codes:truth[c]=[teacher.episode(q['cue'],q['teacher'],ticks=16,field_scale=scale) for q in rows[c]['held']]
    physical=16*len(held)*len(codes);local=(len(train)+len(held))*len(codes);results={}
    for mode in ('raw','full','atlas_unbound','atlas95','atlas999','coordinate95'):
        def enc(c,z):
            if mode=='raw':return z
            if mode=='atlas_unbound':return a95.encode(z)
            if mode=='atlas95':return a95.encode(z,c)
            if mode=='atlas999':return a99.encode(z,c)
            if mode=='coordinate95':
                a=np.asarray(z,float).copy();k=a95.shared_rank
                # Fixed random shared coordinate subset, same rank, before
                # observing any domain (no spectral information).
                rr=np.random.default_rng(seed+122);perm=rr.permutation(width);a=a[perm]
                rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:coordinate:{c}'.encode()).digest()[:8],'little'));a[k:]=a[k:][rand.permutation(width-k)]*rand.choice((-1.,1.),size=width-k)
                return a
            rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:activity:{c}'.encode()).digest()[:8],'little'));return np.asarray(z)[rand.permutation(width)]*rand.choice((-1.,1.),size=width)
        rec=Receiver(width,rngseed);tree=rec.trees[1];seen=[];last={};track=[]
        for j,wave in enumerate(waves):
            new=[q for c in wave for q in rows[c]['train']];xs=[aff(q,enc(q['code'],q['bound'])) for q in new];ys=[q['target'] for q in new];w0=tree.w_syn.clone()
            old=[aff(q,enc(q['code'],q['bound'])) for c in seen for q in rows[c]['train']]
            sp=f'{seed}:{mode}:{j}'
            if seen:guard=structural_chart_guard(tree,old,[charts[c] for c in seen],lambda c,z:enc(c.goal,z),source_pin=sp)
            else:guard=CompactChartGuard(tree,[torch.zeros_like(xs[0])],source_pin=sp)
            ratios=[];available=[]
            for ix,_,q,_,_ in guard.parts:available.append(len(ix)-q.shape[0])
            for x in xs:
                a=b=0.
                for ix,_,q,_,_ in guard.parts:
                    v=x[0,ix].double();d=v-q.T@(q@v);a+=float(d@d);b+=float(v@v)
                ratios.append(a/max(b,1e-12))
            fit_result=fit_protected_branch(tree,xs,ys,guard,expected_source=sp);local+=fit_result['local_evals']
            assert torch.equal(w0[:,:64],tree.w_syn[:,:64]);exact=0;total=0;volts=[];hamming=[]
            for c in seen+wave:
                qrows=rows[c]['held'];pred=[rec.episode(q['cue'],enc(c,q['bound']),ticks=16,field_scale=scale) for q in qrows];physical+=16*len(pred)
                s=np.stack([z['spikes'] for z in pred]);m=np.stack([z['mesh'] for z in pred]);dig=(sha256(s.tobytes()).hexdigest(),sha256(m.tobytes()).hexdigest())
                if c in seen:exact+=int(dig==last[c]);total+=1
                last[c]=dig
                if c in wave:
                    volts.extend(float((measured_voltage(tree,aff(q,enc(c,q['bound'])))-q['target']).square().mean()) for q in qrows);local+=len(qrows)
                    hamming.append(float(np.mean(s!=np.stack([z['spikes'] for z in truth[c]]))))
            track.append(dict(wave=j,seen=len(seen),new_domains=len(wave),min_free_slots=min(available),free_slots=sum(available),ranks=guard.ranks(),null_mean=float(np.mean(ratios)),null_min=float(np.min(ratios)),old_domain_trace_exact=exact,old_domains=total,new_held_voltage_mse=float(np.mean(volts)),new_held_spike_hamming=float(np.mean(hamming)),fit=fit_result))
            seen+=wave
        results[mode]=track
    return dict(seed=seed,width=width,fit_participants=len(fit),cal_participants=len(cal),train_participants=len(train),held_participants=len(held),physical_ticks=physical,local_branch_ticks=local,chart_cal=chart_cal,atlas_fit_domains=waves[0],atlas95_rank=a95.shared_rank,atlas999_rank=a99.shared_rank,atlas95_energy=a95.fit_energy,atlas999_energy=a99.fit_energy,results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed,width in ((118101,256),(118111,512),(118131,512)):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,width,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        checkpoint=dict(scope='18 witnessed WISDM activity domains, disjoint measured windows, first-wave FIT-only shared spectral atlas + context-bound residual, fixed 256/512 width, equal rank coordinate control, no future amplitude calibration',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);checkpoint['complete']=False
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(checkpoint,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
    result=dict(scope='18 witnessed WISDM activity domains, disjoint measured windows, first-wave FIT-only shared spectral atlas + context-bound residual, fixed 256/512 width, equal rank coordinate control, no future amplitude calibration',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);result['complete']=True
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
