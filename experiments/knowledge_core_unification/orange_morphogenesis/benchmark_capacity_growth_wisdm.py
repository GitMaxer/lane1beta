"""M119 conditional afferent growth on WISDM six-wave capacity stress.
Known witnessed chart selector, not automatic categories. Once current
base null-energy is exhausted, freeze base; allocate a zero-initial
256 residual segment for each new wave, at most five segments.
Old narrow route unchanged, only active extra segment receives drive.
Matched duplicate vs temporal source predicted view. No Mesh readout.
"""
import argparse,json
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import numpy as np
import torch
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_wisdm_capacity_waves import fit_chart
from .local_dendritic_intervention import Receiver,interaction,unit
from .branch_local_credit import measured_voltage
from .compact_chart_guard import CompactChartGuard,compact_chart_guard
from .protected_branch_solve import fit_protected_branch
from .layered_dendrite import grow_native

@torch.no_grad()
def episode(rec,tree,cue,x,ticks=16):
    rec.trees[1]=tree;rec.reset();before=rec.theta();s=[];m=[];q=torch.from_numpy((12.*unit(cue)).astype(np.float32))[None,:]
    for i in range(ticks):
        gates=[t.step(v,sp) for t,v,sp in zip(rec.trees,(q,x),rec.spikes)];rec.spikes=[p.step(.8*g,rec.zero,rec.zero).s for p,g in zip(rec.pools,gates)]
        f=rec.mesh.integrate(torch.stack(rec.spikes),torch.tensor([.5,.5]),None,i);s.append(torch.stack(rec.spikes).numpy().copy());m.append(f.activity.numpy().copy())
    assert before==rec.theta();return np.stack(s),np.stack(m)

def run(seed,cache,users,n):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));fit=u[:12];cal=u[12:20];train=u[20:28];held=u[28:32];codes=list(PHRASES);rng.shuffle(codes);waves=[codes[i:i+3] for i in range(0,len(codes),3)]
    charts={c:fit_chart(c,cache,fit,cal,256) for c in codes};fine={c:fit_chart(c,cache,fit,cal,512) for c in codes};cues={c:unit(np.asarray(feature(n.views(tuple(n.ids(PHRASES[c]))),'position_map'))) for c in codes};rows={}
    for c in codes:
        rows[c]={}
        for part,people in (('train',train),('held',held)):
            pairs=[]
            for s in people:
                x=cache[s,c]['signature'][0];y=cache[s,c]['signature'][1];detail=fine[c].predict(np.r_[x,cache[s,c]['temporal'][0]])[256:]
                pairs.append(dict(cue=cues[c],bound=charts[c].predict(x),teacher=y,extra=detail,code=c,source=s))
            rows[c][part]=pairs
    alltrain=[q for c in codes for q in rows[c]['train']];scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in alltrain],.90));scale2=max(1e-12,float(np.quantile([np.linalg.norm(q['extra']) for q in alltrain],.90)));rngseed=seed+118000
    def enc(c,z):
        rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:activity:{c}'.encode()).digest()[:8],'little'));return np.asarray(z)[rand.permutation(256)]*rand.choice((-1.,1.),size=256)
    def aff(q,z):return torch.from_numpy((12.*interaction(q['cue'],z,field_scale=scale)).astype(np.float32))[None,:]
    def extra(q,mode):
        z=q['extra'] if mode=='temporal' else q['bound'];v=unit(enc(q['code'],z));a=6.*min(np.linalg.norm(q['extra'])/scale2,1.);return torch.cat((aff(q,enc(q['code'],q['bound'])),torch.from_numpy((a*v).astype(np.float32))[None,:]),dim=1)
    teacher=Receiver(256,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(256/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    for c in codes:
        for q in rows[c]['train']+rows[c]['held']:q['target']=measured_voltage(t,aff(q,q['teacher']))
    truth={c:[episode(teacher,t,q['cue'],aff(q,q['teacher'])) for q in rows[c]['held']] for c in codes};physical=16*len(held)*len(codes);local=(len(train)+len(held))*len(codes);results={}
    for mode in ('fixed','temporal','duplicate'):
        rec=Receiver(256,rngseed);base=rec.trees[1];seen=[];base_seen=[];last={};track=[];banks={};routes={};growth_started=False
        for j,wave in enumerate(waves):
            new=[q for c in wave for q in rows[c]['train']];xs=[aff(q,enc(q['code'],q['bound'])) for q in new];ys=[q['target'] for q in new];source=f'{seed}:{j}:{mode}'
            old=[aff(q,enc(q['code'],q['bound'])) for c in base_seen for q in rows[c]['train']]
            guard=compact_chart_guard(base,old,[charts[c] for c in base_seen],lambda c,z:enc(c.goal,z),source_pin=source) if base_seen else CompactChartGuard(base,[torch.zeros_like(xs[0])],source_pin=source)
            ratios=[];free=sum(len(ix)-q.shape[0] for ix,_,q,_,_ in guard.parts)
            for x in xs:
                a=b=0.
                for ix,_,q,_,_ in guard.parts:
                    v=x[0,ix].double();d=v-q.T@(q@v);a+=float(d@d);b+=float(v@v)
                ratios.append(a/max(b,1e-12))
            ratio=float(np.mean(ratios));grow=mode!='fixed' and (growth_started or (bool(base_seen) and (ratio<.10 or free<=25)))
            if grow:
                growth_started=True
                if len(banks)>=5:raise AssertionError('predeclared bounded growth budget exceeded')
                d=grow_native(base,seed+119000+j);xx=[extra(q,mode) for q in new];g=CompactChartGuard(d,[torch.zeros_like(xx[0])],source_pin=source,protected_prefix=320);f=fit_protected_branch(d,xx,ys,g,expected_source=source);local+=f['local_evals']
                assert torch.equal(d.w_syn[:,:320],base.w_syn);banks[j]=d
                for c in wave:routes[c]=j
            else:
                f=fit_protected_branch(base,xs,ys,guard,expected_source=source);local+=f['local_evals'];base_seen+=wave
                for c in wave:routes[c]=None
            exact=0;total=0;volts=[];hamming=[]
            for c in seen+wave:
                route=routes[c];d=base if route is None else banks[route];qrows=rows[c]['held']
                def x(q):return aff(q,enc(c,q['bound'])) if route is None else extra(q,mode)
                pred=[episode(rec,d,q['cue'],x(q)) for q in qrows];physical+=16*len(pred);s=np.stack([z[0] for z in pred]);m=np.stack([z[1] for z in pred]);dig=(sha256(s.tobytes()).hexdigest(),sha256(m.tobytes()).hexdigest())
                if c in seen:exact+=int(dig==last[c]);total+=1
                last[c]=dig
                if c in wave:
                    volts.extend(float((measured_voltage(d,x(q))-q['target']).square().mean()) for q in qrows);local+=len(qrows);hamming.append(float(np.mean(s!=np.stack([z[0] for z in truth[c]]))))
            track.append(dict(wave=j,seen=len(seen),growth=grow,segments=len(banks),allocated_rich_slots=256*(1+len(banks)),active_rich_slots=256*(2 if grow else 1),free_base_slots=free,base_null_mean=ratio,old_domain_trace_exact=exact,old_domains=total,new_held_voltage_mse=float(np.mean(volts)),new_held_spike_hamming=float(np.mean(hamming)),fit=f));seen+=wave
        results[mode]=track
    return dict(seed=seed,width=256,physical_ticks=physical,local_branch_ticks=local,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (118101,118121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users,Native(a.assets,seed));out.append(z);print(z,flush=True)
        checkpoint=dict(scope='known WISDM witnessed domain conditional growth under prespecified rank/gradient complement threshold, frozen base and current active segment only; logical slots not RSS',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);checkpoint['complete']=False
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(checkpoint,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
    result=dict(scope='known WISDM witnessed domain conditional growth under prespecified rank/gradient complement threshold, frozen base and current active segment only; logical slots not RSS',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,assets=ASSETS,panels=out);result['complete']=True
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
