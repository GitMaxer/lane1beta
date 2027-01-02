"""Independent physical AGN component qualification, no Flat receiver/decoder.
Exact upstream AGN encoder/contact chart/local credit, actual native tree,
neuron and MESH. Deterministic fixtures; no target in learning. Digest-only
source provenance and aggregate held structural readouts; no raw output.
"""
from __future__ import annotations
import argparse,hashlib,inspect,itertools,json,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from blue_contact_native.upstream.agn import AGNEncoder
from blue_contact_native.upstream.contact_transport import ContactProjector
from blue_contact_native.upstream.conductance import AGDConductance,ChemistrySample
from blue_contact_native.upstream.native_adapter import contact_mask
from ziwago.config import USNeuronCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

T=8; N=128; C=8; BUDGET=64; MODES=('stock','flat','frozen','learned','shuffled')

def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def arr(x):return x.detach().cpu().numpy().copy()

def panel(seed):
    rng=np.random.default_rng(seed+101);codes=unit(rng.normal(size=(C,64))).astype(np.float32)
    allkeys=list(itertools.permutations(range(C),3)); rng.shuffle(allkeys);held=[];reserved=set()
    for k in allkeys:
        h=(k[1],k[0],k[2])
        if k not in reserved and h not in reserved:
            held.extend([k,h]);reserved.update([k,h])
        if len(held)==48:break
    training=[k for k in allkeys if k not in reserved][:96]
    fit=[k for k in allkeys if k not in reserved and k not in training][:96]
    assert not(set(training)&set(fit) or set(training)&set(held) or set(fit)&set(held))
    assert all(len({x[b] for x in fit})==C for b in range(3))
    return codes,training,fit,held

class Source:
    def __init__(self,seed,mask): self.enc=AGNEncoder(seed+910);self.chart=ContactProjector(mask,seed+21);self.mask=mask
    def frame(self,codes,key):
        f=self.enc.encode(tuple(codes[i] for i in key));base=unit(codes[list(sorted(key))].sum(0)).astype(np.float32)
        t=self.chart.project(f.current,mode='balanced',active=f.active,budget=BUDGET).branch_values
        p=self.chart.project(f.current,mode='flat',active=f.active,budget=BUDGET).branch_values
        # All allowable learned multipliers >= .5; this conservative common
        # physical dose never amplifies the weakest permissible correction.
        dose=min(.25*float(np.linalg.norm(base.astype(np.float64))),.49*float(np.linalg.norm(t.astype(np.float64))),.49*float(np.linalg.norm(p.astype(np.float64))))
        if dose<=1e-10:raise RuntimeError('unqualified zero contact dose')
        return base,t,p,dose

def realize(base,matrix,dose,mask):
    if np.any(matrix[~mask]!=0):raise RuntimeError('nonexistent contact')
    v=np.asarray(matrix,np.float64);n=float(np.linalg.norm(v));
    if dose>n+1e-9:raise RuntimeError('amplified correction')
    y=(base+(v.sum(0)*(dose/n)).astype(np.float32)).astype(np.float32);actual=mask*(y-base)[None,:]
    measured=float(np.linalg.norm(actual.astype(np.float64)));err=abs(measured-dose)
    if err>1e-6 or err/max(dose,1e-30)>1e-5:raise RuntimeError('contact dose unmatched')
    return y,actual,measured

def trace_tree(tree,x,s,a):
    """Observe exact raw_branch_in local at native source line, no rewrite."""
    if sys.gettrace() is not None:raise RuntimeError('trace already owned')
    fn=tree.step;raw=inspect.unwrap(fn);lines,start=inspect.getsourcelines(raw);markers=[start+i for i,v in enumerate(lines) if v.strip()=='n_branch_in = raw_branch_in']
    if len(markers)!=1:raise RuntimeError('changed native raw projection marker')
    out=[];code=raw.__code__
    def local(frame,event,arg):
        if event=='line' and frame.f_lineno==markers[0]:out.append(arr(frame.f_locals['raw_branch_in']))
        return local
    def global_(frame,event,arg):return local if event=='call' and frame.f_code is code and frame.f_locals.get('self') is tree else None
    sys.settrace(global_)
    try:g=fn(x,s,apical_potential=a)
    finally:sys.settrace(None)
    if len(out)!=1:raise RuntimeError('actual native projection not observed')
    return g,out[0]

class Tissue:
    def __init__(self,seed,batch):
        self.tree=DendriticTree(N,64,n_branch=7,seed=seed+11);self.tree.reset_state(batch)
        self.pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));self.pool.reset_state(batch)
        self.mesh=CorticalSynapticMesh(1,N,seed=seed+41);self.batch=batch;self.clock=0
        self.s=torch.zeros(batch,N);self.z=torch.zeros_like(self.s)
    def tick(self,x,*,trace=True):
        self.clock+=1
        if trace:g,proj=trace_tree(self.tree,x,self.s,self.pool.v_a)
        else:g=self.tree.step(x,self.s,apical_potential=self.pool.v_a);proj=None
        # Component operating point uses ordinary unmodified tree tonic and
        # ordinary native 1.5 tonic current, no additional FF/CA3 channel.
        out=self.pool.step(g,self.z,self.z,i_ext=torch.full_like(self.z,1.5));self.s=out.s
        frame=self.mesh.integrate(self.s[None],torch.ones(1),None,self.clock)
        return out,dict(raw=proj,branch=arr(self.tree._last_branch_act),g=arr(g),error=arr(out.s-self.tree._last_somatic_pred),margin=arr(out.v_s_pre_reset-out.theta_eff),spikes=arr(out.s),mesh=arr(frame.activity))

def want(source,mode,typed,flat,controller,sham):
    if mode=='flat':return flat
    if mode=='learned':return controller.modulate(typed)
    if mode=='shuffled':return typed*sham
    return typed

@torch.no_grad()
def train(seed,codes,keys,source,learning=True):
    ctrl=AGDConductance(source.mask);before=ctrl.parameters.copy();updates=Counter();clock=0;doses=[];err=[];spikes=0;changed_max=0
    for k in keys:
        tissue=Tissue(seed,1);base,typed,flat,dose=source.frame(codes,k)
        for _ in range(T):
            clock+=1;y,delivered,actual=realize(base,ctrl.modulate(typed),dose,source.mask);doses.append(abs(actual-dose));energy=float(tissue.pool.energy.mean());out,trace=tissue.tick(torch.from_numpy(y.copy())[None],trace=False)
            # Actual component ATP sampled before exposure; remaining chemistry
            # is a fixed fixture permission, not a trained organism's chemistry.
            sample=ChemistrySample(atp=energy,ado=0.,da=.5,ach=.5,f_mod=1.,awake=True,learning=learning)
            receipt=ctrl.observe(clock,delivered,arr(tissue.tree.w_syn),arr(tissue.tree._last_branch_act),arr(tissue.tree._last_on).astype(bool),arr(out.s),arr(tissue.tree._last_somatic_pred),sample,remember=True)
            u=ctrl.settle(receipt,current_tick=clock,confirmed=True,local=True);updates[u.status]+=1;changed_max=max(changed_max,u.changed_contacts);err.append(receipt.soma_abs_residual);spikes+=int(torch.count_nonzero(out.s))
    after=ctrl.parameters.copy();rng=np.random.default_rng(seed+518);sham=ctrl.multipliers.copy()
    for b in range(7):
        ids=np.flatnonzero(source.mask[b]);sham[b,ids]=sham[b,rng.permutation(ids)]
    return ctrl,sham,dict(ticks=clock,updates=dict(updates),max_contacts_changed=changed_max,changed_params=int(np.count_nonzero(before!=after)),parameter_delta_norm=float(np.linalg.norm(after-before)),dose_error=max(doses),mean_abs_local_residual=float(np.mean(err)),spikes=spikes)

@torch.no_grad()
def evaluate(seed,codes,keys,source,mode,controller,sham):
    tissue=Tissue(seed,len(keys));xs=[];actuals=[];target=[];input_hash=[]
    for k in keys:
        base,t,p,dose=source.frame(codes,k)
        if mode=='stock':y=base;actual=0.
        else:y,_,actual=realize(base,want(source,mode,t,p,controller,sham),dose,source.mask)
        xs.append(y);actuals.append(actual);target.append(dose);input_hash.append(sha(y))
    X=torch.from_numpy(np.stack(xs));series={}
    for t in range(T):
        out,r=tissue.tick(X)
        for name,val in r.items():series.setdefault(name,[]).append(val.copy())
    data={name:np.stack(val,axis=1) for name,val in series.items()};data['contact']=np.stack(xs)[:,None,:]
    return data,np.asarray(actuals),np.asarray(target),input_hash

def separation(data,fit,held):
    """Offline probe only. All held combos disjoint from both training+fit.
    No readout changes native physiology/learning. Pair identity separation
    and FIT-only role-content centroids are not language generation.
    """
    y=np.asarray(fit);h=np.asarray(held);n=len(fit);out={}
    for key,x in data.items():
        x=x.reshape(len(x),-1).astype(np.float64);a=x[:n];b=x[n:]
        # Center FIT-only common baseline; no held-fitted normalization.
        mu=a.mean(0);a=unit(a-mu);bn=unit(b-mu)
        prot=np.array([unit(np.array([a[y[:,role]==c].mean(0) for c in range(C)])) for role in range(3)])
        pred=(np.einsum('md,rcd->mrc',bn,prot)).argmax(-1)
        d=np.linalg.norm(b[::2]-b[1::2],axis=1)
        out[key]=dict(held_pairs=len(d),distinct_pairs=int((d>1e-7).sum()),bitwise_distinct_pairs=sum(not np.array_equal(u,v) for u,v in zip(b[::2],b[1::2],strict=True)),pair_l2_median=float(np.median(d)),role_correct=int((pred==h).sum()),role_total=int(h.size),combo_exact=int(np.all(pred==h,axis=1).sum()),held_combos=len(h),unique_held=len({sha(row) for row in b}))
        if key=='spikes':out[key]['held_spikes']=int(np.count_nonzero(b));out[key]['held_eventful']=int(np.any(b!=0,axis=1).sum())
    return out

def collision(seed):
    """Find distinct representable contacts with exact fixed projection.
    Search a prospective null direction; verify actual raw trace, no downstream
    output used in search and no equality tolerances for the collision.
    """
    tissue=Tissue(seed,2);w=tissue.tree.w_syn;mask=contact_mask(tissue.tree);g=np.random.default_rng(seed+923)
    base=torch.from_numpy(unit(g.normal(size=64)).astype(np.float32));orig=(base[None]@(w*torch.from_numpy(mask)).T)[0]
    found=None
    for b in range(7):
        ids=np.flatnonzero(mask[b]);
        for i,j in itertools.combinations(ids,2):
            wi,wj=float(w[b,i]),float(w[b,j]);
            if abs(wi*wj)<1e-8:continue
            for scale in (.001,.01,.03,.1):
                x=base.clone();x[i]+=wj*scale;x[j]-=wi*scale
                for _ in range(128):
                    q=(x[None]@(w*torch.from_numpy(mask)).T)[0]
                    if torch.equal(q,orig) and not torch.equal(x,base):found=x.clone();break
                    sign=1. if (orig[b]-q[b])*wj>0 else -1.
                    x[j]=torch.nextafter(x[j],torch.tensor(math.copysign(float('inf'),sign)))
                if found is not None:break
            if found is not None:break
        if found is not None:break
    if found is None:return dict(found=False,physical_ticks=0)
    X=torch.stack([base,found]);matches=Counter();contact_l2=float(torch.linalg.vector_norm(X[0]-X[1]))
    for _ in range(T):
        _,r=tissue.tick(X)
        if not np.array_equal(r['raw'][0],r['raw'][1]):raise RuntimeError('actual projection collision not reproducible')
        for name,val in r.items():matches[name]+=np.array_equal(val[0],val[1])
    return dict(found=True,distinct_contact_l2=contact_l2,physical_ticks=T,sample_ticks=2*T,exact_equal_ticks=dict(matches))

@torch.no_grad()
def run(seed):
    torch.set_num_threads(1);torch.manual_seed(seed);codes,trainkeys,fit,held=panel(seed);probe=Tissue(seed,1);mask=contact_mask(probe.tree);source=Source(seed,mask)
    native_w=sha(arr(probe.tree.w_syn));ctrl,sham,learning=train(seed,codes,trainkeys,source);frozen_ctrl,_,frozen_train=train(seed,codes,trainkeys,source,learning=False);params=ctrl.digest;assert not frozen_train['changed_params'] and frozen_train['ticks']==learning['ticks']
    keys=fit+held;results={};dose={};target={};hashes={}
    for mode in MODES:
        data,actual,desired,h=evaluate(seed,codes,keys,source,mode,ctrl,sham);results[mode]=separation(data,fit,held);dose[mode]=actual;target[mode]=desired;hashes[mode]=h
    if ctrl.digest!=params or native_w!=sha(arr(Tissue(seed,1).tree.w_syn)):raise RuntimeError('frozen held parameter changed')
    # Exact same ordered clock/inputs controls; stock intentionally zero AGN dose.
    common=np.stack([dose[m] for m in MODES[1:]]);desired=target['learned'];err=np.ptp(common,axis=0);matched=err<=1e-6
    if not matched.all():raise RuntimeError('strict paired measured contact tolerance failed')
    assert all(target[m].tobytes()==desired.tobytes() for m in MODES)
    col=collision(seed)
    return dict(seed=seed,scope='actual DendriticTree/USNeuronPool/MESH component; no Flat/receiver/language; deterministic synthetic direct sources',native_weight_sha=native_w,source_sha=sha(codes),mask_counts=mask.sum(1).tolist(),train=len(trainkeys),fit=len(fit),held=len(held),clock_per_window=T,training=learning,frozen_training=frozen_train,eval=dict(arms=results,dose_pairs=len(keys),dose_matched=int(matched.sum()),max_measured_dose_error=float(err.max()),dose_min=float(desired.min()),dose_max=float(desired.max()),dose_relative_max=float((err/desired).max()),held_duplicate_stock_contacts=sum(hashes['stock'][len(fit)+i]==hashes['stock'][len(fit)+i+1] for i in range(0,len(held),2))),collision=col,component_sample_ticks=learning['ticks']+frozen_train['ticks']+len(MODES)*len(keys)*T+col.get('sample_ticks',0),component_step_calls=learning['ticks']+frozen_train['ticks']+len(MODES)*T+col.get('physical_ticks',0))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.seed),indent=2,allow_nan=False))
