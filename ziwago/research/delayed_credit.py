"""V.18 bounded local eligibility and native delayed-DA research receipts.

No duplicate live eligibility reservoir: the native GenesisSynapse owns
its trace, clock and durable weight updates. The isolated window binds one
actual drive/neuron/error observation and one delayed native learning call.
The smooth block-sensitivity comparator is explicitly a mathematical model,
not a gradient of native hard spikes or a substitute for the native owner.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import weakref
import uuid
import torch
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

_ACTIVE=weakref.WeakKeyDictionary()


def _sha(obj):return data_sha256(export_runtime_tree(obj))


@dataclass(frozen=True)
class DelayedReceipt:
    window_nonce:str
    observation_sha256:str
    owner_sha256:str
    neuron_sha256:str
    eligibility_sha256:str
    delay_ticks:int


class NativeDelayedWindow:
    """One observation / one signed reward on a small isolated CPU synapse.

    This is not a global tick scheduler. During the explicitly silent local
    interval, only synaptic time advances, with no new teaching/weight decay;
    it does not assert that a full organism or neuron pool is asleep.
    Caller must not share this disposable owner with another writer.
    """
    def __init__(self,synapse,neurons):
        if (type(synapse) is not GenesisSynapse or type(neurons) is not USNeuronPool
                or synapse.w_slow.device.type!='cpu' or synapse.n_pre>32 or synapse.n_post>32
                or synapse.n_post!=neurons.n or neurons.cfg.stochastic is not False or not synapse.externally_clocked
                or not synapse.learning_enabled or bool(synapse.eligibility.count_nonzero())
                or synapse in _ACTIVE):raise ValueError('fresh bounded external-clock native owner required')
        self.syn=synapse;self.neurons=neurons;self.phase='new';self.ticks=0;self.receipt=None
        self._syn_sha=_sha(synapse);self._neuron_sha=_sha(neurons);self.observation=None;self._nonce=uuid.uuid4().hex
        _ACTIVE[synapse]=weakref.ref(self)

    def _guard(self,phase):
        if (self.phase!=phase or _ACTIVE.get(self.syn,lambda:None)() is not self
                or _sha(self.syn)!=self._syn_sha or _sha(self.neurons)!=self._neuron_sha):
            raise ValueError('stale or consumed native delayed-credit owner')

    def _refresh(self):self._syn_sha=_sha(self.syn);self._neuron_sha=_sha(self.neurons)

    def _rollback(self,snap,nsnap):
        if (load_runtime_tree(self.syn,snap,_reuse_current_tensors=True,_remove_missing_attributes=True) is not self.syn
                or load_runtime_tree(self.neurons,nsnap,_reuse_current_tensors=True,_remove_missing_attributes=True) is not self.neurons
                or _sha(self.syn)!=self._syn_sha or _sha(self.neurons)!=self._neuron_sha):
            raise RuntimeError('delayed-credit native rollback failed')

    @torch.no_grad()
    def observe(self,pre):
        self._guard('new')
        if (not isinstance(pre,torch.Tensor) or pre.shape!=(1,self.syn.n_pre) or pre.dtype!=torch.float32
                or pre.device.type!='cpu' or not bool(((pre==0)|(pre==1)).all()) or not bool(pre.any())):
            raise ValueError('real binary presynaptic event required')
        snap=export_runtime_tree(self.syn);nsnap=export_runtime_tree(self.neurons)
        try:
            drive=self.syn.drive(pre);zero=torch.zeros_like(drive)
            out=self.neurons.step(drive,zero,zero)
            self.syn.advance_time(s_pre=pre,s_post=out.s,decay_weights=False)
            self.syn.learn(out.error,pre,out.s,f_mod=.7,da_phasic=0.,dt=0.)
            if not bool(torch.isfinite(self.syn.eligibility).all()) or not bool(self.syn.eligibility.count_nonzero()):
                raise RuntimeError('native observation produced no eligibility')
            evidence=dict(pre=pre.detach().clone(),post=out.s.detach().clone(),error=out.error.detach().clone(),drive=drive.detach().clone(),
                          eligibility_sha256=data_sha256(self.syn.eligibility))
            ident=data_sha256(evidence)
        except BaseException:
            self._rollback(snap,nsnap);raise
        self.ticks=1;self.phase='observed';self.observation=ident;self._refresh()
        return {**evidence,'observation_sha256':ident,'local_clock_ticks':self.ticks}

    @torch.no_grad()
    def wait(self,delay_ticks):
        self._guard('observed')
        if type(delay_ticks) is not int or not 0<=delay_ticks<=1000:raise ValueError('bounded integer local delay required')
        snap=export_runtime_tree(self.syn);nsnap=export_runtime_tree(self.neurons);w=self.syn.w.clone();elig=self.syn.eligibility.clone()
        try:
            for _ in range(delay_ticks):self.syn.advance_time(decay_weights=False)
            if not torch.equal(self.syn.w,w):raise RuntimeError('silent interval changed weights')
            expected=elig*math.exp(-delay_ticks/1000.)
            if not torch.allclose(self.syn.eligibility,expected,rtol=3e-5,atol=1e-8):raise RuntimeError('silent eligibility clock mismatch')
        except BaseException:
            self._rollback(snap,nsnap);raise
        self.ticks+=delay_ticks;self.phase='ready';self._refresh()
        self.receipt=DelayedReceipt(self._nonce,self.observation,self._syn_sha,self._neuron_sha,data_sha256(self.syn.eligibility),delay_ticks)
        return self.receipt

    @torch.no_grad()
    def reward(self,receipt,da):
        self._guard('ready')
        if (type(receipt) is not DelayedReceipt or receipt!=self.receipt or type(da) not in (int,float)
                or not math.isfinite(da) or not -1<=da<=1):raise ValueError('invalid delayed reward receipt or signed DA')
        snap=export_runtime_tree(self.syn);nsnap=export_runtime_tree(self.neurons);w=self.syn.w.clone();elig=self.syn.eligibility.clone()
        pre=torch.zeros(1,self.syn.n_pre);post=torch.zeros(1,self.syn.n_post)
        clock_owned=[getattr(self.syn,k).clone() for k in ("z_pre","z_post","spine_age","u_syn")]
        try:
            self.syn.learn(post,pre,post,f_mod=.7,da_phasic=float(da),dt=0.)
            delta=self.syn.w-w
            if (not torch.isfinite(delta).all() or bool(delta[~self.syn.mask].count_nonzero())
                    or not torch.equal(self.syn.eligibility,elig) or _sha(self.neurons)!=self._neuron_sha
                    or any(not torch.equal(v,getattr(self.syn,k)) for v,k in zip(clock_owned,("z_pre","z_post","spine_age","u_syn")))):
                raise RuntimeError('native delayed reward duplicated event or invalid contact update')
        except BaseException:
            self._rollback(snap,nsnap);raise
        self.phase='consumed';self._refresh()
        return dict(delta=delta,eligibility=elig,reward=float(da),local_clock_ticks=self.ticks,
                    native_teaching_calls=1,owner_after_sha256=self._syn_sha,release_permitted=False)


def smooth_sensitivity(weights,inputs,readout,target,*,leak,block_size):
    """Block-local online sensitivity for h'=tanh((leak I+W)h+x).

    W is a supplied detached contact matrix. Every edge retains sensitivities
    only inside its postsynaptic block, size b×n×n (vs n^3 full RTRL).
    Full block n exactly recovers smooth BPTT, NOT hard-spike gradients.
    """
    n=weights.shape[0]
    if (weights.shape!=(n,n) or inputs.ndim!=2 or inputs.shape[1]!=n or readout.shape!=(n,)
            or type(block_size) is not int or block_size<1 or n%block_size or not 0<=leak<=1
            or not torch.isfinite(weights).all() or not torch.isfinite(inputs).all() or not torch.isfinite(readout).all()):
        raise ValueError('invalid smooth trace geometry')
    w=weights.double();x=inputs.double();b=readout.double();a=w+leak*torch.eye(n,dtype=torch.float64)
    h=torch.zeros(n,dtype=torch.float64);groups=n//block_size
    trace=torch.zeros(groups,block_size,block_size,n,dtype=torch.float64)
    for event in x:
        new=torch.tanh(a@h+event);d=1-new.square()
        for g in range(groups):
            lo=g*block_size;hi=lo+block_size
            # [state k, edge post i, edge pre j]; sum over within-block state
            propagated=torch.einsum('kl,lij->kij',a[lo:hi,lo:hi],trace[g])
            direct=torch.eye(block_size,dtype=w.dtype)[:,:,None]*h[None,None,:]
            trace[g]=d[lo:hi,None,None]*(propagated+direct)
        h=new
    signal=b@h-float(target);grad=torch.empty_like(w)
    for g in range(groups):
        lo=g*block_size;hi=lo+block_size
        grad[lo:hi]=signal*torch.einsum('k,kij->ij',b[lo:hi],trace[g])
    return grad,float(signal.square()/2),trace.numel()*trace.element_size()


def smooth_bptt(weights,inputs,readout,target,*,leak):
    w=weights.detach().double().clone().requires_grad_(True);h=torch.zeros(len(w),dtype=w.dtype)
    a=w+leak*torch.eye(len(w),dtype=w.dtype)
    for event in inputs.double():h=torch.tanh(a@h+event)
    loss=(readout.double()@h-float(target)).square()/2
    return torch.autograd.grad(loss,w)[0].detach(),float(loss.detach())
