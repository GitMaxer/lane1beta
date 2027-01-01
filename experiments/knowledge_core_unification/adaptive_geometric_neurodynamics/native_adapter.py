"""Opt-in AGN-to-physical DendriticTree branch-contact seam.

No existing native source, parameter, hook registration, checkpoint or default
is altered persistently. Only the exact disposable Flat owner is scoped. A
7x64 logical frame is transported through its own disjoint physical contacts;
native basal FF, apical/hippocampal path, thresholds, seven-branch cascade,
plateaus, chemistry, neuron step, route selection and clock remain authoritative.

The native tree currently has 64 afferents TOTAL across all seven branches,
not seven independent 64D physical inputs. ContactProjector is a lossy chart
into that existing mask. The scope does not access HKB/SLL/decoder or Mesh
readout. It is an isolated physical perturbation, not language qualification.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from functools import wraps
from hashlib import sha256
from time import perf_counter_ns

import numpy as np


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().contiguous().numpy()
    a = np.array(value, copy=True)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite actual event')
    return a


def digest(value):
    x=np.ascontiguousarray(array(value)); h=sha256()
    h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    return h.hexdigest()


def l2(value):
    return float(np.linalg.norm(np.asarray(value,dtype=np.float64)))


def contact_mask(tree):
    """Use the tree's REAL afferent ownership, not a synthetic branch map."""
    if (tree.k,tree.d)!=(7,64):
        raise ValueError('native AGN v1 requires 7-branch/64-afferent tree')
    m=array(tree.mask)
    if m.shape!=(64,) or m.dtype.kind not in 'iu' or np.any(m<0) or np.any(m>=7):
        raise ValueError('invalid native contact ownership')
    result=np.arange(7)[:,None]==m[None,:]
    if np.any(~result.any(axis=1)):
        raise ValueError('native empty branch: no complete seven-lane transport')
    return result


def matched_addition(base, wanted, typed, flat, mask, *, fraction=.25):
    """Realize same non-amplifying contact L2 dose as matched flat/typed.

    This is comparison calibration: common dose = min(||typed||,||flat||,
    ||wanted||, fraction*||native base||). All shapes and native-mask supports
    are checked before addition. No near-zero source is amplified. Actual
    representable FP32 addition, not requested delta, is returned for credit.
    Batch-one physical owner is intentionally mandatory in this first audit.
    """
    if not 0 <= fraction <= .5:
        raise ValueError('bounded relative perturbation')
    x=np.asarray(base)
    if x.shape not in ((64,), (1,64)) or x.dtype not in (np.float32,np.float64) or not np.isfinite(x).all():
        raise ValueError('finite native batch-one afferent required')
    m=np.asarray(mask)
    if m.shape!=(7,64) or m.dtype != np.bool_ or not np.all(m.sum(axis=0)==1) or np.any(~m.any(axis=1)):
        raise ValueError('native disjoint complete branch mask required')
    mats=[]
    for q in (wanted,typed,flat):
        a=np.asarray(q,np.float64)
        if a.shape!=(7,64) or not np.isfinite(a).all() or np.any(a[~m]!=0):
            raise ValueError('finite branch-local contact values required')
        mats.append(a)
    own,tc,fc=mats
    wn,tn,fn=map(l2,mats); cap=fraction*l2(x); dose=min(wn,tn,fn,cap)
    if not np.isfinite([wn,tn,fn,cap]).all():
        raise ValueError('nonfinite contact-norm candidate')
    candidate=(own.sum(axis=0)*(dose/wn)).astype(x.dtype) if wn>1e-12 and dose>1e-12 else np.zeros(64,x.dtype)
    y=(x+candidate.reshape(x.shape)).astype(x.dtype)
    delivered=(y-x).reshape(64)
    actual=m*delivered[None,:]
    # Tiny representable nonzero contacts may disappear; report actual only.
    if not np.isfinite(y).all() or l2(actual)>dose+1e-6*max(1.,l2(x)):
        raise RuntimeError('physical cast exceeded dose bound')
    return y,actual,dict(raw_typed_norm=tn,raw_flat_norm=fn,raw_wanted_norm=wn,
                         cap=cap,matched_requested=dose,delivered_norm=l2(actual),
                         delivered_contacts=int(np.count_nonzero(actual)),
                         per_branch_contacts=np.count_nonzero(actual,axis=1).tolist(),
                         native_norm=l2(x),relative_norm=l2(actual)/l2(x) if l2(x)>0 else 0.)


def _clip(x):
    x=float(x)
    if not np.isfinite(x): raise ValueError('nonfinite native chemistry')
    return float(np.clip(x,0.,1.))


def _chemistry(owner, cid, learning):
    """Actual exposure-time chemistry, no writes or synthetic permission."""
    from .conductance import ChemistrySample
    ch=owner.chemistry; col=owner.moe_cortex.columns[cid]
    # Native transmitter concentrations in [0,2]; fraction pools in [0,1].
    # f_mod is the current native chemical bundle in the cortical context;
    # experimental learning permission is distinct from frozen stock writer.
    v=col._mod_ctx
    return ChemistrySample(atp=_clip(ch.zone_atp[cid]),ado=_clip(ch.zone_ado[cid]),
        da=_clip(float(ch.s.da)/2.),ach=_clip(float(ch.s.ach)/2.),
        f_mod=max(0.,float(v.get('f_mod',0.))),awake=bool(ch.is_awake and ch.phase=='awake'),
        learning=bool(learning))


class BranchAdapter:
    """External AGN owner-local controller; exact native calls only in scope."""
    def __init__(self, owner, *, mode, seed, contact_budget=64, fraction=.25):
        from .contact_transport import ContactProjector
        from .conductance import AGDConductance
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
        if not isinstance(owner,ZiwagoPureSynapticDialogueOrganismV14):
            raise TypeError('exact actual Flat owner required')
        if mode not in ('disabled','flat','typed','adaptive'):
            raise ValueError('unsupported native AGN arm')
        if not isinstance(contact_budget,int) or isinstance(contact_budget,bool) or not 1<=contact_budget<=64:
            raise ValueError('bounded contact budget')
        if not 0 <= fraction <= .5:
            raise ValueError('bounded relative dose')
        self.owner=owner; self.mode=mode; self.fraction=fraction; self.budget=contact_budget
        self.trees=tuple(c.dendrite for c in owner.moe_cortex.columns)
        self.masks=tuple(contact_mask(t) for t in self.trees)
        self.chart=tuple(ContactProjector(m,seed=seed+cid) for cid,m in enumerate(self.masks))
        self.controller=(tuple(AGDConductance(m) for m in self.masks) if mode=='adaptive' else ())
        self.frame=None; self.learning=False; self.pending={}; self.last=[]; self.learned=[]
        self._active=False; self._tick_before=None

    @property
    def parameter_digest(self):
        s=sha256(b'agn-native-adapter-v1')
        for c in self.controller: s.update(c.digest.encode())
        return s.hexdigest()

    def begin(self, frame, *, learning=False):
        if self.pending or self._tick_before is not None:
            raise RuntimeError('previous actual event has not been settled')
        if self.mode!='disabled':
            # AGNEncoder emits immutable logical source values. Copy/hash
            # upfront; active lane IDs are never used as target spike labels.
            v=array(frame.current if hasattr(frame,'current') else frame.values)
            active=tuple(frame.active)
            if v.shape!=(7,64) or len(active)!=7 or not np.all((np.asarray(active)==0)|(np.asarray(active)==1)):
                raise ValueError('actual AGN frame [7,64] required')
            if np.any(v[~np.asarray(active,bool)]!=0):
                raise ValueError('inactive AGN lane leaked current')
            self.frame=(v,active,digest(v))
        else: self.frame=None
        self.learning=bool(learning) and self.mode=='adaptive'
        self._tick_before=int(self.owner.chemistry.tick)
        self.last=[];self.learned=[]

    def _invoke(self, cid, tree, original, x_in, soma_spikes, apical_potential, dt, kwargs):
        if self._tick_before is None:
            raise RuntimeError('admit source before every actual physical tick')
        tick=int(self.owner.moe_cortex.global_clock_tick)
        if tick!=self._tick_before+1 or tick!=int(self.owner.chemistry.tick) or cid in self.pending:
            raise RuntimeError('not exactly one causal native branch call per active zone')
        current_mask=contact_mask(tree)
        if not np.array_equal(current_mask,self.masks[cid]):
            raise RuntimeError('native physical branch ownership changed')
        begin=perf_counter_ns()
        base=array(x_in); w=array(tree.w_syn); m=current_mask
        if w.shape!=(7,64) or base.shape not in ((64,),(1,64)):
            raise ValueError('native physical ABI changed')
        # Exposure-time measured chemistry and actual native W, before any
        # soma event; no native W is modified by this adapter.
        ch=_chemistry(self.owner,cid,self.learning)
        want=np.zeros_like(w,dtype=np.float32)
        meta=dict(raw_typed_norm=0.,raw_flat_norm=0.,raw_wanted_norm=0.,cap=self.fraction*l2(base),
                  matched_requested=0.,delivered_norm=0.,delivered_contacts=0,
                  per_branch_contacts=[0]*7,native_norm=l2(base),relative_norm=0.)
        delivered=np.zeros((7,64),np.float32)
        source_sha=None; source_active=[]; op=0; projection_ns=0
        sent=x_in
        if self.mode!='disabled':
            import torch
            v,active,source_sha=self.frame
            source_active=list(map(bool,active))
            chart=self.chart[cid]; pstart=perf_counter_ns()
            e=np.full(7,ch.atp*(1.-ch.ado) if ch.awake else 0.,np.float64)
            # Both matched geometries use same native contact chart, same
            # admissible lane mask and same maximum contact budget.
            typed=chart.project(v,mode='balanced',active=active,energy=e,budget=self.budget)
            flat=chart.project(v,mode='flat',active=active,energy=e,budget=self.budget)
            want=(flat.branch_values if self.mode=='flat' else typed.branch_values)
            if self.mode=='adaptive':
                want=self.controller[cid].modulate(want)
            y,delivered,meta=matched_addition(base,want,typed.branch_values,flat.branch_values,m,fraction=self.fraction)
            sent=torch.as_tensor(y.copy(),device=x_in.device,dtype=x_in.dtype)
            # Assert actual tensor cast/address matches the recorded geometry.
            actual=array(sent)-base
            delivered=m*actual.reshape(1,64)
            if l2(delivered)>meta['cap']+1e-6*max(1.,l2(base)):
                raise RuntimeError('native delivered perturbation escaped bound')
            meta.update(delivered_norm=l2(delivered),delivered_contacts=int(np.count_nonzero(delivered)),
                        per_branch_contacts=np.count_nonzero(delivered,axis=1).tolist(),
                        relative_norm=l2(delivered)/max(l2(base),1e-30))
            op=typed.multiply_adds+flat.multiply_adds # includes diagnostic dose calibration work
            projection_ns=perf_counter_ns()-pstart
        # Original real dynamics execute once: no stand-ins for branch/soma.
        t0=perf_counter_ns()
        out=original(tree,sent,soma_spikes,apical_potential=apical_potential,dt=dt,**kwargs)
        native_ns=perf_counter_ns()-t0
        activity=array(tree._last_branch_act); voltage=array(tree.branch_v)
        plateau=array(tree.plateau)>0; predicted=array(tree._last_somatic_pred)
        # Audit reconstructed raw pre-cascade branch projection, not claimed
        # as a native telemetry tensor; actual post-cascade states below.
        raw_base=(base.reshape(-1,64)@(w*m).T).reshape(7)
        raw_presented=(array(sent).reshape(-1,64)@(w*m).T).reshape(7)
        row=dict(zone=cid,tick=tick,source=source_sha,active_lanes=source_active,
                  chemistry=asdict(ch),mask_sha=digest(m),native_weight_sha=digest(w),
                  contact_ownership_counts=m.sum(axis=1).tolist(),
                  afferent_sha=digest(base),presented_sha=digest(sent),
                  delivered=delivered.tolist(),base_raw_projection=raw_base.tolist(),
                  presented_raw_projection=raw_presented.tolist(),
                  branch_activity=activity.tolist(),branch_voltage=voltage.tolist(),
                  plateau=plateau.tolist(),predicted_soma=predicted.tolist(),
                  tree_conductance=array(out).tolist(),
                  native_tree_ns=native_ns,contact_projection_ns=projection_ns,
                  adapter_total_ns=perf_counter_ns()-begin,
                  projection_multiply_adds=op,**meta)
        self.pending[cid]=(row,delivered,w,activity,plateau,predicted,ch)
        return out

    @contextmanager
    def scope(self, *, disposable=False):
        if disposable is not True or self._active:
            raise ValueError('exclusive paused disposable owner scope required')
        from ziwago.core.dendrite import DendriticTree
        # Native rollback may reconstruct individual tree object identities.
        # Re-admit live trees only if their physical mask/column ownership is exact.
        current=tuple(c.dendrite for c in self.owner.moe_cortex.columns)
        if len(current)!=len(self.masks) or any(
                not np.array_equal(contact_mask(t),m) for t,m in zip(current,self.masks)):
            raise RuntimeError('restored native physical branch ownership mismatch')
        self.trees=current
        if any(type(t) is not DendriticTree for t in self.trees):
            raise TypeError('exact expected native DendriticTree ABI required')
        method=DendriticTree.step; ids={id(t):cid for cid,t in enumerate(self.trees)}
        if hasattr(method,'_agn_scope'):
            raise RuntimeError('another AGN scope already owns process class seam')
        @wraps(method)
        def scoped(tree,x_in,soma_spikes,apical_potential=None,dt=1.,**kw):
            cid=ids.get(id(tree))
            if cid is None or self.owner.moe_cortex.columns[cid].dendrite is not tree:
                return method(tree,x_in,soma_spikes,apical_potential=apical_potential,dt=dt,**kw)
            return self._invoke(cid,tree,method,x_in,soma_spikes,apical_potential,dt,kw)
        scoped._agn_scope=True
        DendriticTree.step=scoped;self._active=True
        try: yield self
        finally:
            DendriticTree.step=method;self._active=False

    def finish(self, out):
        """Settle only after exact actual native soma events were observed."""
        tick=int(self.owner.chemistry.tick)
        if self._tick_before is None or tick != self._tick_before+1 or tick!=self.owner.moe_cortex.global_clock_tick:
            raise RuntimeError('actual tick did not commit exactly +1')
        frames=tuple(out.zone_event_frames)
        if len(frames)!=1 or int(frames[0].tick_id)!=tick:
            raise RuntimeError('actual single physical event frame required')
        active=tuple(map(int,out.active_expert_ids))
        if set(active)!=set(self.pending):
            raise RuntimeError('dendritic receipt coverage differs from actual route')
        for cid in active:
            row,delivered,w,activity,plateau,predicted,ch=self.pending[cid]
            post=array(frames[0].spikes_by_zone[cid])
            if not np.array_equal(post,array(self.owner.moe_cortex.columns[cid]._last_s)):
                raise RuntimeError('native soma ownership identity mismatch')
            row.update(soma_spikes=post.tolist(),spike_count=int(np.count_nonzero(post)))
            if self.mode=='adaptive' and self.learning:
                c=self.controller[cid]
                # No target token, no new event invented from branch activity;
                # actual same-tick physiological residual settles local credit.
                receipt=c.observe(tick,delivered,w,activity,plateau,post,predicted,ch,remember=True)
                update=c.settle(receipt,current_tick=tick,confirmed=True,local=True,confidence=1.)
                self.learned.append(dict(zone=cid,tick=tick,**asdict(update)))
            self.last.append(row)
        self.pending.clear();self._tick_before=None
        return self.last,self.learned
