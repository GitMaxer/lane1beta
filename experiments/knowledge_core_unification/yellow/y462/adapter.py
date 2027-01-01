"""Disposable after-preparation probe: preserve stock CA3 and physical timing.
Source geometry is computed only after actual same-zone event-qualified field
recovery. No labels into route, no altered native full-vocab decoder.
"""
from contextlib import ExitStack
from functools import wraps
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import schedule,PacketPin
from experiments.knowledge_core_unification.yellow.y438.dose import quantize
from experiments.knowledge_core_unification.yellow.y440.exact import torch_adjust
from experiments.knowledge_core_unification.yellow.y456.lane import admit
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks

def enter(core,q,m,mp,chart,mode,log):
    """Return scoped _prepare_language_query replacement; caller owns exact rollback."""
    C=type(core);original=C._prepare_language_query;col=core.moe_cortex.columns;trees=[c.dendrite for c in col];cl=lambda:clocks(core)
    pin=PacketPin.capture(q,m);packet=q.validate(m);raw,scale=schedule(mp,q,m,pin=pin,dose=.9,actual_opportunities=np.asarray(mp.opportunities),mode='sham' if mode=='sham' else 'temporal');ds=[quantize(v.astype('f4'))[0] for v in raw]
    if mode=='stock':ds=[d*0 for d in ds]
    @wraps(original)
    def prep(self,prompt,qr,*a,**kw):
        if self is not core:return original(self,prompt,qr,*a,**kw)
        assert kw.get('query_preparation_mode','native')=='native';pin.verify(q,m);start=cl();rows=[[],[]];frames=[];step=core._cortical_step
        def stepfn(*a,**kw):
            o=step(*a,**kw)
            for f in o.zone_event_frames:
                ch=f.chemistry;frames.append(dict(tick=int(f.tick_id),active=list(map(int,f.active_zone_ids)),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),source=packed(f.mesh_final_source),chem=None if ch is None else dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()})))
            return o
        with ExitStack() as st:
            st.enter_context(scoped(core,'_cortical_step',stepfn))
            for z,t in enumerate(trees):
                c=mp.codecs[z];orig=t.step;c.verify(t)
                def dsfn(*a,_z=z,_t=t,_c=c,_orig=orig,**kw):
                    pin.verify(q,m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];delta=x.new_tensor(ds[_z][i]) if i<len(ds[_z]) else torch.zeros_like(x[0]);delta,info=torch_adjust(x,delta);y=x+delta.reshape(x.shape);r=dict(tick=cl(),index=i,raw_input=packed(x),delivered=packed(delta),realized=packed(y-x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),adjust_status=info)
                    o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));r.update(branch_v=packed(_t.branch_v),branch=packed(_t._last_branch_act),plateau=int((_t.plateau>0).sum()),integrated=packed(o));rows[_z].append(r);return o
                st.enter_context(scoped(t,'step',dsfn))
            kw=dict(kw,fast=False);native,poles,first=original(self,prompt,qr,*a,**kw)
        end=cl();assert end==(start[0]+len(frames),start[1]+len(frames));run=dict(source=packet.source_pin,source_address=list(q.address),field_sha=packet.h_sha,scale=scale,frames=frames,rows=rows,physical_ticks=len(frames),complete=all(len(rr)>=len(d) for d,rr in zip(ds,rows)))
        rec=admit(mp,trees,q,m,pin,run);exact=all(np.array_equal(np.frombuffer(bytes.fromhex(r['delivered']['data']),dtype=r['delivered']['dtype']),np.frombuffer(bytes.fromhex(r['realized']['data']),dtype=r['realized']['dtype'])) for rr in rows for r in rr)
        from dataclasses import asdict
        rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex();meta=None
        # Never pass an unqualified sidecar to decoder. Exact dose is a further
        # experimental admission constraint, not hidden tolerance.
        result=native
        if mode in ('event','neutral') and rec.status=='qualified_observation' and exact and len(poles)==1:
            result,meta=chart.transport(native,rec,m,q,pin,neutral=mode=='neutral')
        log.append(dict(mode=mode,prompt=prompt,stock_q=packed(native),actual_q=packed(result),native_poles=list(self.last_selected_ca3_pole_indices),receipt=rd,exact_realized=exact,transport=meta,run=run));return result,poles,first
    return scoped(C,'_prepare_language_query',prep)
