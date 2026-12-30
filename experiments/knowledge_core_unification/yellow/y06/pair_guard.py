"""Local partner-contrast protection on top of Y05 STOP protection.
No external decoder fit, no direct output steering or hidden held examples.
"""
from __future__ import annotations
import math
from pathlib import Path
import hashlib
import torch
import projector_guard as pg
from fresh_source_alias_capture import tensor

MODES=('pair_guard','pair_mass_sham')
PARENT_SHA='de9b3a00a0130b8a37d740c44c25a70d7e26c08a3fadf46d2c64b4dd024c1d7b'

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def anchor(source):
    parts=source.split('-');req(len(parts)==4 and parts[0]in ('A','B')and parts[1]in ('0','1','2','3')and parts[3]=='train','invalid actual source lesson key');return parts[1]

class PairGuard(pg.Guard):
    def __init__(self,mode,emit):
        req(mode in MODES and hashlib.sha256(Path(pg.__file__).read_bytes()).hexdigest()==PARENT_SHA,'exact Y05 guard and mode')
        super().__init__('stop_guard',emit);self.mode=mode
    def __call__(self,weights,features,error,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and weights is loop.w_projector and self.scope.active and kw.get('optimizer')=='sgd'and kw.get('weight_decay')==0.0,'unbound or non-SGD native projector')
        req(math.isfinite(gain)and gain>0 and features.ndim==1 and len(error)==weights.shape[1]and bool(torch.isfinite(error).all()),'native CE call')
        target=c['target'];col=loop.token_to_col[target];eos=loop.token_to_col[50256]
        req(float(error[col])>0 and int((error>0).sum())==1,'actual native teacher error')
        role=c['role'];req(role in ('ONSET','STOP'),'fixed one-token lesson position')
        source=c['lesson_id'].split('-',2)[2];g=anchor(source)
        if role=='STOP':
            eligible=list(self.bank.items());rival=eos;projection='stop_guard'
        else:
            # Select only prior scored ONSET observations of another target under the same authoritative anchor.
            eligible=[(k,v)for k,v in self.bank.items()if anchor(k)==g and v[1]!=target]
            rival=col;projection='stop_guard'if self.mode=='pair_guard'else'mass_sham'
        prior=[v[0]for _,v in eligible];targets=[loop.token_to_col[v[1]]for _,v in eligible]
        z,mathrow=pg.directions(features,prior,projection)
        def margins():
            if not prior:return torch.empty(0,dtype=torch.float64)
            X=torch.stack(prior).double();diff=(weights[:,targets].double()-weights[:,rival:rival+1].double()).T;return (X*diff).sum(dim=1)
        before=margins();out=self.original(weights,z,error,gain,**kw);after=margins();drift=after-before
        if projection=='stop_guard'and len(prior):req(float(drift.abs().max())<=3e-5*max(1.,float(before.abs().max())),'represented context/STOP protection failed')
        self.emit(dict(stage='pair_guard',mode=self.mode,role=role,source=source,anchor_group=g,lesson_id=c['lesson_id'],target=target,ticks=list(c['ticks']),teacher_w_before=c['w_before'],feature=tensor(features),projected=tensor(z),native_error_sha=pg.sha(error),gain=float(gain),native_error_norm=float(error.double().norm()),protected=[dict(source=k,feature_sha=pg.sha(v[0]),target=v[1],error_target=float(error[loop.token_to_col[v[1]]]),error_rival=float(error[rival]))for k,v in eligible],rival_token=50256 if role=='STOP'else target,prior_margins=before.tolist(),after_margins=after.tolist(),margin_drift=drift.tolist(),native_update_norm=out[0],native_applied_norm=out[1],math=mathrow,projection=projection,execution_permitted=False))
        if role=='ONSET':self.bank[source]=(features.detach().clone(),target);req(len(self.bank)<=pg.CAP,'bounded causal ONSET bank')
        return out
