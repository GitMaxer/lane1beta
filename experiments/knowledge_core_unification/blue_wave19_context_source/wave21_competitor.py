"""Wave21D — local ONSET competitor-focused W credit with matched L2 dose.

No change to prediction, SLL receipt, native local transpose representation
credit, free vocabulary or STOP. Only the final legal W update's error vector
is redistributed, with actual competing *previously taught* tokens selected
from the full-vocab native probability error. In each changed update the
rank-one W dose is matched to stock for the actual read; cross-run cumulative
physical dose is measured separately. Candidate experimental hook only.
"""
import argparse,contextlib,json,math,weakref
from pathlib import Path
from functools import wraps
import torch
import ziwago.cortex.spiking_language as sl
from . import wave21_native
from ..blue_wave18_ca3_source_gate.gate import require

MODES=('stock','hardest','runner_up')

def redistribute(error,seen,target,mode,*,strength=.65,margin=.1):
    require(mode in MODES and error.ndim==1 and torch.isfinite(error).all(),'finite full-vocab error')
    require(type(target)is int and 0<=target<error.numel() and 0<strength<1 and margin>=0,'bounded credit policy')
    if mode=='stock':return error,dict(status='stock')
    # The positively reinforced column is the real native teacher only.
    positive=int(torch.count_nonzero(error>0))
    if positive!=1 or int(error.argmax())!=target:return error,dict(status='native_error_unqualified')
    previous=sorted(t for t in seen if t!=target and 0<=t<error.numel())
    if len(previous)<2:return error,dict(status='insufficient_observed_competitors')
    actual=int(error.argmin());p_target=max(1e-30,1.-float(error[target]));p_rival=max(1e-30,-float(error[actual]));gap=math.log(p_target/p_rival)
    if actual not in previous or gap>margin:return error,dict(status='no_observed_hard_competitor',gap=gap,actual=actual)
    other=[t for t in previous if t!=actual];runner=min(other,key=lambda t:(float(error[t]),t));rival=actual if mode=='hardest'else runner
    pair=torch.zeros_like(error);pair[target]=1.;pair[rival]=-1.
    proposed=(1-strength)*error+strength*pair;pre=float(error.norm());post=float(proposed.norm())
    require(pre>0 and post>0,'nonzero legal update');out=proposed*(pre/post)
    return out,dict(status='redistributed',actual=actual,used=rival,gap=gap,target=target,stock_error_norm=pre,candidate_error_norm=float(out.norm()),sum=float(out.sum()),negative_prob=p_rival)

@contextlib.contextmanager
def scoped(mode,path):
    require(mode in MODES,'candidate mode');original_learn=sl.SpikingLanguageLoop.learn;original_update=sl._update_projector;seen=weakref.WeakKeyDictionary();stack=[]
    with path.open('w')as stream:
        @wraps(original_learn)
        def learn(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            record=seen.setdefault(self,set());phase=bool(getattr(cortical_out,'language_onset',False));target=self.token_to_col.get(int(target_token));stack.append((self,phase,target,record))
            try:
                result=original_learn(self,cortical_out,target_token,token_ids,task_modulation,modulators)
                if phase and target is not None and result.get('updated'):record.add(target)
                return result
            finally:stack.pop()
        @wraps(original_update)
        def update(weights,features,error,gain,**kw):
            if not stack:return original_update(weights,features,error,gain,**kw)
            self,phase,target,record=stack[-1]
            if weights is not self.w_projector:return original_update(weights,features,error,gain,**kw)
            if phase and target is not None and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.:
                new,info=redistribute(error,record,target,mode)
            else:new,info=error,dict(status='stop_or_optimizer_not_qualified')
            r=original_update(weights,features,new,gain,**kw)
            stream.write(json.dumps(dict(info,phase=phase,teacher=None if target is None else int(self.token_ids[target]),actual_read_norm=float(features.norm()),gain=float(gain),applied=float(r[1]),expected_stock_rank1=float(features.norm()*error.norm())*float(gain),candidate_raw=float(r[0])),allow_nan=False,separators=(',',':'))+'\n');stream.flush()
            return r
        sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
        try:yield
        finally:sl.SpikingLanguageLoop.learn=original_learn;sl._update_projector=original_update

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--credit',type=Path,required=True);p.add_argument('--mode',choices=MODES,default='hardest');p.add_argument('--gate-only',action='store_true');a=p.parse_args()
    with scoped(a.mode,a.credit):wave21_native.run(a.seed,a.assets,a.out,a.trace,balanced=True,gate_only=a.gate_only)
