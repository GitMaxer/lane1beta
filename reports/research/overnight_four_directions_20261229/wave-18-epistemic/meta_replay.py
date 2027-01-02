"""Native MetaHead shadow local replay of actually captured persistent/GW frames."""
import copy,torch,math
from probe import sha

def softsign(error,scale):
    if not math.isfinite(error) or not math.isfinite(scale) or error<0 or scale<=0:raise ValueError('invalid physical error scale')
    return error/(scale+error)
def state(m):return dict(w_out=sha(m.w_out),b_out=sha(m.b_out),hstate=sha(m.h_state),err_hist=list(m.err_hist),conf_hist=list(m.conf_hist))
def step(m,x,scale,normalized,learn,reward=0.):
    available=bool(x.get('measurement_available',False));error=softsign(max(0.,x['raw_total']),scale) if normalized and available else x['clipped'];effective_learn=bool(learn and (not normalized or available))
    z=m.step(torch.tensor(x['broadcast'],dtype=torch.float32),[torch.tensor(y,dtype=torch.float32) for y in x['content']],error,reward=reward,learn=effective_learn)
    h=m.h_state;pre=(h/max(1.,float(h.norm())))@m.w_out.t()+m.b_out
    return dict(error=error,confidence=float(z.confidence),predicted_loss=float(z.predicted_loss),epistemic=float(z.epistemic),pre_logit_after=float(pre[0]),learn=learn,effective_learn=effective_learn,measurement_available=available,w_out=sha(m.w_out),b_out=sha(m.b_out),hstate=sha(m.h_state))
def replay(initial,rows,scale,normalized):
    m=copy.deepcopy(initial);records=[]
    for x in rows:
        y=step(m,x,scale,normalized,x['learn'],x['reward']);y['tick']=x['tick'];records.append(y)
        if not normalized:
            assert all(y[k]==x[k] for k in ('w_out','b_out','hstate','confidence','predicted_loss','epistemic')),(x['tick'],y,x)
    return m,dict(normalized=normalized,final=state(m),rows=records)
def evaluate_frames(trained,events,scale,normalized):
    m=copy.deepcopy(trained);rows=[]
    for x in events:
        z=step(m,x['meta_phys'],scale,normalized,False);z.update(tick=x['tick'],phase=x['phase']);rows.append(z)
    return rows
