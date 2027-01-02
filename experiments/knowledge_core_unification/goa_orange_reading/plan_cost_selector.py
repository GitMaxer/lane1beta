"""R19 detached advisory cost model. Never issues a native read or authority."""
from __future__ import annotations
from dataclasses import dataclass
import math,time
import numpy as np

ARMS=('direct','hybrid','full','energy16','energy32','pca16','pca32')
POLICIES=('simple','fixed_direct','fixed_full','fixed_hybrid','fixed_energy','model_no_profile','model_profile')

@dataclass(frozen=True)
class Workload:
    pages:int
    width:int
    selected_fraction:float
    runs:float
    threshold:float
    reads:int
    memory_cap:int
    def __post_init__(self):
        if type(self.pages)is not int or self.pages<1 or type(self.width)is not int or self.width<64 or type(self.reads)is not int or self.reads<1 or type(self.memory_cap)is not int or self.memory_cap<1:raise ValueError('typed workload dimensions/budget')
        if not math.isfinite(self.selected_fraction)or not 0<self.selected_fraction<=1 or not math.isfinite(self.runs)or self.runs<1 or not math.isfinite(self.threshold)or not -1<=self.threshold<=1:raise ValueError('typed selected scope/threshold')

def width_of(mode):
    return int(mode[-2:])if mode.startswith(('energy','pca'))else None

def retained_upper(mode,n,width,pair_dims=None):
    if mode=='direct':return 0
    if mode=='hybrid':return n*(64*4+12)
    if mode=='full':return n*(width*4+6*12)
    if mode not in ARMS:raise ValueError('unknown exact reader plan')
    if pair_dims is None:
        # Stock layout allocates exactly width-64 across three pairs.
        # All benchmark widths >=256 and pair widths >=32.
        q,r=divmod(width-64,3);pair_dims=tuple(q+(i<r)for i in range(3))
    m=width_of(mode)
    return n*(64*4+12)+sum(n*(min(m,d)*4+20)+2*d for d in pair_dims)

def scratch_scale(n,width):return 4*n*width+8*width*width+65536

def setup_features(n,width):return np.array([math.log(n),math.log(width/256.)],np.float64)

def query_features(w,mode,profile=None):
    x=[math.log(w.pages*w.selected_fraction+1.),math.log(w.width/256.),math.log(w.runs+1.),w.selected_fraction,w.threshold,max(0.,w.threshold-.7)]
    if profile is not None and width_of(mode) is not None:
        k=str(width_of(mode));x.extend([profile['fractions'][k]['coord'],profile['fractions'][k]['pca']-profile['fractions'][k]['coord']])
    return np.asarray(x,np.float64)

def _fit(xs,ys,ridge=1.):
    x=np.stack(xs).astype(np.float64);y=np.maximum(np.asarray(ys,np.float64),1e-6)
    if not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('nonfinite development cost')
    mean=x.mean(0);sd=np.maximum(x.std(0),1e-8);z=np.column_stack([np.ones(len(x)),(x-mean)/sd])
    reg=np.eye(z.shape[1])*ridge;reg[0,0]=0.;coef=np.linalg.solve(z.T@z+reg,z.T@np.log(y))
    pred=np.exp(z@coef);ratio=y/pred
    return dict(mean=mean.tolist(),sd=sd.tolist(),coef=coef.tolist(),lower=float(min(1.,np.quantile(ratio,.1))),upper=float(max(1.,np.quantile(ratio,.9))),samples=len(y),dev_median_abs_rel=float(np.median(np.abs(pred-y)/y)))

def _predict(f,x):
    z=(np.asarray(x)-np.asarray(f['mean']))/np.asarray(f['sd'])
    log=float(np.dot(np.r_[1.,z],np.asarray(f['coef'])))
    if not np.isfinite(log)or abs(log)>40:raise ValueError('cost prediction outside supported finite range')
    p=float(np.exp(log));return p,p*f['lower'],p*f['upper']

def fit_models(panels):
    """Fit only development panels. Memory envelope is a measured proxy."""
    models={};profile_ratios=[]
    for p in panels:profile_ratios.append(p['profile']['peak_bytes']/(8*p['width']**2+65536))
    for mode in ARMS:
        sx=[];sy=[];qx=[];qy=[];px=[];scratch=[]
        for p in panels:
            n,D=p['pages'],p['width'];a=p['arms'][mode];sx.append(setup_features(n,D));sy.append(a['setup_cpu_ms'])
            scratch.append(max(max(0,a['setup_peak_bytes']-a['retained_bytes']),max(v['query_peak_bytes']for v in a['regimes'].values()))/scratch_scale(n,D))
            for key,reg in p['regimes'].items():
                w=Workload(n,D,reg['selected_fraction'],reg['runs'],reg['threshold'],1,1)
                qx.append(query_features(w,mode));px.append(query_features(w,mode,p['profile']));qy.append(a['regimes'][key]['mean_query_cpu_ms'])
        models[mode]=dict(setup=_fit(sx,sy),query=_fit(qx,qy),query_profile=_fit(px,qy),scratch_ratio=1.25*max(scratch))
    return dict(arms=models,profile_peak_ratio=1.25*max(profile_ratios),dev_pages_range=[min(p['pages']for p in panels),max(p['pages']for p in panels)],dev_widths=sorted({p['width']for p in panels}))

def memory_estimate(model,mode,w):
    retained=retained_upper(mode,w.pages,w.width)
    return int(math.ceil(retained+model['arms'][mode]['scratch_ratio']*scratch_scale(w.pages,w.width)))

def estimated_feasible(model,w):
    return tuple(m for m in ARMS if memory_estimate(model,m,w)<=w.memory_cap)

def simple_choice(feasible,w):
    f=set(feasible)
    if w.reads<=4 and 'direct'in f:return 'direct'
    if w.threshold>=.85 and 'hybrid'in f:return 'hybrid'
    if w.runs<=1.000001 and 'full'in f:return 'full'
    for m in ('energy32','energy16','hybrid','direct'):
        if m in f:return m
    return None

def fixed_choice(policy,feasible):
    order={'fixed_direct':('direct',),'fixed_full':('full','direct'),'fixed_hybrid':('hybrid','direct'),'fixed_energy':('energy32','energy16','hybrid','direct')}[policy]
    return next((m for m in order if m in feasible),None)

def should_profile(model,w,feasible=None):
    f=set(estimated_feasible(model,w)if feasible is None else feasible)
    peak=math.ceil(model['profile_peak_ratio']*(8*w.width*w.width+65536))
    return w.reads>=16 and w.threshold<.85 and any(m in f for m in ('pca16','pca32'))and any(m in f for m in ('energy16','energy32'))and not('full'in f and w.runs<=1.000001)and peak<=w.memory_cap

def predicted_cost(model,w,mode,profile=None):
    a=model['arms'][mode];p=_predict(a['setup'],setup_features(w.pages,w.width))
    q=_predict(a['query_profile']if profile is not None else a['query'],query_features(w,mode,profile))
    return tuple(x+w.reads*y for x,y in zip(p,q))

def recommend(model,w,profile=None,use_profile=True):
    """Advisory only; profile is separately measured source-side data.

    Never issues an activation, prepared object, score or source receipt.
    If no source profile was supplied, no profiled prediction is used.
    """
    st=time.process_time_ns();feasible=estimated_feasible(model,w);simple=simple_choice(feasible,w)
    requested=bool(use_profile and should_profile(model,w,feasible))
    used=bool(requested and profile is not None and profile['peak_bytes']<=w.memory_cap)
    pcost=float(profile['cpu_ms'])if used else 0.
    if simple is None:return dict(choice=None,simple=None,reason='no explicit feasible plan',profile_requested=requested,profile_used=used,predictions={})
    # Outside measured size/width support still report advisory predictions,
    # but do not switch on an extrapolated cost estimate.
    supported=model['dev_pages_range'][0]<=w.pages<=model['dev_pages_range'][1] and w.width in model['dev_widths']
    predictions={m:predicted_cost(model,w,m,profile if used else None)for m in feasible}
    simple_pred=predicted_cost(model,w,simple,None)
    candidate=min(feasible,key=lambda m:(predictions[m][0],ARMS.index(m)));pr=predictions[candidate]
    spent=(time.process_time_ns()-st)/1e6
    nominal_gain=(simple_pred[0]-(pr[0]+pcost+spent))/simple_pred[0]
    guard=supported and candidate!=simple and nominal_gain>.15 and pr[2]+pcost+spent<.98*simple_pred[1]
    return dict(choice=candidate if guard else simple,simple=simple,candidate=candidate,reason='conservative predicted gain'if guard else 'retain explicit policy / insufficient measured advantage',
                switched=guard,supported=supported,profile_requested=requested,profile_used=used,predictions={m:list(v)for m,v in predictions.items()},simple_prediction=list(simple_pred),predicted_nominal_gain=float(nominal_gain))

def gated_advice(model,w,gate,profile=None):
    """Public research advisory honoring frozen independent CAL decision.

    Never authorizes execution. If CAL failed, no model plan is returned as
    an eligible recommendation and no profile is requested by this wrapper.
    The explicit simple option and no-profile predictions are diagnostic.
    """
    if not isinstance(gate,dict) or type(gate.get('enabled')) is not bool:raise ValueError('typed independent CAL gate required')
    if not gate['enabled']:
        raw=recommend(model,w,use_profile=False)
        return dict(advice_only=True,cal_enabled=False,recommended_plan=None,explicit_simple=raw['simple'],
                    hypothetical_no_profile_choice=raw['choice'],profile_requested=False,predictions=raw['predictions'],
                    reason='independent CAL gate failed; abstain from model selection')
    raw=recommend(model,w,profile=profile,use_profile=True)
    return dict(advice_only=True,cal_enabled=True,recommended_plan=raw['choice'],explicit_simple=raw['simple'],profile_requested=raw['profile_requested'],
                predictions=raw['predictions'],reason=raw['reason'])
