"""Independent explicit-source context switch. Two fit, two cal, two held cues."""
import numpy as np
from ..vsa2_stage6.physical import reference_memory,learn,score
from ...global_merge.native_memory_response import code,interact
from .mesh import TickModel,scope,aggregate

CUES=(
 'Identify what charge means in the following case.',
 'Describe the sense of charge in this record.',
 'Which usage of charge is relevant to the observation?',
 'Resolve the meaning attached to charge.',
 'What interpretation does this charge have in the documented case?',
 'Determine the sense of charge in the current record.',
)

def run(s):
    c=s.c;records,_,_=reference_memory(s.seed);z=np.stack([code(a) for a,b in records])
    q=[c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in CUES]
    panel=np.stack([[interact(x,v,.65) for v in z] for x in q])
    def inputs(i,j):return [panel[i,(j+2)%3]]*3+[panel[i,j]]*6
    def trial(i,j,name,model=None):
        from contextlib import nullcontext
        sc=None if model is None else scope(c,name,model,j)
        _,es,_,_,rr=s.trial(inputs(i,j),'switch:'+name,f'{i}:{j}',scope=sc)
        x=np.stack([e['mesh'].detach().cpu().numpy().ravel() for e in es])
        return x,{} if rr is None else aggregate(rr)
    fit=[trial(i,j,'fit')[0] for i in (0,1) for j in range(3)]
    y=np.tile(np.arange(3),2).tolist();model=TickModel(fit,y)
    read=learn(np.stack([v[3:].ravel() for v in fit]),y)
    def panel_run(indices,name):
        xs=[];metrics=[]
        for i in indices:
            for j in range(3):
                x,r=trial(i,j,name,model);xs.append(x[3:].ravel());metrics.append(r)
        stats=score(read,np.stack(xs),y);stats={k:v for k,v in stats.items() if k not in ('predictions','margins')}
        out={k:float(sum(v[k] for v in metrics)) for k in metrics[0] if k!='max_mass_error'}
        out['max_mass_error']=max(v['max_mass_error'] for v in metrics);out['diagnostic']=stats
        out['positive_episodes']=sum(v['semantic_gain']>1e-8 for v in metrics)
        print(s.seed,'switch',name,indices,out,flush=True)
        return out
    cal={a:panel_run((2,3),a) for a in ('stock','aligned')}
    b,x=cal['stock'],cal['aligned'];allowed=x['diagnostic']['correct']>b['diagnostic']['correct'] and x['diagnostic']['wrong']<=b['diagnostic']['wrong'] and x['positive_episodes']>=2 and x['semantic_gain']>1e-8 and x['effective_ticks']>0
    held={a:panel_run((4,5),a) for a in ('stock','physical','aligned','slot_sham')}
    return dict(cal=cal,held=held,selected_policy='aligned' if allowed else 'stock',reference_only=True,fit_exposures=6,cal_exposures=12,held_exposures=24)
