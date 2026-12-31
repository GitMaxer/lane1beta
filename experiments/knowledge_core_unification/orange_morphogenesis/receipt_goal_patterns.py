"""M86 receipt-qualified physical candidate with a frozen 64D cue per desired
state. Distinct participants for state FIT/CAL, transition FIT/CAL,
actual physical teacher TRAIN and held. No held label used for admission.
"""
import numpy as np
from .benchmark_hapt_directed_roles import STATES,SYN
from .benchmark_hapt_goal_context import STATES0,GOALS,classify
from .benchmark_hapt_effects import vector
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_scope_operator import NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify
from .cue_grounded_refinement import relmse
from .benchmark_hapt_effects import HAPT_SHA
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .goal_field_receipt import admit,resolve
def patterns(seed,width,mode,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:6],'state_cal':u[6:10],'trans_fit':u[10:15],'trans_cal':u[15:18],'train':u[18:23],'held':u[23:]};names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    memo={};cache={};evidence=[]
    for s in u:
        for a,pair in STATES.items():
            r=events[s,a];b=r['before'];q=r['after'];bv=np.asarray(vector(b,b,width,'boundary_state'));av=np.asarray(vector(q,b,width,'boundary_state'));cache[s,a]=dict(pair=pair,before=bv,after=av,delta=av-bv,geometry=state_feature(b,'gravity_dynamic'))
    def cue(word,part):
        key=tuple(n.ids(word))
        if key not in memo:memo[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(memo[key]+.25*nu)
    geom={s:[] for s in STATES0};raw={s:[] for s in STATES0};lex={s:[] for s in STATES0}
    for p in parts['state_fit']:
        for a,(before,after) in STATES.items():
            r=cache[p,a];geom[before].append(r['geometry']);raw[before].append(r['before'])
            qs=[cue(word,'state_fit') for word in (before,SYN[before])];lex[before].extend(qs);evidence.append(state_source(events[p,a]['source'],str(p),'state_fit',before,events[p,a]['before'],qs))
    def scores(x,protos):return {s:max(float(unit(x)@unit(v)) for v in protos[s]) for s in STATES0}
    state_records=[];lex_records=[];lower={}
    for p in parts['state_cal']:
        for a,(before,after) in STATES.items():
            r=cache[p,a];pred,m,s=classify(r['geometry'],geom);state_records.append((m,s,int(pred==before)))
            qs=[cue(word,'state_cal') for word in (before,SYN[before])];evidence.append(state_source(events[p,a]['source'],str(p),'state_cal',before,events[p,a]['before'],qs))
            for q in qs:pred,m,s=classify(q,lex);lex_records.append((m,s,int(pred==before)))
    for word in ('walking','jogging','kneeling','reaching','jumping','folding','bending','dancing','resting','running','leaning','crawling','climbing','stretching','typing','writing','standing on one foot','sitting on the floor','lying face down'):
        q=cue(word,'state_cal');pred,m,s=classify(q,lex);lex_records.append((m,s,0));evidence.append(negative_source('authored:'+word,q))
    sg=threshold(state_records);lg=threshold(lex_records)
    for s in STATES0:
        q=[cache[p,a] for p in parts['state_cal'] for a in STATES if cache[p,a]['pair'][0]==s];lower[s]=(min(scores(r['geometry'],geom)[s] for r in q),min(scores(r['before'],raw)[s] for r in q))
    def plausible(r):
        g=scores(r['geometry'],geom);b=scores(r['before'],raw);return {s for s in STATES0 if g[s]>=lower[s][0] and b[s]>=lower[s][1]}
    charts={};chart_cal={}
    for key in GOALS:
        f=[cache[s,a] for s in parts['trans_fit'] for a in STATES if cache[s,a]['pair']==key];c=[cache[s,a] for s in parts['trans_cal'] for a in STATES if cache[s,a]['pair']==key];b=np.stack([r['before'] for r in f]);y=np.stack([r['delta'] for r in f]);bc=np.stack([r['before'] for r in c]);yc=np.stack([r['delta'] for r in c]);mu=b.mean(0);mean=y.mean(0);xc=b-mu;yc0=y-mean;opts=[(float(np.mean(relmse(mean,yc))),0.,None)]
        for l in (.1,1.,10.):
            w=xc.T@np.linalg.solve(xc@xc.T+l*np.eye(len(xc)),yc0);z=(bc-mu)@w+mean;opts.append((float(np.mean(relmse(z,yc))),l,w))
        cost,l,w=min(opts,key=lambda x:x[0]);charts[key]=(mu,mean,w);chart_cal[str(key)]=dict(ridge=l,mse=cost,flat_mse=opts[0][0])
    def chart(key,b):
        mu,mean,w=charts[key];return mean if w is None else mean+(b-mu)@w
    for part,role in (('trans_fit','transition_fit'),('trans_cal','transition_cal')):
        for p in parts[part]:
            for a,(before,after) in STATES.items():
                ev=events[p,a];evidence.append(transition_source(ev['source'],str(p),role,before,after,ev['before'],ev['after']))
    registry=issue_registry(HAPT_SHA,evidence);regpin=registry.digest();owner=build(registry,evidence,width,expected_registry=regpin);op=owner.digest()
    perm=rng.permutation(width);sign=rng.choice((-1.,1.),size=width);rows={};details={}
    # FIXED 64D cue for each desired state across every sample in each
    # participant cohort; no source/current-state input in the cue itself.
    qbank={p:{s:cue(SYN[s],p) for s in STATES0} for p in ('train','held')}
    for part in ('train','held'):
        out=[];good=wrong=refused=0
        for person in parts[part]:
            for a,(before,after) in STATES.items():
                r=cache[person,a];q=qbank[part][after];a0,am,asup=classify(r['geometry'],geom);b0,bm,bsup=classify(q,lex);key=(a0,b0)
                rawframe=events[person,a]['before'];rec=admit(owner,registry,rawframe,q,expected_owner=op,expected_registry=regpin)
                if rec is None:refused+=1;continue
                field=np.asarray(resolve(owner,registry,rec,rawframe,q,expected_owner=op,expected_registry=regpin,expected_receipt=rec.digest()));assert field.shape==(width,)
                if key not in charts:raise AssertionError('owner and legacy routing disagree')
                flat=charts[key][1];target=np.mean([v[1] for k,v in charts.items() if k[1]==b0],axis=0);state=np.mean([v[1] for k,v in charts.items() if k[0]==a0],axis=0)
                good+=int(key==r['pair']);wrong+=int(key!=r['pair'])
                row=dict(cue=q,bound=field,raw=rawframe,receipt=rec,flat=flat,teacher=r['delta'],target_only=target,state_only=state,sham=field[perm]*sign,aligned=field[perm]*sign,subject=int(person),activity=a,goal=after,actual_before=before)
                out.append(row)
        rows[part]=out;details[part]=dict(good=good,wrong=wrong,refused=refused,total=len(parts[part])*len(STATES))
    info=dict(subjects={p:list(map(int,v)) for p,v in parts.items()},chart_cal=chart_cal,state_gate=sg,lex_gate=lg,known=sorted(STATES0),train=details['train'],held=details['held'],perm=perm,sign=sign,owner=owner,registry=registry,evidence=tuple(evidence))
    return rows['train'],rows['held'],info
