"""M160 prospective goal cue -> HAPT predicted effect without future frame.

Separate observed physical current-state and transition chart qualification.
Text-only learned corpus M supplies lexical geometry for desired endpoint
hypotheses; actual before frame uses independent state qualification.
After frame is ONLY held outcome audit, not admission. Unsupported/
negated/mixed and same-state controls; no arbitrary action ID at query.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL,WORD
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,verify,frame,numeric,scores,classify as state_classify
from .numeric_leaf_support import threshold,qualify
from .cue_grounded_refinement import relmse
from .local_dendritic_intervention import unit
GOALS={
 'standing':('standing still','stand upright','stand on your feet','remain standing','be on both feet','keep standing still','assume an erect posture'),
 'sitting':('sitting still','sit in a chair','take a seat','sit quietly','remain seated','keep sitting calmly','settle onto a chair'),
 'lying':('lying down','lie on your back','rest flat','remain lying','lie flat on the floor','keep lying horizontally','recline horizontally'),
}
CAL_BAD=('walking forward','jog slowly','climb stairs','kneel down','jump up','turn around','bend over','fold clothes','do not stand','avoid sitting','not lying down','stand and sit')
HELD_BAD=('run ahead','walk backwards','descend steps','crouch low','leap high','rotate your body','brush teeth','read a book','do not sit','never stand upright','avoid lying flat','sit and lie')
def prepare(assets):
    bank,comp,_,_,_,_=prepare_corpus(assets);p=bank.pin();native=Native(assets,148101)
    phrases=sorted(set(x for v in GOALS.values() for x in v)|set(CAL_BAD)|set(HELD_BAD));tokens={q:tuple(w for w in WORD.findall(q.lower()) if w not in STOP) for q in phrases}
    words=sorted(set(w for z in tokens.values() for w in z));word_cues={w:np.asarray(feature(native.views(tuple(native.ids(w))),'position_map')) for w in words}
    reps={m:{} for m in ('native','corpus','mixed','sham')};tok={q:set(native.ids(q)) for q in phrases};fields={}
    for w,c in word_cues.items():
        r=bank.admit(c,expected_pin=p)
        if r is not None:v=bank.resolve(r,c,expected_pin=p);fields[w]=unit(v)
    known=sorted(fields);rng=np.random.default_rng(160101);shuffled=dict(zip(known,[fields[known[i]] for i in rng.permutation(len(known))]))
    for q in phrases:
        xx=[word_cues[w] for w in tokens[q]];r=comp.compose(xx,expected_pin=p);c=None if r is None else r[1];b=np.asarray(feature(native.views(tuple(native.ids(q))),'position_map'));reps['native'][q]=b;reps['corpus'][q]=c;reps['mixed'][q]=None if c is None else np.concatenate((b,c))/np.sqrt(2.)
        # Match source-qualified word count, shuffled field assignment.
        z=[shuffled[w] for w in tokens[q] if w in shuffled];reps['sham'][q]=unit(np.sum(z,axis=0)) if z and np.linalg.norm(np.sum(z,axis=0))>1e-12 else None
    assert native.pins()==native.initial and p==bank.pin()
    return reps,tok,dict(phrases=len(phrases),content_words=len(words),qualified_words=len(fields),phrase_coverage={m:sum(v is not None for v in x.values()) for m,x in reps.items()})
def run(seed,events,users,reps,tokens,*,grammar=None,mode_names=None):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:8],'state_cal':u[8:13],'trans_fit':u[13:21],'trans_cal':u[21:25],'held':u[25:]};rows=[]
    for part,role in [('state_fit','state_fit'),('state_cal','state_cal')]:
        for person in parts[part]:
            for a,(before,after) in STATES.items():
                ev=events[person,a];forms=GOALS[before][0:3] if part=='state_fit' else GOALS[before][3:5]
                rows.append(state_source(ev['source'],str(person),role,before,ev['before'],[reps['native'][q] for q in forms]))
    for part,role in [('trans_fit','transition_fit'),('trans_cal','transition_cal')]:
        for person in parts[part]:
            for a,(before,after) in STATES.items():
                ev=events[person,a];rows.append(transition_source(ev['source'],str(person),role,before,after,ev['before'],ev['after']))
    for q in CAL_BAD:rows.append(negative_source('authored:'+q,reps['native'][q]))
    reg=issue_registry(HAPT_SHA,rows);rp=reg.digest();o=build(reg,rows,256,expected_registry=rp);op=o.digest();verify(o,reg,op,rp)
    charts={(c.state,c.goal):c for c in o.charts}
    def current(raw):
        b,g=numeric(frame(raw),o.width);a,m,s=state_classify(g,o.geom)
        if not qualify(o.state_gate,m,s):return None,b
        gg=scores(g,o.geom);rr=scores(b,o.raw);st={z for z,l,h in o.lower if gg[z]>=l and rr[z]>=h}
        return a if st=={a} else None,b
    held=[]
    for person in parts['held']:
        for a,(before,after) in STATES.items():
            ev=events[person,a];state,x=current(ev['before']);y=np.asarray(vector(ev['after'],ev['before'],256,'boundary_state'))-x
            held.append(dict(state=state,x=x,teacher=y,actual=(before,after)))
    results={}
    for mode in (mode_names or ('native','token','corpus','mixed','sham')):
        support=[(s,q) for s,forms in GOALS.items() for q in forms[:3] if mode=='token' or reps[mode][q] is not None]
        if len({s for s,q in support})!=3:continue
        def pred(q):
            if grammar is not None and grammar.get(q)!='positive':return None
            a=None if mode=='token' else reps[mode][q]
            if mode!='token' and a is None:return None
            scores0={}
            for s,z in support:
                v=len(tokens[q]&tokens[z])/max(1,len(tokens[q]|tokens[z])) if mode=='token' else float(a@reps[mode][z]);scores0[s]=max(scores0.get(s,-1.),v)
            rank=sorted(scores0,key=lambda s:(scores0[s],s),reverse=True)
            return rank[0],scores0[rank[0]]-scores0[rank[1]],scores0[rank[0]]
        cal=[]
        for s,phr in GOALS.items():
            for q in phr[3:5]:
                z=pred(q)
                if z is not None:cal.append((z[1],z[2],int(z[0]==s)))
        for q in CAL_BAD:
            z=pred(q)
            if z is not None:cal.append((z[1],z[2],0))
        gate=threshold(cal);out={}
        for policy in ('ungated','strict'):
            def route(row,q):
                z=pred(q)
                if row['state'] is None or z is None or (policy=='strict' and not qualify(gate,z[1],z[2])) or row['state']==z[0]:return None
                return charts.get((row['state'],z[0]))
            cases={}
            for name,ix in (('seen',0),('anchor',5),('synonym',6)):
                good=wrong=refused=wrong_sign=0;err=[];oracle=[];bad_same=bad_ood=0
                for row in held:
                    a,b=row['actual'];c=route(row,GOALS[b][ix])
                    if c is None:refused+=1
                    else:
                        good+=int((c.state,c.goal)==(a,b));wrong+=int((c.state,c.goal)!=(a,b));p=c.predict(row['x']);y=row['teacher'];err.append(float(relmse(p,y)));oracle.append(float(relmse(charts[(a,b)].predict(row['x']),y)));wrong_sign+=int(p@y<=0)
                    bad_same+=int(route(row,GOALS[a][ix]) is not None)
                    if name=='synonym':bad_ood+=sum(route(row,q) is not None for q in HELD_BAD)
                cases[name]=dict(total=len(held),correct=good,wrong=wrong,refused=refused,wrong_sign=wrong_sign,relative_mse=float(np.mean(err)) if err else None,oracle_same_coverage=float(np.mean(oracle)) if oracle else None,invalid_same_state=bad_same,unsupported_goal=bad_ood)
            out[policy]=cases
        results[mode]=dict(lex_gate=gate,cal_phrases=len(cal),support=len(support),metrics=out)
    return dict(seed=seed,participants={p:len(v) for p,v in parts.items()},state_qualified=sum(r['state'] is not None for r in held),held=len(held),physical_sources=len(rows),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();reps,tokens,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed in (75101,75111,75121,75131,75141,75151):
        z=run(seed,events,users,reps,tokens);out.append(z);print(seed,z['state_qualified'],flush=True)
    a.out.write_text(json.dumps(dict(scope='prospective source-current physical transition prediction from before-only raw state and unseen authored desired goal cue, lexical corpus M vs native and shuffled',sources=[WIKI_URL,'https://doi.org/10.24432/C54G7M'],wiki_sha=WIKI_SHA,hapt_sha=HAPT_SHA,assets=ASSETS,geometry=info,panels=out,complete=True),indent=2,sort_keys=True)+'\n')
