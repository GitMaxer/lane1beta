"""M171/M172: prospective goal clarification with independent observed HAPT
posture exemplars and lexical intersection. No held future at admission.
Simulator supplies a requested posture demonstration, not natural dialogue;
wrong demonstration controls explicitly quantify the remaining trust risk.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_typed_goal_prospective import prepare
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD,HELD_BAD
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,verify,frame,numeric,scores,classify as state_classify
from .numeric_leaf_support import threshold,qualify
from .cue_grounded_refinement import relmse
from .benchmark_corpus_hdc_geometry import WIKI_URL,WIKI_SHA
from .benchmark_oewn_hdc_semantic import OEWN_URL,OEWN_SHA

def run(seed,events,users,reps,tokens,grammar):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users))
    parts={'state_fit':u[:6],'state_cal':u[6:10],'transition_fit':u[10:16],'transition_cal':u[16:20],'demo':u[20:23],'held':u[23:]}
    rows=[]
    for role in ('state_fit','state_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];forms=GOALS[b][:3] if role=='state_fit' else GOALS[b][3:5]
                rows.append(state_source(ev['source'],str(p),role,b,ev['before'],[reps['native'][q] for q in forms]))
    for role in ('transition_fit','transition_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];rows.append(transition_source(ev['source'],str(p),role,b,g,ev['before'],ev['after']))
    for q in CAL_BAD:rows.append(negative_source('authored:'+q,reps['native'][q]))
    reg=issue_registry(HAPT_SHA,rows);rp=reg.digest();o=build(reg,rows,256,expected_registry=rp);op=o.digest();verify(o,reg,op,rp)
    charts={(c.state,c.goal):c for c in o.charts}
    def physical(raw):
        x,g=numeric(frame(raw),o.width);a,m,s=state_classify(g,o.geom)
        if not qualify(o.state_gate,m,s):return None,x
        gs,rs=scores(g,o.geom),scores(x,o.raw);plausible={z for z,l,h in o.lower if gs[z]>=l and rs[z]>=h}
        return a if plausible=={a} else None,x
    # Simulator's demonstration source keyed by observed posture identity;
    # caller never receives the key, just raw independent before window.
    demo={s:[] for s in GOALS}
    for p in parts['demo']:
        for s in GOALS:
            a=next(a for a,(b,g) in STATES.items() if b==s)
            ev=events[p,a];label,_=physical(ev['before'])
            demo[s].append((str(p),ev['source'],label))
    def lexscore(q,mode):
        if grammar.get(q)!='positive':return None
        a=None if mode=='token' else reps[mode][q]
        if mode!='token' and a is None:return None
        v={}
        for s,forms in GOALS.items():
            f=[z for z in forms[:3] if mode=='token' or reps[mode][z] is not None]
            if not f:return None
            v[s]=max(len(tokens[q]&tokens[z])/max(1,len(tokens[q]|tokens[z])) if mode=='token' else float(a@reps[mode][z]) for z in f)
        ranked=sorted(v,key=lambda s:(v[s],s),reverse=True)
        return ranked[0],v[ranked[0]]-v[ranked[1]],v[ranked[0]]
    modes=('token','graph','graph_context','corpus')
    gates={}
    for mode in modes:
        cal=[]
        for s,forms in GOALS.items():
            for q in forms[3:5]:
                z=lexscore(q,mode)
                if z is not None:cal.append((z[1],z[2],int(z[0]==s)))
        for q in CAL_BAD:
            z=lexscore(q,mode)
            if z is not None:cal.append((z[1],z[2],0))
        gates[mode]=threshold(cal)
    def lexical(q,m):
        z=lexscore(q,m)
        return z[0] if z is not None and qualify(gates[m],z[1],z[2]) else None
    def route(cur,q,arm,witnesses):
        if cur is None or grammar.get(q)!='positive':return None,0
        tok=lexical(q,'token')
        if arm=='token':return charts.get((cur,tok)),0
        if arm in ('token_graph','token_graph_context','token_corpus'):
            other=lexical(q,arm.removeprefix('token_'))
            return (charts.get((cur,tok)) if tok is not None and tok==other else None),0
        # A confidently grounded token does not require active clarification.
        # Audit a forced demonstration independently, including false witness.
        if arm.startswith('active') and tok is not None:return charts.get((cur,tok)),0
        n=2 if arm.endswith('2') else 1
        if len(witnesses)<n:return None,len(witnesses)
        w=witnesses[:n];p={z[0] for z in w};groups={z[1] for z in w};labels={z[2] for z in w}
        if len(p)!=n or len(groups)!=n or None in labels or len(labels)!=1:return None,n
        goal=next(iter(labels))
        if tok is not None and tok!=goal:return None,n
        return charts.get((cur,goal)),n
    arm_names=('token','token_graph','token_graph_context','token_corpus','active1','active2','forced1','forced2')
    outcomes={}
    for arm in arm_names:
        result={}
        for kind,idx in [('seen',0),('anchor',5),('synonym',6),('same_state',6),('unsupported',0),('mispaired',6),('conflicting',6),('duplicate',6)]:
            k=dict(total=0,correct=0,wrong=0,refused=0,queries=0,qualified_current=0,wrong_sign=0);errors=[];oracle=[]
            for p in parts['held']:
                for a,(b,g) in STATES.items():
                    ev=events[p,a];cur,x=physical(ev['before'])
                    if kind=='unsupported':cases=[(q,[]) for q in HELD_BAD]
                    elif kind=='same_state':cases=[(GOALS[b][idx],demo[b])]
                    elif kind=='mispaired':cases=[(GOALS[g][idx],demo[next(s for s in GOALS if s not in (b,g))])]
                    elif kind=='conflicting':cases=[(GOALS[g][idx],[demo[g][0],demo[next(s for s in GOALS if s not in (b,g))][1]])]
                    elif kind=='duplicate':cases=[(GOALS[g][idx],[demo[g][0],demo[g][0]])]
                    else:cases=[(GOALS[g][idx],demo[g])]
                    for q,w in cases:
                        k['total']+=1;k['qualified_current']+=int(cur is not None)
                        c,n=route(cur,q,arm,w);k['queries']+=n
                        if c is None:k['refused']+=1;continue
                        good=kind not in ('same_state','unsupported') and (c.state,c.goal)==(b,g)
                        k['correct']+=int(good);k['wrong']+=int(not good)
                        # Future appears only now, as independent outcome audit.
                        if kind not in ('same_state','unsupported'):
                            y=np.asarray(vector(ev['after'],ev['before'],256,'boundary_state'))-x;pred=c.predict(x)
                            errors.append(float(relmse(pred,y)));oracle.append(float(relmse(charts[b,g].predict(x),y)));k['wrong_sign']+=int(pred@y<=0)
            k['relative_mse']=float(np.mean(errors)) if errors else None;k['oracle_same_coverage']=float(np.mean(oracle)) if oracle else None;result[kind]=k
        outcomes[arm]=result
    return dict(seed=seed,participants={r:len(p) for r,p in parts.items()},state_gate=o.state_gate,lex_gates=gates,demonstrations={s:{'qualified':sum(z[2] is not None for z in v),'correct':sum(z[2]==s for z in v)} for s,v in demo.items()},outcomes=outcomes)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    reps,tok,grammar,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151):
        z=run(seed,events,users,reps,tok,grammar);rows.append(z);print(seed,z['outcomes']['active1']['synonym'],flush=True)
    a.out.write_text(json.dumps(dict(scope='prospective HAPT active clarification through independent measured posture, simulated answer availability; no future frame used to select route; strict lexical intersection',sources=[WIKI_URL,OEWN_URL,'https://doi.org/10.24432/C54G7M'],wiki_sha=WIKI_SHA,oewn_sha=OEWN_SHA,hapt_sha=HAPT_SHA,geometry=info,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
