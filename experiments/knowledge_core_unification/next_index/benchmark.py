#!/usr/bin/env python3
"""Actual current UKC01 single-authority benchmark, exact full Answer comparator."""
import argparse,hashlib,time,json
import numpy as np
from knowledge_core import KnowledgeCore,Evidence,Cue
from indexed_core import IndexedKnowledge,memory,guard,now,ms,rss,emit
from dataclasses import asdict
def row(o,scope,occ,b,groups=None,polarity=1):
    groups=groups or (f"{scope}:{occ}:g0",f"{scope}:{occ}:g1")
    for j,g in enumerate(groups):
        o.observe(Evidence(scope,f"{occ}:e{j}",occ,f"w{j}",g,-1,"append",tuple(zip(o.roles,b)),polarity))
def cue(o,scope,role,identity,key):
    w=((f"{key}:{role}:0",f"{key}:g0"),(f"{key}:{role}:1",f"{key}:g1"))
    for e,g in w:o.observe_cue(scope,key,role,identity,e,g)
    return Cue(role,identity,w,key)
def answer_sha(a):
    return hashlib.sha256(json.dumps(asdict(a),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def compare(o,a,scope,cues,target,phase,k,kind,path=None):
    if path:
        funcs={'reference':lambda:o.observed_path(cues[0],path),'adapter':lambda:a.observed_path(cues[0],path)}
    else:funcs={'reference':lambda:o.query(scope,cues,target),'adapter':lambda:a.query(scope,cues,target)}
    res={};tm={}
    for name in (('reference','adapter') if k%2==0 else ('adapter','reference')):
        t=now();res[name]=funcs[name]();tm[name]=ms(t)
    r=res['reference'];s=res['adapter']
    assert r==s,(phase,k,kind,r,s)
    assert answer_sha(r)==answer_sha(s)
    return dict(type='query',phase=phase,case=k,kind=kind,scope=scope,status=r.status,identity=r.identity,
                occurrences=len(r.occurrences),proof=len(r.proof),candidates=len(r.candidates),answer_sha=answer_sha(r),
                execution_permitted=r.execution_permitted,times_ms=tm)
def build(n,seed):
    rg=np.random.default_rng(seed);o=KnowledgeCore(max_events=2*n+5000)
    # Anchor dimensions exactly current core; opaque names unrelated to code similarity.
    agents=[f"agent-{i}" for i in range(512)];attrs=[f"attribute-{i}" for i in range(64)];objects=[f"object-{i}" for i in range(1024)]
    first=rg.standard_normal(64);o.add_anchor(agents[0],first)
    for name in agents[1:]+attrs+objects:o.add_anchor(name,rg.standard_normal(64))
    o.add_anchor("alias-agent",first)
    # Add a byte-identical actual canonical anchor, not a row ID alias.
    assert np.array_equal(o.anchors.code("alias-agent"),o.anchors.code(agents[0]))
    records={};scopes=("world-0","world-1");start=now()
    for scope in scopes:
        pairs=rg.choice(len(agents)*len(attrs),size=n//2,replace=False)
        rr=[]
        for j,p in enumerate(pairs):
            aa=agents[int(p)//len(attrs)];at=attrs[int(p)%len(attrs)];ob=objects[int(rg.integers(len(objects)))]
            occ=f"row-{j:06d}";row(o,scope,occ,(aa,at,ob));rr.append([occ,aa,at,ob])
        records[scope]=rr
    # Narrow controls in separate actual scope with roles, conflicting variants, weak evidence, sign, ambiguity and path.
    s="controls";row(o,s,"strong",(agents[0],attrs[0],objects[0]));row(o,s,"alias",("alias-agent",attrs[0],objects[1]))
    row(o,s,"negative",(agents[1],attrs[0],objects[2]),polarity=-1)
    row(o,s,"weak",(agents[2],attrs[0],objects[3]),groups=("same","same"))
    row(o,s,"amb-a",(agents[3],attrs[0],objects[4]));row(o,s,"amb-b",(agents[3],attrs[0],objects[5]))
    row(o,s,"conflict",(agents[4],attrs[0],objects[6]))
    old=o.witnesses.latest[s,"conflict","w0"];o.observe(Evidence(s,"conflict-new","conflict","w0",old.group,old.rev,"replace",tuple(zip(o.roles,(agents[4],attrs[1],objects[7])))))
    row(o,s,"strong-weak",(agents[5],attrs[0],objects[8]));row(o,s,"weak-other",(agents[5],attrs[0],objects[9]),groups=("same-x","same-x"))
    row(o,s,"sign-p",(agents[6],attrs[0],objects[10]));row(o,s,"sign-n",(agents[6],attrs[0],objects[10]),polarity=-1)
    row(o,"path-a","p0",(agents[7],attrs[0],agents[8]));row(o,"path-b","p1",(agents[8],attrs[0],objects[11]))
    return rg,o,records,agents,attrs,objects,ms(start)
def cases(o,records,rg,phase,agents,attrs,objects):
    out=[]
    for scope,rr in records.items():
        fixed=rg.choice(len(rr),size=10,replace=False)
        for j in fixed:
            occ,aa,at,ob=rr[int(j)];key=f"p{phase}:{scope}:both:{j}"
            out.append((scope,(cue(o,scope,'agent',aa,key),cue(o,scope,'attribute',at,key)),'object','both',None))
        for j in fixed[:5]:
            occ,aa,at,ob=rr[int(j)];key=f"p{phase}:{scope}:partial:{j}"
            out.append((scope,(cue(o,scope,'agent',aa,key),),'object','partial',None))
        for j in fixed[:4]:
            occ,aa,at,ob=rr[int(j)]
            out.append((scope,(Cue('agent',aa,(('unregistered-a','g0'),('unregistered-b','g1')),'missing'),),'object','unbound',None))
    for j in range(7):
        key=f"p{phase}:control:{j}"
        out.append(("controls",(cue(o,"controls",'agent',agents[j],key),cue(o,"controls",'attribute',attrs[0],key)),'object','control',None))
    key=f"p{phase}:alias"
    out.append(("controls",(cue(o,"controls",'agent',"alias-agent",key),cue(o,"controls",'attribute',attrs[0],key)),'object','alias',None))
    key=f"p{phase}:path"
    out.append(("path-a",(cue(o,"path-a",'agent',agents[7],key),),'object','path',(("path-a","agent","object"),("path-b","agent","object"))))
    return out
def mutate(o,a,records,rg,objects,phase):
    before_anchor=tuple(o.anchors.digest(i) for i in o.anchors._ids)
    before={scope:(state.base_sha,state.rows.copy(),state.epoch) for scope,state in a.scopes.items()}
    tm=0.;source_updates=0;changed=[]
    scopes=tuple(records)
    for it in range(24):
        scope=scopes[0] if phase==1 else scopes[it%2]
        rr=records[scope];j=it+128 if phase==1 else int(rg.integers(1024,len(rr)))
        occ,aa,at,oldob=rr[j];newob=objects[(objects.index(oldob)+1)%len(objects)]
        for w in ('w0','w1'):
            old=o.witnesses.latest[scope,occ,w]
            e=Evidence(scope,f"{occ}:p{phase}:{it}:{w}",occ,w,old.group,old.rev,'replace',tuple(zip(o.roles,(aa,at,newob))))
            t=now();a.observe(e);tm+=ms(t);source_updates+=1
        rr[j][3]=newob;changed.append((scope,occ,aa,at,newob))
    # One actual source retraction makes row weak; old historical duplicate must never revive.
    scope=scopes[0];occ,aa,at,ob=records[scope][300+phase]
    old=o.witnesses.latest[scope,occ,"w0"];e=Evidence(scope,f"{occ}:p{phase}:retract",occ,"w0",old.group,old.rev,'retract')
    t=now();a.observe(e);tm+=ms(t);source_updates+=1
    epoch=o.epochs[scope];hist=o.witnesses.events[scope,f"{occ}:e0"][0]
    historical=Evidence(scope,hist.event,occ,"w0",hist.group,-1,'append',tuple(zip(o.roles,(aa,at,ob))))
    a.observe(historical);assert o.epochs[scope]==epoch and not o.witnesses.latest[scope,occ,"w0"].active
    assert tuple(o.anchors.digest(i) for i in o.anchors._ids)==before_anchor
    for sc,(digest,oldrows,old_epoch) in before.items():
        state=a.scopes[sc];assert state.base_sha==digest and np.array_equal(state.rows,oldrows)
    emit(dict(type='mutation',phase=phase,source_updates=source_updates,actual_observe_plus_derived_ms=tm,
              dirty_updates=a.dirty_updates,derived_rebuilds=a.rebuilds,base_rows_exact=True,
              historical_duplicate_no_revive=True,anchor_bytes_exact=True,changed=len(changed)))
    return changed
def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--seed',type=int,required=True);args=p.parse_args()
    guard();rg,o,records,agents,attrs,objects,initial=build(args.n,args.seed);a=IndexedKnowledge(o,delta_cap=256)
    emit(dict(type="start",n=args.n,seed=args.seed,events=len(o.witnesses.events),anchors=len(o.anchors),build_ms=initial,rss=rss()))
    for phase in range(4):
        guard()
        if phase in (1,2):changed=mutate(o,a,records,rg,objects,phase)
        else:changed=[]
        if phase==3:
            # Legitimate direct owner update bypassing adapter wrapper must force scope-specific rebuild.
            scope="world-1";occ,aa,at,ob=records[scope][555];old=o.witnesses.latest[scope,occ,"w0"]
            prev=a.scopes[scope].epoch
            o.observe(Evidence(scope,f"{occ}:external",occ,"w0",old.group,old.rev,'replace',tuple(zip(o.roles,(aa,at,objects[-1])))))
            assert o.epochs[scope]!=prev
            changed=[(scope,occ,aa,at,ob)]
        cs=cases(o,records,np.random.default_rng(args.seed+5000+phase),phase,agents,attrs,objects)
        for i,(scope,occ,aa,at,ob) in enumerate(changed[:4]):
            key=f"p{phase}:changed:{scope}:{occ}"
            cs.append((scope,(cue(o,scope,'agent',aa,key),cue(o,scope,'attribute',at,key)),'object','changed',None))
        rows=[]
        for k,(scope,cues,target,kind,path) in enumerate(cs):
            r=compare(o,a,scope,cues,target,phase,k,kind,path);rows.append(r);emit(r)
        # Exact current cache verification and full graph anchor normalization equality.
        valid={scope:a.verify_scope(scope) for scope in a.scopes}
        mem=memory(o,a);emit(dict(type='phase',phase=phase,verified_scope_rows=valid,derived_rebuilds=a.rebuilds,dirty_updates=a.dirty_updates,memory=mem,rss=rss()))
        if phase==3:
            t=now()
            for scope in records:a.compact(scope)
            cm=ms(t)
            rows2=[]
            for k,(scope,cues,target,kind,path) in enumerate(cs):
                r=compare(o,a,scope,cues,target,4,k,kind,path);rows2.append(r);emit(r)
            assert [r['answer_sha'] for r in rows]==[r['answer_sha'] for r in rows2]
            emit(dict(type='compaction',ms=cm,scopes=len(records),same_all_answers=True,compactions=a.compactions))
    emit(dict(type='terminal',status='PASS_ACTUAL_UKC_DERIVED_INDEX',n=args.n,seed=args.seed,rss=rss()))
if __name__=='__main__':main()
