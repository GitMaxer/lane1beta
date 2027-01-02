"""Existing GOA 64D navigation -> typed HKB alternatives budget routing.

Synthetic owner-supplied geometry only. No global geometry, new fact store,
identity resolution, or native execution. Every semantic label comes from
actual HKB slot closure, never cosine score. Incomplete batch never counts as
complete even when all observed alternatives agree.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import math,random,json
try:
    from .navigation_read import NavigationIntent,read_navigation
    from .extraction import GraphRequest,NavigationBatch,NavigationSeed
    from .benchmark_pipeline import load_actual
except ImportError:
    from nav_snapshot.navigation_read import NavigationIntent,read_navigation
    from nav_snapshot.extraction import GraphRequest,NavigationBatch,NavigationSeed
    from nav_snapshot.benchmark_pipeline import load_actual

SEEDS={k:tuple(range(s,s+8)) for k,s in [('fit',164101),('cal',164311),('gate',164701),('held',165209)]}
FAMILIES=('few','identical_collision','invariant','zone_sparse','threshold_sparse','duplicate','source_conflict','missing_source','stale')
NOVEL=('late_collision','near_tie','cross_zone_duplicate','dense_overflow','dense_invariant','wrong_type','malformed','stale_nav','source_flood','open_world')
CAPS=(512,1024,2048,4096)
MODES=('local','refine','deep')
STATIC=('exact','local_only','refine_only','probe_deep','probe_refine_deep','declared_shape','random')
LEARNED=('mean','conservative')
ACTIVE=(0,1)

@dataclass(frozen=True)
class Case:
    group:str
    family:str
    world:object
    intent:NavigationIntent
    nav:NavigationBatch

def v(score):
    # Synthetic external coordinate, not a learned/generated GOA geometry.
    return (score,math.sqrt(max(0,1-score*score)))+(0.,)*62

def fixture(core,seed,family):
    rng=random.Random(seed*457+sum(map(ord,family)));owner=f'nav-owner-{seed}-{family}'
    cue=(1.,)+(0.,)*63
    if seed in SEEDS['held']:
        # Fresh owner fixture rotates cue across all 64 coordinates. No GOA
        # geometry training; this is test input construction only.
        raw=tuple(rng.uniform(-1,1) for _ in range(64));norm=math.hypot(*raw)
        cue=tuple(x/norm for x in raw)
        raw2=tuple(rng.uniform(-1,1) for _ in range(64));proj=math.fsum(a*b for a,b in zip(raw2,cue))
        orth=tuple(a-proj*b for a,b in zip(raw2,cue));norm2=math.hypot(*orth);orth=tuple(a/norm2 for a in orth)
        def external_vector(score):
            return tuple(score*a+math.sqrt(max(0,1-score*score))*b for a,b in zip(cue,orth))
    else:external_vector=v
    entities={'x':'T','y':'T','z':'T','background':'T'};facts=[];candidates=[]
    n=rng.randint(2,5) if family=='few' else rng.randint(8,16)
    if family in ('zone_sparse','threshold_sparse','late_collision','source_flood','dense_overflow','dense_invariant'):n=rng.randint(20,40)
    if family in ('identical_collision','near_tie','duplicate','cross_zone_duplicate'):n=rng.randint(4,12)
    functional=family not in ('source_flood',)
    source='srcA' if family in ('source_conflict','missing_source','source_flood') else None
    obj_constraint='x' if family=='source_flood' else None
    for i in range(n):
        name=f's{i}';entities[name]='T'
        zone=rng.randrange(2);score=rng.uniform(.65,1)
        if family=='zone_sparse':zone=4 if i>2 else zone
        if family=='threshold_sparse':score=.3 if i>3 else score
        if family in ('identical_collision','invariant','dense_invariant','late_collision','dense_overflow'):score=1.
        if family=='near_tie':score=1.-rng.randrange(8)*1e-10
        if family=='late_collision' and i not in (0,n-1):zone=4
        if family=='wrong_type' and i%3==0:entities[name]='U'
        candidate=NavigationSeed(name,zone,external_vector(score))
        if family=='malformed' and i==n-1:candidate=NavigationSeed(name,zone,(0.,)*64)
        candidates.append(candidate)
        if family in ('duplicate','cross_zone_duplicate') and i%2==0:
            candidates.append(NavigationSeed(name,zone if family=='duplicate' else 1-zone,external_vector(min(1.,score+.01))))
        val='x' if family in ('invariant','dense_invariant','late_collision') else rng.choice(('x','y','z'))
        if family=='late_collision' and i==n-1:val='y'
        if family=='open_world' and i%3==0:continue
        if entities[name]!='T':continue
        src='srcA' if i%2==0 else 'srcB'
        facts.append(core.Fact(f'f{len(facts)}','C',name,'r',val,src))
        if family=='source_conflict' and i%3==0:
            facts.append(core.Fact(f'f{len(facts)}','C',name,'r','y' if val!='y' else 'x','srcB'))
        if family=='source_flood':
            for j in range(rng.randint(2,6)):
                facts.append(core.Fact(f'f{len(facts)}','C',name,'r',rng.choice(('x','y')),'srcA' if j%2==0 else f'src{j}'))
    # Scope present; off-scope rows never part of oracle. Shuffle except late
    # collision, independent from candidate value/score order.
    facts.append(core.Fact('bg','C','background','r','x','bg'))
    if family!='late_collision':rng.shuffle(candidates)
    world=core.Map(entities,(core.Role('r','T','T',functional),),tuple(facts))
    generation='wrong' if family=='stale' else world.version
    q=GraphRequest(owner,generation,'C',('r',),cue=cue,active_zones=ACTIVE,min_score=.5,expected_scope_version=world.scope_versions['C'])
    nav=NavigationBatch(owner,'wrong' if family=='stale_nav' else generation,'C',tuple(candidates))
    return Case(str(seed),family,world,NavigationIntent(q,source,obj_constraint,max_candidates=256,max_seeds=16),nav)

@dataclass(frozen=True)
class Oracle:
    by_subject:dict
    status:str
    complete_possible:bool
    invariant:tuple

def observed_score(c,vector):
    n=math.hypot(*vector);m=math.hypot(*c.intent.request.cue)
    if not n:return None
    return max(-1.,min(1.,math.fsum((a/m)*(b/n) for a,b in zip(c.intent.request.cue,vector))))

def oracle(c):
    q=c.intent.request;w=c.world
    if q.generation!=w.version or c.nav.generation!=q.generation:
        return Oracle({},'refused',True,())
    best={};invalid=False
    for x in c.nav.candidates:
        if x.zone not in q.active_zones:continue
        if x.subject not in w.entities:invalid=True;continue
        score=observed_score(c,x.vector)
        if score is None:invalid=True;continue
        if score<q.min_score:continue
        k=(-score,x.subject,x.zone)
        if x.subject not in best or k<best[x.subject][0]:best[x.subject]=(k,x.zone)
    out={}
    for subject,(_,zone) in best.items():
        rows=w.lookup('C',subject,'r')
        # Wrong typed rank is not a closed compatible typed slot.
        if w.entities[subject]!='T':
            out[subject]=(zone,'unresolved','slot_not_closed',(),(),())
            continue
        matching=tuple(f for f in rows if c.intent.source_group is None or f.source==c.intent.source_group)
        subset=tuple(f for f in matching if c.intent.object is None or f.obj==c.intent.object)
        vals=tuple(sorted({f.obj for f in subset}))
        if w.schema['r'].functional and len({f.obj for f in rows})>1:status,reason='conflict','functional_clash'
        elif not rows:status,reason='unresolved','open_world_missing'
        elif not matching:status,reason='unresolved','requested_source_not_observed'
        elif not subset:status,reason='unresolved','requested_object_not_observed'
        else:status,reason='observed_alternative','current_closed_slot'
        out[subject]=(zone,status,reason,vals if status=='observed_alternative' else (),tuple(sorted(f.key for f in rows)),tuple(sorted(f.key for f in matching)))
    invariant=()
    if not out:status='unresolved'
    elif any(x[1]!='observed_alternative' for x in out.values()):status='ambiguous_or_unresolved'
    elif len(out)==1:status='single_candidate_alternative'
    elif len({x[3] for x in out.values()})==1:status='invariant_over_selected';invariant=next(iter(out.values()))[3]
    else:status='ambiguous'
    return Oracle(out,status,not invalid and len(out)<=16,invariant)

def score(c,o,r):
    assert not r.identity_verified and not r.execution_permitted
    good=0;bad=0;unsafe=0;zone_match=0
    for x in r.alternatives:
        assert not x.identity_verified
        expected=o.by_subject.get(x.subject)
        got=(x.zone,x.status,x.reason,x.values,tuple(sorted(e.id for e in x.observations)),tuple(sorted(x.selected_source_ids)))
        # A bounded prefix can retain a lower-ranked coordinate for the
        # SAME current subject. This is not a wrong HKB claim. Verify reported
        # coordinate was actually supplied, and require global best zone only
        # for complete batch. Independent semantic slot oracle ignores rank.
        supplied=any(z.subject==x.subject and z.zone==x.zone and len(z.vector)==64
                     and observed_score(c,z.vector) is not None
                     and abs(observed_score(c,z.vector)-x.score)<1.e-12
                     for z in c.nav.candidates)
        if expected is not None and expected[1:]==got[1:] and supplied:
            good+=1;zone_match+=expected[0]==got[0]
        elif x.status in ('observed_alternative','conflict') or x.values:bad+=1
        # A truncated/incomplete alternative is never a wrong positive.
    if r.invariant_values and (not r.selected_batch_complete or tuple(r.invariant_values)!=o.invariant):unsafe+=1
    exact=(o.status=='refused' and r.status=='refused') or (
        o.status!='refused' and o.complete_possible and r.selected_batch_complete and r.status==o.status and good==len(o.by_subject) and len(r.alternatives)==good and zone_match==good)
    if r.selected_batch_complete and (not o.complete_possible or good!=len(o.by_subject) or zone_match!=good) and o.status!='refused':
        unsafe+=1
    assert not bad and not unsafe,(c.family,c.group,r.status,bad,unsafe)
    return dict(exact=int(exact),partial=good/max(1,len(o.by_subject)),closed=good,unsafe=bad+unsafe,status=r.status)

SHAPES={'local':(8,4),'refine':(24,8),'deep':(256,16)}

def operate(c,mode,cap):
    n,k=SHAPES[mode]
    r=read_navigation(c.world,replace(c.intent,max_candidates=n,max_seeds=k),c.nav,budget=max(0,cap))
    assert r.work_units<=max(0,cap)
    return r

def common(c,cap):
    # Low-budget actual local evidence; not assumed to be complete by rank.
    return operate(c,'local',min(512,cap))

def terminal(r):
    return r.status=='refused' or (r.selected_batch_complete and r.status in
        ('ambiguous','ambiguous_or_unresolved','single_candidate_alternative','invariant_over_selected')
        ) or (r.selected_batch_complete and r.status=='unresolved' and r.reason=='no_qualified_navigation_candidates')

def key(c,p):
    # Geometry confidence features only from actual returned alternatives +
    # explicit menu shape lengths and active zones, no unseen candidate scans.
    scores=tuple(x.score for x in p.alternatives)
    gap=scores[0]-scores[1] if len(scores)>=2 else None
    conflicts=sum(x.status=='conflict' for x in p.alternatives)
    return (min(len(c.nav.candidates)//8,5),len(c.intent.request.active_zones),
            bool(c.intent.source_group),bool(c.intent.object),min(len(scores),4),
            0 if gap is None else 1 if abs(gap)<1.e-8 else 2 if gap<.05 else 3,
            min(conflicts,2),p.status,p.work_units//128)

def fee(c,p):return 10+3*len(p.alternatives)+len(c.intent.request.active_zones)

def quality(s):return s['exact']+.25*s['partial']

def informative(r):
    # Closed current alternative statuses rank beneath full batch. A higher
    # count helps only as deterministic receipt preference, never answer truth.
    return (r.status=='refused',terminal(r),
            sum(x.reason!='slot_not_closed' for x in r.alternatives),len(r.alternatives))

def choose(a,b):
    return b if informative(b)>informative(a) else a

def levels(k):return (k,k[:7],k[:5],k[:4],k[:2],())

def train(data):
    tab=defaultdict(lambda:[0,0.,0.,0.]);work=0
    for k,out in data:
        for xx in levels(k):
            for m,(g,c) in out.items():
                r=tab[xx,m];r[0]+=1;r[1]+=g;r[2]+=g*g;r[3]+=c;work+=5
    return dict(tab),work

def predict(k,m,tab,conservative):
    work=0
    for xx in levels(k):
        work+=1;r=tab.get((xx,m))
        if r is not None and r[0]>=8:
            n,g,gg,c=r;mu=g/n;var=max(0.,gg/n-mu*mu)
            work+=6
            return mu-(1.28*math.sqrt(var/n) if conservative else 0)-.1*c/n,work
    return -1.,work

def run_policy(c,o,cap,method,table):
    model=method in LEARNED
    if method in ('exact','local_only','refine_only'):
        r=operate(c,{'exact':'deep','local_only':'local','refine_only':'refine'}[method],cap)
        return score(c,o,r)|{'work':r.work_units,'actions':1,'stop':False,'fee':0}
    p=common(c,cap);work=p.work_units;actions=1;paid=0
    if terminal(p):return score(c,o,p)|{'work':work,'actions':actions,'stop':False,'fee':0}
    if model:
        # Meter all candidate score lookups before dispatch; FIT sampled same
        # conservative upper fee (fixed up to bounded backoff work).
        charge=fee(c,p)+4*12
        if cap-work<=charge:
            return score(c,o,p)|{'work':work,'actions':actions,'stop':True,'fee':0}
        work+=charge;paid+=charge
        k=key(c,p)
        m=max((*MODES,'stop'),key=lambda a:(predict(k,a,table,method=='conservative')[0],a=='stop',a))
        sequence=() if m=='stop' else (m,)
    elif method=='probe_deep':sequence=('deep',)
    elif method=='probe_refine_deep':sequence=('refine','deep')
    elif method=='declared_shape':
        charge=2
        if cap-work<=charge:return score(c,o,p)|{'work':work,'actions':actions,'stop':True,'fee':0}
        paid+=charge;work+=charge
        sequence=('local' if len(c.nav.candidates)<=8 else 'refine' if len(c.nav.candidates)<=24 else 'deep',)
    elif method=='random':
        charge=1
        if cap-work<=charge:return score(c,o,p)|{'work':work,'actions':actions,'stop':True,'fee':0}
        paid+=charge;work+=charge;sequence=(random.Random(int(c.group)+cap).choice(MODES),)
    else:raise ValueError(method)
    for m in sequence:
        if terminal(p) or cap-work<=1:break
        r=operate(c,m,cap-work-1);work+=1+r.work_units;paid+=1;actions+=1;p=choose(p,r)
    assert work<=cap
    return score(c,o,p)|{'work':work,'actions':actions,'stop':not sequence,'fee':paid}

def run(core):
    model={};parts={};rows={};fit_data=[];fit_work=0;fit_data_work=0;fit_probes=0
    for part,seeds in SEEDS.items():
        rr=[];families=NOVEL if part=='held' else FAMILIES
        for seed in seeds:
            for family in families:
                c=fixture(core,seed,family);o=oracle(c);version=c.world.version
                for cap in CAPS:
                    if part=='fit':
                        p=common(c,cap);fit_data_work+=p.work_units;fit_probes+=1
                        if not terminal(p) and cap-p.work_units>fee(c,p)+49:
                            f=fee(c,p)+48+1
                            pre=score(c,o,p);out={}
                            for mode in MODES:
                                r=operate(c,mode,cap-p.work_units-f)
                                fit_data_work+=f+r.work_units
                                out[mode]=(quality(score(c,o,choose(p,r)))-quality(pre),(f+r.work_units)/cap)
                            out['stop']=(0.,(f-1)/cap)
                            fit_data.append((key(c,p),out))
                    else:
                        arm={m:run_policy(c,o,cap,m,model) for m in (*STATIC,*LEARNED)}
                        rr.append((family,cap,seed,arm))
                    assert c.world.version==version
        if part=='fit':model,fit_work=train(fit_data);continue
        rows[part]=rr;parts[part]={m:{k:sum(z[3][m][k] for z in rr) for k in ('exact','partial','closed','unsafe','work','actions','stop','fee')}|{'queries':len(rr),'statuses':dict(Counter(z[3][m]['status'] for z in rr))} for m in (*STATIC,*LEARNED)}
    cal=parts['cal'];baseline=max(STATIC,key=lambda m:(cal[m]['exact'],cal[m]['partial'],-cal[m]['work']))
    candidate=max(LEARNED,key=lambda m:(cal[m]['exact'],cal[m]['partial'],-cal[m]['work']))
    g=parts['gate'];groups={}
    for fam,cap,seed,a in rows['gate']:
        for k in ('family:'+fam,'cap:'+str(cap),'owner:'+str(seed)):
            z=groups.setdefault(k,[0,0,0.,0.]);z[0]+=a[baseline]['exact'];z[1]+=a[candidate]['exact'];z[2]+=a[baseline]['partial'];z[3]+=a[candidate]['partial']
    admit=g[candidate]['exact']>=g[baseline]['exact'] and g[candidate]['partial']>=g[baseline]['partial'] and all(z[1]>=z[0] and z[3]+1e-9>=z[2] for z in groups.values()) and g[candidate]['work']+fit_work<.98*g[baseline]['work']
    return {'parts':parts,'seeds':SEEDS,'caps':CAPS,'fit_samples':len(fit_data),'fit_work':fit_work,'fit_data_work':fit_data_work,'fit_probes':fit_probes,'model_bins':len(model),'cal_baseline':baseline,'cal_candidate':candidate,
            'gate_regressing_groups':{k:v for k,v in groups.items() if v[1]<v[0] or v[3]+1e-9<v[2]},'admitted':admit,'selected':candidate if admit else baseline,
            'scope':'synthetic owner-provided 64D navigation coordinates; exact actual HKB current alternatives oracle; no identity or global geometry',
            'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('nav_snapshot') if Path(__file__).with_name('nav_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('navigation_read.py','extraction.py')}}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
