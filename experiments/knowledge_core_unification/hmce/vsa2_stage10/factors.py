"""Four independent source-qualified knowledge factors, held composition,
typed HKB authority and bounded dual-width readout. Source annotations are
authored fixtures, not independently discovered world facts."""
import json,itertools
from collections import Counter
import numpy as np
from ..vsa2_stage6.corpus import Row
from ..vsa2_stage6.polysemy import observe,unit,lex_features
from ..vsa2_stage9.local_readout import fit,feature
from ..vsa2_stage8.acquisition import field_identity,merge
from ..schema import LABELS
from ...hkb.lattice import Field
from ...hkb.body import KnowledgeBody
from ...hkb.relation_example import event
from ...hkb.superposition import Memory,_probe
from ...hkb.joint import factual
from ...hkb.content_search import search
from ...global_merge.experience_core import ExperienceCore,Experience

PLACE=('hmce10-factors','typed-composition',101)
NAMES=('time','role','causal','epistemic')
AXES=((33,35,38),(8,9,11),(14,15),(25,27,43))
# Canonical distinct ordinal/simplex declarations, one per factor state.
def field(k,j):return Field(((AXES[k][j],(18,34,52)[j],((.75,.15,.10),(.10,.80,.10),(.10,.15,.75))[j]),))
T=(('Yesterday','At present','Tomorrow'),('Last week','Right now','Next week'),('Yesterday morning','Today at noon','Tomorrow morning'))
E=(('Measurement verifies this','A hypothesis proposes this','A witness reports this'),('The measurements confirm this','An untested hypothesis suggests this','A named witness states this'),('New measurements verify this','A working hypothesis proposes this','An independent witness reports this'))
R=(('The technician reported a broken valve','A broken valve was reported by the technician','Using a sensor the technician reported a broken valve'),
   ('The engineer reported a damaged seal','A damaged seal was reported by the engineer','Using a meter the engineer reported a damaged seal'),
   ('The inspector reported a cracked pipe','A cracked pipe was reported by the inspector','Using a camera the inspector reported a cracked pipe'))
C=(('because a fitting failed','to prevent a breakdown'),('because the joint leaked','to prevent further damage'),('because the pressure fell','to prevent a fracture'))
WINDOWS=('whole','head','second','third','tail','neighbor')
def corpus():
    out=[]
    for combo in itertools.product(range(3),range(3),range(2),range(3)):
        t,r,c,e=combo;k=sum(combo)%3
        text=f'{T[k][t]}, {E[k][e]}; {R[k][r]}, {C[k][c]}.'
        part=('fit','cal','held')[k];group='factor10:'+':'.join(map(str,combo))
        out.append((group,part,text,tuple(field(i,j) for i,j in enumerate(combo))))
    # Separate synonym-family challenge, never reused for calibration.
    t3=('In the previous shift','At this instant','In the coming shift')
    e3=('The evidence is experimentally established','A provisional conjecture is offered','An eyewitness account is given')
    r3=('The custodian reported a loose panel','A loose panel was reported by the custodian','Using a gauge the custodian reported a loose panel')
    c3=('as the fastening had ruptured','in order to avoid a mishap')
    for combo in itertools.product(range(3),range(3),range(2),range(3)):
        if sum(combo)%3!=2:continue
        t,r,c,e=combo;text=f'{t3[t]}, {e3[e]}; {r3[r]}, {c3[c]}.'
        out.append(('syn10:'+':'.join(map(str,combo)),'held_synonym',text,tuple(field(i,j) for i,j in enumerate(combo))))
    vague=(
        ("Someone reported an unclear item.","A note reported something without details.","They reported a matter to the office.","The message reported an unspecified event.","The observer reported a thing.","The account reported no useful context."),
        ("The informant reported an unnamed item.","A brief letter reported some issue.","Someone reported a matter without explaining it.","An unnamed person reported a vague problem.","The document reported an unidentified case.","A caller reported something ambiguous."),
        ("The person reported an unspecified occurrence.","A short note reported an obscure matter.","A witness reported something without elaboration.","The bulletin reported a case with no context.","A speaker reported a problem without details.","A message reported an unidentified item."))
    for part,ts in zip(('fit_unknown','cal_unknown','held_unknown'),vague):
        for j,text in enumerate(ts):out.append((f'{part}:{j}',part,text,(None,)*4))
    assert len({r[2] for r in out})==len(out)
    return out

def views(core,text):
    row=Row('sensor','held','reported',None,text,None)
    s,events=observe(core,row);v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in s.ids])
    # Delimiters observed in actual BPE pieces, not factor labels or assigned windows.
    pieces=[core.decode_tokens([i]) for i in s.ids];cuts=[j for j,t in enumerate(pieces) if ',' in t or ';' in t]
    spans={};bounds=[-1]+cuts+[len(pieces)]
    for i,k in enumerate(('head','second','third','tail')):
        spans[k]=np.arange(bounds[i]+1,bounds[i+1]) if i+1<len(bounds) else np.array([],int)
    lo,hi=s.span;spans['whole']=np.r_[np.arange(lo),np.arange(hi,len(v))];spans['neighbor']=np.r_[np.arange(max(0,lo-4),lo),np.arange(hi,min(hi+4,len(v)))]
    out={}
    for w,ix in spans.items():
        ix=ix.astype(int)
        if len(ix):
            ids=tuple(s.ids[i] for i in ix);out[w]=(unit(v[ix].mean(0)),lex_features(''.join(pieces[i] for i in ix),ids))
        else:out[w]=(np.zeros(64),np.zeros(768))
    return s,events,out

def packet(p,f,g,*,revision=0,who=None):
    who=who or field_identity(p,f)
    return event('obs-'+who,g,who,p,'sensor',partition='fit',revision=revision,scope=PLACE[0],context=PLACE[1],time=PLACE[2],
                 after={LABELS[i]:list(v) for i,l,v in f.rows},after_levels={LABELS[i]:l for i,l,v in f.rows})
def acquire(data,seed):
    fs={};packets=[]
    for g,part,t,fields,s,e,v in data:
        if part not in ('fit','cal'):continue
        for p,f in zip(NAMES,fields):
            id=field_identity(p,f);fs[p,id]=f;packets.append(packet(p,f,g+':'+p))
    owner=ExperienceCore(KnowledgeBody('hmce10-factors',['sensor']+sorted(i for p,i in fs),{p:('concept','descriptor') for p in NAMES},deep_limit=2048),'factor10-owner',scope=PLACE[0])
    receipt=owner.revise(tuple(packets),expected_digest=owner.digest());assert len(receipt)==len(packets)
    _,body=owner.views();mem={w:Memory.acquire(body,NAMES,width=w,seed=seed) for w in (256,512)}
    for (p,i),f in fs.items():
        a=(*PLACE,p,'concept',i,'descriptor')
        for m in mem.values():
            st,g=m.recover(a);assert st=='recovered' and g.mask==f.mask;np.testing.assert_allclose(g.vector(),f.vector(),rtol=0,atol=1e-8)
    return owner,mem,fs,len(receipt)

def retrieve(mem,p,f):
    if f is None:return None
    r=[search(m,PLACE,p,'concept','descriptor',f,min_coverage=1.,max_score=.01) for m in mem.values()]
    assert not any(x.execution_permitted for x in r)
    if r[0].candidate is None or r[0].candidate!=r[1].candidate:return None
    a,b=[m.recover(r[0].candidate) for m in mem.values()]
    if a[0]!=b[0] or a[0]!='recovered' or a[1].mask!=b[1].mask:return None
    np.testing.assert_allclose(a[1].vector(),b[1].vector(),rtol=0,atol=1e-8)
    return a[1]
def combine(fs):
    if any(f is None for f in fs):return None
    a=fs[0]
    for b in fs[1:]:
        a=merge(a,b)
        if a is None:return None
    return a
def equal(a,b):
    return a is not None and b is not None and a.mask==b.mask and np.allclose(a.vector(),b.vector(),rtol=0,atol=1e-8)

def run(core,seed,fp):
    data=[]
    for g,part,text,fs in corpus():
        s,e,v=views(core,text);data.append((g,part,text,fs,s,e,v))
    owner,mem,fs,writes=acquire(data,seed);anchor=owner.digest();arms={};selected=[]
    for mode in ('native','lexical','hybrid'):
      for local in (False,True):
        models=[]
        for i,p in enumerate(NAMES):
            subset=lambda q:[(v,fields[i]) for g,part,t,fields,s,e,v in data if part in (q,q+'_unknown')]
            m=[fit(subset('fit'),subset('cal'),w,mode) for w in WINDOWS if local or w=='whole']
            models.append(max(m,key=lambda x:(x.valid,-WINDOWS.index(x.window))))
        stats=Counter();factor=Counter();split_counts={}
        a=mode+('-local' if local else '-whole')
        for g,part,t,fields,s,e,v in data:
            if not part.startswith('held'):continue
            predicted=[retrieve(mem,p,m.read(v)) for p,m in zip(NAMES,models)]
            for p,f,h in zip(NAMES,fields,predicted):factor[p]+=equal(f,h)
            yf=combine(predicted);want=combine(fields);ok=equal(yf,want);known=want is not None
            category='correct' if ok else 'wrong' if known and yf is not None else 'refused' if known else 'unknown_admit' if yf is not None else 'unknown_refused'
            stats['known' if known else 'unknown']+=1;stats[category]+=1
            split_counts.setdefault(part,Counter())[category]+=1
            if a in ('hybrid-local','lexical-local') and yf is not None:selected.append((a,g,s,yf,want))
            fp.write(json.dumps(dict(seed=seed,track='factor',arm=a,group=g,known=known,correct=bool(ok),proposal=None if yf is None else yf.rows))+'\n')
        arms[a]=dict(counts=dict(stats),factor_correct=dict(factor),split_counts={k:dict(v) for k,v in split_counts.items()},windows={p:m.window for p,m in zip(NAMES,models)},calibration={p:m.valid for p,m in zip(NAMES,models)})
    assert owner.digest()==anchor
    # Conflict via two independent contradictory source statements for an actual
    # existing address. Both widths must refuse the contradicted field, no facts
    # promoted from model output. Unaffected fields remain recoverable.
    p='time';f=field(0,0);who=field_identity(p,f);alt=Field(((AXES[0][0],58,(.1,.1,.8)),))
    clone=ExperienceCore.restore(owner.snapshot())
    clone.revise((packet(p,alt,'contradiction-a',who=who),packet(p,alt,'contradiction-b',who=who)),expected_digest=clone.digest())
    _,body=clone.views();key=(*PLACE,p,'concept',who,'descriptor');fact=factual(body,_probe(key))
    conflict=dict(factual_status=fact.evidence.status,conflict_mask=int(fact.conflict_mask),paired_mask=int(fact.paired.mask),widths={})
    for w in (256,512):
        m=Memory.acquire(body,NAMES,width=w,seed=seed);st,_=m.recover(key);other=0
        for (pr,i),v in fs.items():
            if (pr,i)==(p,who):continue
            other+=m.recover((*PLACE,pr,'concept',i,'descriptor'))[0]=='recovered'
        conflict['widths'][w]=dict(status=st,protected=other)
    assert owner.digest()==anchor
    return dict(observations=len(data),tokens=sum(len(s.ids) for _,_,_,_,s,_,_ in data),codec_events=sum(e for _,_,_,_,_,e,_ in data),writes=writes,component_fields=len(fs),allocation={w:m.allocation() for w,m in mem.items()},arms=arms,conflict=conflict,owner_unchanged=True),data,owner,mem,selected
