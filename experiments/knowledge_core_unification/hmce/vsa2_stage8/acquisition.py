"""Source-grounded factorized microzones, novel sense x time combinations.

Actual original BPE/64D sensor data. Source-qualified HKB holds the component
fields, never the predicted composition. All predicted fields are candidates.
Ordinal and simplex positions are declared fixture annotations, not measured
continuous world quantities. 64 canonical axes unchanged.
"""
import argparse,json,random
from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ..vsa2_stage6.corpus import rows as old_rows,fresh_rows,FIELDS,Row
from ..vsa2_stage6.polysemy import observe,unit,centers,digest
from ..vsa2_stage6.hkb_bridge import packet as old_packet,predicate as old_pred,identity as old_identity,LOCATION as OLD_LOC
from ..schema import LABELS
from ...hkb.lattice import Field
from ...hkb.body import KnowledgeBody
from ...hkb.relation_example import event
from ...hkb.superposition import Memory,_probe
from ...hkb.content_search import search
from ...hkb.joint import factual
from ...global_merge.experience_core import ExperienceCore,Experience
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
WORDS=('charge','draw','file')
PHASES=('archive','current','forecast')
PHASE_ROWS={'archive':(33,45,(.75,.20,.05)),'current':(35,32,(.10,.80,.10)),'forecast':(38,53,(.05,.20,.75))}
FIT_PRE=(('Yesterday,','In the previous report,'),('Today,','At this moment,'),('Tomorrow,','In the next report,'))
CAL_PRE=(('Last week,','A prior account says that'),('Right now,','The current account says that'),('Next week,','A future plan says that'))
HELD_PRE=('In an earlier record,','At present,','In the coming days,')
HELD={
 'charge':{
 'electric':('The engineer will charge the reserve cell with mains power.','The crew must charge a rechargeable accumulator.','A power supply can charge the drained battery.'),
 'legal':('The attorneys may charge the alleged burglar with an offense.','A criminal court can charge the accused with misconduct.','The state will charge a defendant following the inquiry.'),
 'financial':('The courier will charge the recipient for postage.','A contractor may charge the client an hourly rate.','The supplier will charge a handling amount on the bill.')},
 'draw':{
 'art':('The sketch artist will draw a face in graphite.','A child can draw a cartoon with crayons.','An illustrator will draw a scene with ink.'),
 'pull':('Handlers draw the heavy rope along the deck.','A siphon can draw fluid through the tube.','The winch will draw a loaded sled toward the shore.'),
 'attract':('An exhibition may draw a big audience.','The parade can draw spectators from nearby villages.','The show will draw the interest of music lovers.')},
 'file':{
 'archive':('The records clerk will file the signed forms in a cabinet.','Assistants can file invoices in chronological order.','The archivist will file the correspondence under its heading.'),
 'legal':('Counsel may file a petition with the appeals tribunal.','The plaintiff will file a civil claim.','The attorneys can file a notice of appeal with the court.'),
 'abrasion':('The metalworker will file the burr from the flange.','A jeweler can file the uneven silver edge smooth.','The mechanic may file a raised steel corner with a rasp.')}}
LOCATION=('hmce8-factors','compositional-context',81)
@dataclass(frozen=True)
class Data:
    row:Row
    phase:str|None
    sense_field:Field|None
    phase_field:Field|None
    unseen_pair:bool=False

def phase_field(k):return Field((PHASE_ROWS[k],))
def prepend(p,t):return p+' '+t[0].lower()+t[1:]
def dataset():
    out=[];old=old_rows()+fresh_rows()
    for w in WORDS:
        for j,(s,ts) in enumerate(HELD[w].items()):
            available=[k for k in range(3) if k!=(j+2)%3]
            sf=Field(tuple(sorted(FIELDS[s])))
            assert not ({i for i,*_ in sf.rows}&{r[0] for r in PHASE_ROWS.values()})
            for split,pre in (('fit',FIT_PRE),('cal',CAL_PRE)):
                base=[r for r in old if r.predicate==w and r.sense==s and r.split==split][:4]
                assert len(base)==4
                for i,r in enumerate(base):
                    k=available[i%2];ph=PHASES[k];p=phase_field(ph)
                    q=Row('s8:'+r.group,split,w,s,prepend(pre[k][i//2],r.text),sf)
                    out.append(Data(q,ph,sf,p))
            for k,t in enumerate(ts):
                ph=PHASES[k];q=Row(f's8:{w}:{s}:held:{k}','held',w,s,prepend(HELD_PRE[k],t),sf)
                out.append(Data(q,ph,sf,phase_field(ph),k not in available))
        # Distinct vague contexts. No time clue or semantic annotation.
        for split,ts in (('fit_unknown',(f'They may {w} something sometime.',f'One instruction says to {w} it.',f'Someone mentioned that they {w} things.',f'The word {w} has no explanation in the note.')),
                        ('cal_unknown',(f'They said to {w} something without context.',f'I am unsure what they {w} in this case.',f'The speaker only said that they {w} occasionally.')),
                        ('held_unknown',(f'Please explain what they {w} here.',f'The meaning of {w} is not stated.',f'Nobody explained why they {w} it.'))):
            for k,t in enumerate(ts):out.append(Data(Row(f's8:{w}:{split}:{k}',split,w,None,t,None),None,None,None))
    assert len({d.row.text for d in out})==len(out) and len({d.row.group for d in out})==len(out)
    for d in out:d.row.span
    return tuple(out)

def freeze(a):
    a=np.asarray(a,dtype='<f8');assert np.isfinite(a).all();return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)

def key_field(f):return tuple((i,l,tuple(w)) for i,l,w in f.rows) if f is not None else None

def field_identity(pred,f):
    # The HKB identity owner resolves an event identity globally across
    # predicates. Equal geometries in two relations are not the same address.
    return 'field-'+digest((pred,key_field(f)))[:24]

def factor_name(word):return 'sense-'+word

def source_feature(s,mode):return unit(s.feature(mode))

@dataclass(frozen=True)
class Region:
    field:Field
    centers:tuple
    witnesses:tuple
    @property
    def pin(self):return digest((self.field.rows,self.centers,self.witnesses))

@dataclass(frozen=True)
class Atlas:
    regions:tuple
    radius:float
    margin:float
    mode:str
    split_geometry:bool
    calibration:tuple
    @property
    def pin(self):return digest((tuple(r.pin for r in self.regions),self.radius,self.margin,self.mode,self.split_geometry,self.calibration))
    def raw(self,s):
        x=source_feature(s,self.mode)
        votes=sorted((max(float(x@np.asarray(c)) for c in r.centers),i) for i,r in enumerate(self.regions))
        best,i=votes[-1];delta=best-votes[-2][0] if len(votes)>1 else best
        return self.regions[i].field,max(0.,1-best),delta
    def read(self,s):
        f,d,m=self.raw(s)
        return f if d<=self.radius and m>=self.margin else None

def compile_atlas(fit,cal,mode,adaptive):
    groups={};source_pins=set()
    for d,s,target in fit+cal:
        if d.row.group in groups or s.pin in source_pins:raise ValueError('independent source split')
        groups[d.row.group]=1;source_pins.add(s.pin)
    regions=[]
    fs=defaultdict(list)
    for d,s,f in fit:
        if f is not None:fs[key_field(f)].append((d,s,f))
    for _,rs in sorted(fs.items()):
        f=rs[0][2];support=sum(key_field(z)==key_field(f) for _,_,z in cal if z is not None)
        if len(rs)<2 or support<2:continue
        c=centers([source_feature(s,mode) for _,s,_ in rs],2 if adaptive else 1)
        regions.append(Region(f,tuple(tuple(map(float,x)) for x in c),tuple(d.row.group for d,_,_ in rs)))
    if len(regions)<2:raise ValueError('at least two source-qualified microzone regions')
    base=Atlas(tuple(regions),-1.,2.,mode,adaptive,())
    a=[(base.raw(s),f) for _,s,f in cal];right=np.array([key_field(z[0])==key_field(f) for z,f in a]);ds=np.array([z[1] for z,f in a]);ms=np.array([z[2] for z,f in a]);best=None
    for r in np.unique(ds[right]):
        for m in np.unique(ms[right]):
            ok=(ds<=r+1e-12)&(ms>=max(1e-8,m-1e-12))
            if not ok.any() or (ok&~right).any():continue
            v=(int(ok.sum()),-float(r),float(m))
            if best is None or v>best[0]:best=(v,float(r)+1e-12,max(1e-8,float(m)-1e-12))
    radius,margin=(-1.,2.) if best is None else best[1:]
    return Atlas(tuple(regions),radius,margin,mode,adaptive,(int(right.sum()),0 if best is None else best[0][0],len(cal)))

def choose(fit,cal,mode):
    single=compile_atlas(fit,cal,mode,False);split=compile_atlas(fit,cal,mode,True)
    # Compare on calibration only; retain single if no improvement.
    return split if split.calibration[1]>single.calibration[1] else single

def merge(a,b):
    if a is None or b is None or a.mask&b.mask:return None
    return Field(tuple(sorted(a.rows+b.rows)))

def packet(pred,field,group):
    who=field_identity(pred,field)
    return event('obs-'+who,group,who,pred,'sensor',partition='fit',scope=LOCATION[0],context=LOCATION[1],time=LOCATION[2],
        after={LABELS[i]:list(v) for i,l,v in field.rows},after_levels={LABELS[i]:l for i,l,v in field.rows})

def hkb(data,seed):
    known=[];fields={};addresses=[]
    for d,s in data:
        if d.row.split not in ('fit','cal') or d.sense_field is None:continue
        for pred,f in ((factor_name(d.row.predicate),d.sense_field),('phase',d.phase_field)):
            known.append(packet(pred,f,d.row.group+':'+pred));addresses.append((pred,field_identity(pred,f)));fields[(pred,field_identity(pred,f))]=f
    preds=tuple(sorted({p for p,i in fields}));body=KnowledgeBody('hmce8-factors',['sensor']+sorted({i for p,i in fields}),{p:('concept','descriptor') for p in preds},deep_limit=2048)
    owner=ExperienceCore(body,'hmce8-factor-owner',scope=LOCATION[0]);writes=owner.revise(tuple(known),expected_digest=owner.digest());assert len(writes)==len(known)
    anchor=owner.digest();_,body=owner.views();mem={w:Memory.acquire(body,preds,width=w,seed=seed) for w in (256,512)}
    for (p,i),f in fields.items():
        a=(*LOCATION,p,'concept',i,'descriptor');fact=factual(body,_probe(a)).paired
        assert fact.mask==f.mask;np.testing.assert_allclose(fact.vector(),f.vector(),atol=1e-8,rtol=0.)
        for m in mem.values():
            st,v=m.recover(a);assert st=='recovered' and v.mask==fact.mask;np.testing.assert_allclose(v.vector(),fact.vector(),atol=1e-8,rtol=0.)
    return owner,mem,fields,tuple(zip(addresses,(x.receipt for x in writes),strict=True))

def candidate(mem,p,f):
    if f is None:return None,None
    results=[]
    for w,m in mem.items():
        r=search(m,LOCATION,p,'concept','descriptor',f,min_coverage=1.,max_score=.01)
        if r.execution_permitted:raise RuntimeError('candidate lane escalated')
        results.append((r.status,r.candidate))
    if results[0]!=results[1]:return None,'width_disagreement'
    status,address=results[0]
    if address is None:return None,status
    a,va=mem[256].recover(address);b,vb=mem[512].recover(address)
    if a!=b or a!='recovered' or va.mask!=vb.mask or not np.allclose(va.vector(),vb.vector(),atol=1e-8,rtol=0):return None,'width_disagreement'
    return va,'candidate_only'

def analyze(data,seed,fp):
    owner,mem,fields,ledger=hkb(data,seed);before=owner.digest();nwrites=len(ledger)
    def subset(factor,split):
        return [(d,s,d.phase_field if factor=='phase' else d.sense_field) for d,s in data if (factor=='phase' or factor==factor_name(d.row.predicate)) and d.row.split in (split,split+'_unknown')]
    arms={};admitted=[]
    for mode in ('stock','native','lexical','hybrid'):
        atlas={}
        for p in ('phase',*(factor_name(w) for w in WORDS)):atlas[p]=choose(subset(p,'fit'),subset(p,'cal'),mode)
        joint={}
        for w in WORDS:
            def part(split):return [(d,s,merge(d.sense_field,d.phase_field)) for d,s in data if d.row.predicate==w and d.row.split in (split,split+'_unknown')]
            joint[w]=choose(part('fit'),part('cal'),mode)
        stat=Counter();raw=Counter();joint_stat=Counter()
        for d,s in data:
            if d.row.split not in ('held','held_unknown'):continue
            p=factor_name(d.row.predicate);asense,aphase=atlas[p],atlas['phase'];expected=merge(d.sense_field,d.phase_field)
            fs=asense.read(s);ft=aphase.read(s);rawsense=asense.raw(s)[0];rawphase=aphase.raw(s)[0]
            raw['sense_correct']+=key_field(rawsense)==key_field(d.sense_field);raw['phase_correct']+=key_field(rawphase)==key_field(d.phase_field)
            rs,ss=candidate(mem,p,fs);rt,st=candidate(mem,'phase',ft);proposal=merge(rs,rt)
            known=expected is not None;correct=proposal is not None and known and np.allclose(proposal.vector(),expected.vector(),atol=1e-8,rtol=0) and proposal.mask==expected.mask
            stat['known' if known else 'unknown']+=1;stat['known_correct' if correct else 'known_wrong' if known and proposal is not None else 'known_refused' if known else 'unknown_admit' if proposal is not None else 'unknown_refused']+=1
            if d.unseen_pair:stat['novel_pairs']+=1;stat['novel_correct']+=correct;stat['novel_admitted']+=proposal is not None
            jf=joint[d.row.predicate].read(s);jcorrect=jf is not None and key_field(jf)==key_field(expected)
            joint_stat['known' if known else 'unknown']+=1
            joint_stat['known_correct' if jcorrect else 'known_wrong' if known and jf is not None else 'known_refused' if known else 'unknown_admit' if jf is not None else 'unknown_refused']+=1
            if d.unseen_pair:joint_stat['novel_pairs']+=1;joint_stat['novel_correct']+=jcorrect;joint_stat['novel_admitted']+=jf is not None
            stat['sense_admitted']+=rs is not None;stat['phase_admitted']+=rt is not None
            if mode=='hybrid' and proposal is not None:admitted.append((d,s,proposal))
            fp.write(json.dumps(dict(seed=seed,track='factor_read',mode=mode,group=d.row.group,expected=None if expected is None else expected.rows,proposed=None if proposal is None else proposal.rows,
                        source_pin=s.pin,sense_status=ss,phase_status=st,novel_pair=d.unseen_pair,correct=bool(correct),joint_proposal=None if jf is None else jf.rows,joint_correct=bool(jcorrect)),allow_nan=False)+'\n')
        arms[mode]=dict(counts=dict(stat),joint_diagnostic=dict(joint_stat),raw=dict(raw),regions={k:dict(n=len(v.regions),centers=sum(len(r.centers) for r in v.regions),adaptive=v.split_geometry,calibration=v.calibration,pin=v.pin) for k,v in atlas.items()})
    assert owner.digest()==before
    # Separate cloned authority: revoke all source support for one temporal
    # component and verify its disappearance at BOTH widths. No predicted
    # composition is stored, and the original source owner stays current.
    removed=('phase',field_identity('phase',phase_field('forecast')))
    revocations=tuple(receipt for address,receipt in ledger if address==removed)
    assert len(revocations)>=2
    clone=ExperienceCore.restore(owner.snapshot());clone.revise(revocations=revocations,expected_digest=clone.digest());_,newbody=clone.views()
    protected={};missing={}
    for w in (256,512):
        nm=Memory.acquire(newbody,tuple(sorted({p for p,i in fields})),width=w,seed=seed)
        n=0
        for (p,i),f in fields.items():
            a=(*LOCATION,p,'concept',i,'descriptor');status,g=nm.recover(a)
            if (p,i)==removed:
                assert status=='missing';missing[w]=True
            else:
                assert status=='recovered' and g.mask==f.mask;np.testing.assert_allclose(g.vector(),f.vector(),atol=1e-8,rtol=0.);n+=1
        protected[w]=n
    assert owner.digest()==before
    correction=dict(revoked_witnesses=len(revocations),removed_component=removed,missing=missing,protected=protected,cloned_owner_pin=clone.digest(),original_owner_unchanged=True)
    return dict(external_writes=nwrites,factor_fields=len(fields),axes=sorted({i for f in fields.values() for i,l,w in f.rows}),owner_pin=before,allocation={w:m.allocation() for w,m in mem.items()},arms=arms,owner_unchanged=True,correction=correction),admitted

# New supervised sensor map: fit-only evidence-bearing vs underspecified
# source context. It transforms observed features, never the held field or
# predicted sense. A fixed small residual retains source-specific geometry.
@dataclass(frozen=True)
class Sensor:
    center:np.ndarray
    direction:np.ndarray
    residual:np.ndarray
    def encode(self,x):
        z=np.asarray(x,float)-self.center
        return np.r_[np.tanh(3*float(z@self.direction)),.08*(z@self.residual)]

def sensor_fit(positive,negative,seed,sham=False):
    p=np.asarray(positive,float);n=np.asarray(negative,float);x=np.r_[p,n];center=x.mean(0);z=x-center;y=np.r_[np.ones(len(p)),-np.ones(len(n))]
    w=z.T@np.linalg.solve(z@z.T+.30*np.eye(len(z)),y)
    rng=np.random.default_rng(seed+878);r=rng.normal(size=(len(center),63))/np.sqrt(len(center))
    if sham:w=unit(rng.normal(size=len(center)))*np.linalg.norm(w)
    return Sensor(freeze(center),freeze(w),freeze(r))

def chart(core,seed,fp):
    # The common chart's unchanged minimum is 24 fit, 12 cal, 12 contrast.
    # Use Stage7 development cohorts, but entirely new Stage8 held clauses.
    from ..vsa2_stage7.chart_transport import NEG_FIT,EXTRA_FIT,NEGATIVE,field as old_field
    w='charge';out={}
    base=[r for r in old_rows()+fresh_rows() if r.predicate==w and r.split in ('fit','cal','cal_unknown')]
    extra=[Row(f's8-chart-fit:{sense}:{j}','fit',w,sense,t,old_field(sense)) for sense,ss in EXTRA_FIT.items() for j,t in enumerate(ss)]
    extra += [Row(f's8-chart-negative:{j}','cal_unknown',w,None,t,None) for j,t in enumerate(NEGATIVE)]
    extra += [Row(f's8-chart-negfit:{j}','fit_unknown',w,None,t,None) for j,t in enumerate(NEG_FIT)]
    extra += [Row(f's8-chart-held:{sense}:{j}','held',w,sense,t,old_field(sense)) for sense,ss in HELD[w].items() for j,t in enumerate(ss)]
    extra += [Row(f's8-chart-unknown:{j}','held_unknown',w,None,t,None) for j,t in enumerate((
        'Please explain what they charge here.','The meaning of charge is not stated.',
        'Nobody explained why they charge it.','Could they charge in that situation?',
        'We have no details about what they charge today.','She wondered whether they charge anything.'))]
    assert len({r.text for r in base+extra})==len(base+extra)
    rows=[];tokens=events=0
    for r in base+extra:
        src,e=observe(core,r);d=Data(r,None,r.annotation,None);rows.append((d,src));tokens+=len(src.ids);events+=e
        fp.write(json.dumps(dict(seed=seed,track='chart_source',group=r.group,split=r.split,source=src.wire(),source_pin=src.pin),allow_nan=False)+'\n')
    fit=[(d,s) for d,s in rows if d.row.split=='fit'];negfit=[(d,s) for d,s in rows if d.row.split=='fit_unknown'];cal=[(d,s) for d,s in rows if d.row.split=='cal'];neg=[(d,s) for d,s in rows if d.row.split=='cal_unknown'];held=[(d,s) for d,s in rows if d.row.split.startswith('held')]
    assert (len(fit),len(cal),len(neg),len(negfit),len(held))==(24,12,12,16,15)
    # Existing shared chart discovery defaults. External annotation is only
    # supplied by actual source fixture; candidate inferences never enter.
    for mode in ('stock64','native_scope','hybrid_scope','hybrid_sham'):
        f=lambda s:source_feature(s,'native' if mode=='native_scope' else 'hybrid')
        sens=None if mode=='stock64' else sensor_fit([f(s) for d,s in fit],[f(s) for d,s in negfit],seed,sham=mode=='hybrid_sham')
        view=lambda s:s.stock if sens is None else sens.encode(f(s))
        p=old_pred(w);ids=['sensor']+[old_identity(w,s) for s in HELD[w]]+[old_identity(w,None)]
        owner=ExperienceCore(KnowledgeBody('hmce8-chart-'+mode,ids,{p:('concept','descriptor')}),'hmce8-observed-'+mode,scope=OLD_LOC[0])
        def ex(rows0,part):return tuple(Experience(old_packet(w,d.row.sense,d.row.group,d.sense_field,part),mode,tuple(map(float,view(s)))) for d,s in rows0)
        acq=owner.acquire(OLD_LOC[1],mode,ex(fit,'fit'),ex(cal,'validate'),ex(neg,'validate'),expected_digest=owner.digest());anchor=owner.digest();stat=Counter();correct=unknown_routes=0
        for d,s in held:
            cue=d.sense_field or Field(());r=[owner.search(OLD_LOC,p,'concept','descriptor',cue,view(s),predicates=(p,),width=k,seed=seed,min_coverage=1.,max_score=.01) for k in (256,512)]
            assert r[0].status==r[1].status
            a=r[0];hit=a.search.candidate if a.search else None
            assert hit==(r[1].search.candidate if r[1].search else None)
            ok=d.sense_field is not None and hit is not None and hit[5]==old_identity(w,d.row.sense);correct+=ok;stat[a.status]+=1
            if d.sense_field is None:
                catalog,_=owner.views();unknown_routes+=catalog.route(view(s),OLD_LOC[1]).status=='routed'
            fp.write(json.dumps(dict(seed=seed,track='public_chart',arm=mode,group=d.row.group,status=a.status,correct=bool(ok),source_pin=s.pin))+'\n')
        assert owner.digest()==anchor
        out[mode]=dict(acquisition=acq,known=sum(d.sense_field is not None for d,s in held),unknown=sum(d.sense_field is None for d,s in held),correct=correct,unknown_routed=unknown_routes,status=dict(stat),owner_pin=anchor)
    return dict(arms=out,observations=len(rows),tokens=tokens,codec_events=events)

def physical_candidate_bridge(c,admitted,seed,fp):
    """Explicit candidate-only attention experiment; never factual promotion.

    First two admitted hybrid proposals in corpus order (irrespective of
    correctness). The native 64D cue uses only the actual recovered field
    and raw sensor view; held annotation is measured after selection.
    No public chart requirement is bypassed: this is an isolated experiment,
    never the public owner execution lane. No proposal means no physical run.
    """
    from ..vsa2_stage7.physical import readonly,clock
    from .event_credit import scope
    from .physical import counts,serial
    from ...global_merge.native_memory_response import code,interact
    from ...blue_distributed_tangent.gram_sham import compile_sham
    from ziwago.organism.trainer_handoff import data_sha256
    readonly(c)
    base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    basepin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();start=clock(c)
    def reset():
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        assert digest()==basepin and clock(c)==start
    rows=[]
    for i,(d,s,f) in enumerate(admitted[:2]):
        q=np.asarray(s.stock,float);z=code(f);R,_,_=compile_sham(q.reshape(1,64),seed+8501+i)
        inputs={'stock':q,'candidate':interact(q,z,.35),'gram_sham':interact(q,R@z,.35)}
        assert abs(float(inputs['candidate']@q-inputs['gram_sham']@q))<1e-10
        for arm,x in inputs.items():
            reset();a=torch.as_tensor(x,dtype=c.moe_cortex.w_router.dtype)
            with scope(c,'stock') as es:
                for _ in range(4):c._single_tick_cortical_step(a,hippocampal_learning_override=False)
            assert len(es)==4 and clock(c)==(start[0]+4,start[1]+4)
            y=counts(es);row=dict(seed=seed,track='candidate_bridge',group=d.row.group,source_pin=s.pin,arm=arm,counts=y,proposed_field=f.rows,events=es)
            fp.write(json.dumps(row,default=serial,allow_nan=False)+'\n');fp.flush();rows.append(dict(group=d.row.group,arm=arm,counts=y))
    reset()
    return dict(status='measured' if rows else 'no_qualified_candidate',available=len(admitted),selected=min(2,len(admitted)),physical_ticks=4*len(rows),rollback_exact=True,execution_permitted=False,rows=rows)

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        start=clocks(c);data=[];tok=events=0
        for d in dataset():
            s,e=observe(c,d.row);data.append((d,s));tok+=len(s.ids);events+=e
            fp.write(json.dumps(dict(seed=seed,track='source',group=d.row.group,split=d.row.split,sense=d.row.sense,phase=d.phase,source=s.wire(),source_pin=s.pin,
                sense_field=None if d.sense_field is None else d.sense_field.rows,phase_field=None if d.phase_field is None else d.phase_field.rows,novel_pair=d.unseen_pair),allow_nan=False)+'\n')
        r,admitted=analyze(data,seed,fp);print(seed,'factorization',r['arms'],flush=True)
        charts=chart(c,seed,fp);print(seed,'charts',{k:(v['acquisition']['status'],v['correct']) for k,v in charts['arms'].items()},flush=True)
        assert clocks(c)==start
        bridge=physical_candidate_bridge(c,admitted,seed,fp)
        assert clocks(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),sources=len(data),tokens=tok,codec_events=events,clock_before=start,clock_after=clocks(c),factorization=r,charts=charts,candidate_bridge=bridge)
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
