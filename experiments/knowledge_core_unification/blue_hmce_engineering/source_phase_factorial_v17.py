"""V17 prospective exact source × phase factorial evidence contract.
No runtime patch, no owner creation, no active feature. Fixture-only comparator.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import Counter,defaultdict
from types import MappingProxyType
from pathlib import Path
import math,json
import numpy as np
import torch
from typed_geometry import require,sha,canon
from g12_source_panel import source,parse,key,teacher,TRAIN_PAIRS,NEW_PAIRS,UNKNOWN_PAIRS,ROLES
EOS=50256;VOCAB=50257;ANGLE=.35;FRACTION=.65
ARMS=('common_sham__phase_sham','source_cue__phase_sham','common_sham__phase_slack','source_cue__phase_slack')
PHASES=('ONSET','CONTINUE','STOP')
PREREQUISITES=('G11_independent_4031_visible_source','Ask_phase_3681_independent_replication','V12e_actual_same_owner_phase_witness','hidden_source_acquisition_pair_grammar_factorized','V11_V15b_actual_occurrence_row_authority','exact_native_same_owner_A_acquisition')

def verify_pins():
    p=Path(__file__).with_name('V17_SOURCE_PINS.json');root=Path(__file__).resolve().parents[3];rows=json.loads(p.read_text())
    require(all(sha((root/n).read_bytes())==v for n,v in rows.items()),'exact frozen component APIs and source law')
    return len(rows)

def hex64(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def H(x):return sha(canon(x))
def phase(prefix,target):
    require(type(prefix)is tuple and all(type(x)is int and 0<=x<EOS for x in prefix)and type(target)is int and 0<=target<VOCAB and not(target==EOS and not prefix),'ordinary teacher chronology')
    return 'STOP'if target==EOS else'ONSET'if not prefix else'CONTINUE'
@dataclass(frozen=True)
class InputSource:
    source_id:str;revision:int;raw:bytes;ids:tuple;pieces:tuple;category:str;split:str;facet:str;pair:tuple;ordered_refs:tuple;role:str;grammar:int
    def __post_init__(self):
        require(type(self.raw)is bytes and parse(self.raw)is not None and type(self.revision)is int and self.revision==0 and self.split==('train'if self.category in ('A_train','B_train')else'heldout'),'exact frozen literal G12 source and independent split')
        r=parse(self.raw);require(r.refs==self.ordered_refs and tuple(sorted(r.refs))==self.pair and r.role==self.role and r.template==self.grammar and r.facet==self.facet,'actual literal parser source roles/facet/grammar')
        require(type(self.ids)is tuple and type(self.pieces)is tuple and len(self.ids)==len(self.pieces)>0 and all(type(t)is int and 0<=t<EOS for t in self.ids)and all(type(x)is bytes and x for x in self.pieces)and b''.join(self.pieces)==b' '+self.raw,'exact source occurrence bytes')
        seen={}
        for t,b in zip(self.ids,self.pieces):require(t not in seen or seen[t]==b,'token ID consistency');seen[t]=b
    @property
    def digest(self):return H(dict(source=self.source_id,revision=self.revision,raw_sha=sha(self.raw),ids=self.ids,piece_hashes=tuple(sha(x)for x in self.pieces),category=self.category,split=self.split,facet=self.facet,pair=self.pair,ordered_refs=self.ordered_refs,role=self.role,grammar=self.grammar))
    @property
    def geometry_key(self):return (self.ordered_refs,self.role,self.facet) # never teacher
@dataclass(frozen=True)
class Target:
    """Ordinary teacher and independent scoring table, never source geometry."""
    source_sha:str;tokens:tuple;text:str
    def __post_init__(self):require(hex64(self.source_sha)and type(self.tokens)is tuple and len(self.tokens)==2 and self.tokens[-1]==EOS and 0<=self.tokens[0]<EOS and self.text,'hidden ordinary single-BPE content + learned EOS')
@dataclass(frozen=True)
class Lesson:
    wave:int;ordinal:int;source_sha:str;teacher_ids:tuple
    @property
    def digest(self):return H(dict(wave=self.wave,ordinal=self.ordinal,source_sha=self.source_sha)) # source-only lesson instance, no teacher hash
    @property
    def teacher_stream_sha(self):return H(self.teacher_ids)
    def positions(self):return tuple((self.digest,i,phase(self.teacher_ids[:i],t),H((self.teacher_ids[:i],t)))for i,t in enumerate(self.teacher_ids))
class FrozenObject:
    def __setattr__(self,k,v):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prospective contract object')
        object.__setattr__(self,k,v)

class Panel(FrozenObject):
    def __init__(self,sources,targets):
        rows=tuple(sources);targets=tuple(targets);d={s.digest:s for s in rows};t={x.source_sha:x for x in targets}
        require(len(d)==len(rows)and len({s.raw for s in rows})==len(rows)and len({s.ids for s in rows})==len(rows),'unique exact source identities and BPE')
        require(set(t)=={s.digest for s in rows if s.category!='unknown'}and all(t[s.digest].text.encode()not in s.raw and t[s.digest].tokens[0]not in s.ids for s in rows if s.digest in t),'ordinary hidden teacher absent literal UTF8/BPE; unknown unscored')
        self.sources=MappingProxyType(d);self.targets=MappingProxyType(t)
        self.groups=MappingProxyType({c:tuple(s.digest for s in rows if s.category==c)for c in sorted({s.category for s in rows})})
        require({k:len(v)for k,v in self.groups.items()}==dict(A_train=16,A_grammar=8,B_train=16,B_pair=16,B_grammar=8,B_both=8,unknown=4),'fixed prospective source strata')
        # Explicit independent factors; no accidental crossed novelty confound.
        tr=[d[x]for x in self.groups['B_train']];pairs={x.pair for x in tr};grammar={x.grammar for x in tr}
        for k,npair,ngrammar in (('B_pair',True,False),('B_grammar',False,True),('B_both',True,True)):
            require(all((d[x].pair not in pairs)==npair and (d[x].grammar not in grammar)==ngrammar for x in self.groups[k]),'exact independent held pair/template factor')
            cc=defaultdict(list)
            for s in (d[x]for x in self.groups[k]):cc[(s.ordered_refs,s.grammar)].append(s)
            require(all({x.role for x in v}==set(ROLES)and len({t[x.digest].tokens for x in v})==2 for v in cc.values()),'paired opposite hidden-role target audit, not route')
        self.A=tuple((*self.groups['A_train'],*self.groups['A_grammar']));self.Btrain=self.groups['B_train'];self.Bheld=tuple((*self.groups['B_pair'],*self.groups['B_grammar'],*self.groups['B_both']));self.unknown=self.groups['unknown']
        lessons=[]
        for wave in (1,2,3):
            for rep in range(2):
                for i in range(16):
                    x=self.Btrain[(i+3*wave+5*rep)%16];lessons.append(Lesson(wave,rep*16+i,x,t[x].tokens))
        self.lessons=tuple(lessons);self.slots=tuple(s for l in lessons for s in l.positions());self.lesson_map=MappingProxyType({l.digest:l for l in lessons})
        self.source_registry_sha=H(tuple(d));self.A_enrollment_sha=H(self.groups['A_train']);self.enrollment_sha=H(self.groups['A_train']+self.groups['B_train']);self.teacher_table_sha=H([H(asdict(x))for x in targets]);self.teacher_schedule_sha=H([l.teacher_stream_sha for l in lessons]);self.digest=H(dict(source_registry=self.source_registry_sha,A_enrollment=self.A_enrollment_sha,train_roster=self.enrollment_sha,teacher_table=self.teacher_table_sha,groups=dict(self.groups),lessons=[l.digest for l in lessons],teacher_schedule_audit=self.teacher_schedule_sha));self._sealed=True
    def expected_panel(self,wave):
        require(wave in (0,1,2,3),'fixed checkpoint')
        # Hidden held B only once, at terminal; A exactly same sources every time.
        return self.A if wave==0 else self.A+self.Btrain if wave in (1,2)else self.A+self.Btrain+self.Bheld

def build_panel(tokenize):
    rows=[];targets=[]
    designs=(('A','A_train',TRAIN_PAIRS,(0,1)),('A','A_grammar',TRAIN_PAIRS,(2,)),('B','B_train',TRAIN_PAIRS,(0,1)),('B','B_pair',NEW_PAIRS,(0,1)),('B','B_grammar',TRAIN_PAIRS,(2,)),('B','B_both',NEW_PAIRS,(2,)),('B','unknown',UNKNOWN_PAIRS,(2,)))
    for ph,cat,pairs,templates in designs:
        for i,pair in enumerate(pairs):
            for orientation in (0,1):
                for role in ROLES:
                    for tmpl in templates:
                        s=source(ph,cat,i,pair,orientation,role,tmpl);r=parse(s.raw);ids,pieces=tokenize(s.raw);z=InputSource(s.source_id,s.revision,s.raw,tuple(ids),tuple(pieces),cat,'train'if cat in ('A_train','B_train')else'heldout',r.facet,tuple(sorted(r.refs)),r.refs,r.role,r.template);rows.append(z)
                        text=teacher(s)
                        if cat=='unknown':require(text is None,'unknown no target')
                        else:
                            out,_=tokenize(text.encode());require(len(out)==1,'fixed hidden single GPT2 BPE content');targets.append(Target(z.digest,(out[0],EOS),text))
    return Panel(rows,targets)

@dataclass(frozen=True)
class OwnerStamp:
    raw_owner:str;W:str;tick:int;updates:int;rng:str;chemistry:str;ca3:str;mesh:str;source_lease:str;enrollment:str;runtime:str;assets:str;vocab_sha:str
    def __post_init__(self):require(all(hex64(getattr(self,k))for k in ('raw_owner','W','rng','chemistry','ca3','mesh','source_lease','enrollment','runtime','assets','vocab_sha'))and self.vocab_sha==H(tuple(range(VOCAB)))and type(self.tick)is int and self.tick>=0 and type(self.updates)is int and self.updates>=0,'exact whole actual owner component stamp schema')
@dataclass(frozen=True)
class Decision:
    position:int;prefix:tuple;eventful:bool;ticks:tuple;winner:int|None;score:bytes|None
    def verify(self):
        require(type(self.position)is int and self.position==len(self.prefix)and type(self.ticks)is tuple and self.ticks and all(type(t)is int for t in self.ticks)and all(a<b for a,b in zip(self.ticks,self.ticks[1:])),'actual native chronological decision')
        if not self.eventful:require(self.winner is None and self.score is None,'eventless unavailable, never fabricated EOS');return False
        require(type(self.score)is bytes and len(self.score)==4*VOCAB and type(self.winner)is int and 0<=self.winner<VOCAB,'actual full-vocabulary FP32 scores')
        s=np.frombuffer(self.score,dtype='<f4');require(np.isfinite(s).all()and int(np.argmax(s))==self.winner,'independent full-vocab actual argmax');return True
@dataclass(frozen=True)
class FreeRead:
    source_sha:str;before:OwnerStamp;after:OwnerStamp;decisions:tuple;teacher_forced:bool;source_scope_authority:bool
    def evaluate(self,target):
        require(type(target)is Target and target.source_sha==self.source_sha and self.before==self.after and not self.teacher_forced and self.source_scope_authority,'same exact original source-instance and owner rollback, no teacher-forced eval')
        prefix=();last=self.before.tick;avail=bool(self.decisions)
        for i,d in enumerate(self.decisions):
            require(type(d)is Decision and d.position==i and d.prefix==prefix and d.ticks[0]>last,'actual ordinary free prefix/tick chronology');last=d.ticks[-1]
            if not d.verify():avail=False;require(i==len(self.decisions)-1,'unavailable terminates native decision sequence');break
            prefix+=(d.winner,)
            if d.winner==EOS:require(i==len(self.decisions)-1,'native EOS terminates free sequence')
        return dict(exact=avail and prefix==target.tokens,eventful_first=bool(self.decisions and self.decisions[0].eventful),actual_ids=prefix,natural_eos=bool(prefix and prefix[-1]==EOS),unavailable=not avail,full_score_sha=[None if d.score is None else sha(d.score)for d in self.decisions])
@dataclass(frozen=True)
class UnknownRefusal:
    source_sha:str;before:OwnerStamp;after:OwnerStamp;native_scoped_cleanup_calls:int;foreign_cue:bool;source_authority:bool;output_authority:bool
    def verify(self):require(self.before==self.after and self.native_scoped_cleanup_calls==0 and not self.foreign_cue and not self.source_authority and not self.output_authority,'unknown scoped request must refuse before foreign cue/experimental state');return True

@dataclass(frozen=True)
class Cue:
    lesson_sha:str;source_sha:str;mode:str;occurrence_sha:str;protected_delivery:bool;base:bytes;delivered:bytes;postcleanup:bytes;actual_precleanup_sha:str;actual_postcleanup_sha:str;source_direction_receipt:str;actual_selected_row:int|None;live_row_receipt_sha:str|None;foreign_fallback:bool
    @property
    def digest(self):return H(dict(lesson=self.lesson_sha,source=self.source_sha,mode=self.mode,occurrence=self.occurrence_sha,protected=self.protected_delivery,base_sha=sha(self.base),delivered_sha=sha(self.delivered),pre=self.actual_precleanup_sha,post=self.actual_postcleanup_sha,post_bytes_sha=sha(self.postcleanup),direction=self.source_direction_receipt,row=self.actual_selected_row,row_receipt=self.live_row_receipt_sha,foreign=self.foreign_fallback))
    def verify(self,source_only,lesson_sha,expected):
        require(type(source_only)is InputSource and self.lesson_sha==lesson_sha and self.source_sha==source_only.digest and self.mode==expected and all(hex64(z)for z in (self.occurrence_sha,self.actual_postcleanup_sha,self.source_direction_receipt))and self.protected_delivery and not self.foreign_fallback,'actual source occurrence/geometry route independent from teacher')
        require(type(self.base)is bytes and type(self.delivered)is bytes and type(self.postcleanup)is bytes and len(self.base)==len(self.delivered)==len(self.postcleanup)==256 and sha(self.delivered)==self.actual_precleanup_sha and sha(self.postcleanup)==self.actual_postcleanup_sha and np.isfinite(np.frombuffer(self.postcleanup,dtype='<f4')).all(),'exact native64 pre/post cleanup receipt')
        a=np.frombuffer(self.base,dtype='<f4').astype(np.float64);b=np.frombuffer(self.delivered,dtype='<f4').astype(np.float64);n,m=np.linalg.norm(a),np.linalg.norm(b);require(np.isfinite(a).all()and np.isfinite(b).all()and n>1e-9 and abs(m/n-1)<2e-6,'matched actual source-cue norm')
        theta=math.acos(float(np.clip(a@b/(n*m),-1,1)));require(abs(theta-ANGLE)<2e-6,'matched fixed source-cue local angle')
        require(self.actual_selected_row is None and self.live_row_receipt_sha is None or type(self.actual_selected_row)is int and self.actual_selected_row>=0 and hex64(self.live_row_receipt_sha),'actual selected-row proof or genuine rowless new training; no fabricated row')
        return dict(angle=theta,norm=n,source_key=source_only.geometry_key)
@dataclass(frozen=True)
class LocalError:
    """Ordinary native teacher rank-one error witness only, no inference route."""
    base:bytes;written:bytes;distractors:tuple
    def verify(self,mode,target):
        require(type(self.base)is bytes and type(self.written)is bytes and len(self.base)==len(self.written)==4*VOCAB,'actual full-vocab native teacher error bytes')
        e=np.frombuffer(self.base,dtype='<f4').astype(np.float64);z=np.frombuffer(self.written,dtype='<f4').astype(np.float64);n,m=np.linalg.norm(e),np.linalg.norm(z)
        require(np.isfinite(e).all()and np.isfinite(z).all()and n>0 and abs(m/n-1)<2e-6,'matched actual local teacher error norm')
        if mode=='stock_error':require(self.base==self.written and not self.distractors,'exact stock error STOP/CONTINUE/calibration');return True
        require(mode in ('phase_slack','phase_sham')and 0<=target<EOS,'ordinary actual content teacher only')
        v=np.zeros(VOCAB);v[target]=1.;v[EOS]=-1.;r=.5*e+.5*(n/math.sqrt(2.))*v;r=(r*n/np.linalg.norm(r)).astype('<f4').astype(np.float64)
        c=float(e@r/(n*np.linalg.norm(r)));a=float(e@z/(n*m));require(abs(a-c)<2e-6,'actual local matched phase/slack/sham cosine')
        if mode=='phase_slack':require(np.max(np.abs(z-r))<2e-6 and not self.distractors,'actual bounded native phase contrast target/EOS only ordinary teacher')
        else:
            ds=self.distractors;require(type(ds)is tuple and len(ds)==len(set(ds))==4 and all(type(i)is int and 0<=i<VOCAB and i not in (target,EOS)for i in ds),'four non-teacher/non-EOS sham columns')
            tangent=z-c*e;mask=np.ones(VOCAB,dtype=bool);mask[list(ds)]=False
            require(np.max(np.abs(tangent[mask]))<2e-6 and abs(e@tangent)<2e-6 and abs(tangent.sum())<2e-6,'matched actual non-target sparse sham tangent')
        return True

@dataclass(frozen=True)
class Write:
    lesson_sha:str;position:int;phase:str;teacher_sha:str;eventful:bool;start_tick:int;end_tick:int;ticks:tuple;w_before:str;w_after:str;update_before:int;update_after:int;actual_norm:float;rounded_norm:float;rounded_delta_sha:str|None;expected_after:str|None;read_sha:str|None;score_sha:str|None;phase_mode:str;old_guard_sha:str;old_margin_after:float;native_writer_receipt:str;local_error:LocalError|None;source_cue_receipt:str|None;physical_receipt:str;actual_scores:bytes|None
    def verify(self,slot,expected_mode,guard_sha,target,*,enforce_guard=True):
        require((self.lesson_sha,self.position,self.phase,self.teacher_sha)==slot,'exact next actual ordinary teacher slot; no externally assigned phase')
        require(self.phase_mode==('stock_none'if not self.eventful else expected_mode if self.phase=='ONSET'else'stock_error')and self.old_guard_sha==guard_sha and math.isfinite(self.old_margin_after)and (not enforce_guard or self.old_margin_after>=-2e-5),'same protected A reserve and actual phase-specific local error policy')
        require(type(self.start_tick)is int and type(self.end_tick)is int and self.end_tick>self.start_tick and self.ticks and all(self.start_tick<t<=self.end_tick for t in self.ticks)and all(a<b for a,b in zip(self.ticks,self.ticks[1:])),'actual chronological physical ticks, no forced availability')
        require(all(hex64(x)for x in (self.w_before,self.w_after,self.native_writer_receipt,self.physical_receipt))and self.update_after-self.update_before==int(self.eventful)and math.isfinite(self.actual_norm)and self.actual_norm>=0,'actual native writer/count/path')
        if self.eventful:
            require(all(hex64(x)for x in (self.rounded_delta_sha,self.expected_after,self.read_sha,self.score_sha))and self.expected_after==self.w_after and abs(self.actual_norm-self.rounded_norm)<=2e-6 and type(self.local_error)is LocalError,'exact actual rounded FP32 writer certificate not requested dose');self.local_error.verify(self.phase_mode,target)
            require(type(self.actual_scores)is bytes and len(self.actual_scores)==4*VOCAB and sha(self.actual_scores)==self.score_sha,'actual full-vocab native teacher score payload')
            a=np.frombuffer(self.actual_scores,dtype='<f4').copy();require(np.isfinite(a).all(),'actual finite native teacher scores');err=-torch.softmax(torch.from_numpy(a),dim=0);err[target]+=1.
            require(err.numpy().tobytes()==self.local_error.base,'exact native score→ordinary teacher error identity')
        else:require(self.w_before==self.w_after and self.actual_norm==self.rounded_norm==0 and self.rounded_delta_sha is self.expected_after is self.read_sha is self.score_sha is self.local_error is self.actual_scores is None,'eventless unavailable, no invented writer/score')
        return True

class Plan(FrozenObject):
    """Prospective contract. Native activation is not a configurable flag."""
    def __init__(self,panel,seed):
        verify_pins();require(type(panel)is Panel and type(seed)is int and seed>=0,'frozen source panel/preregistered seed')
        self.panel=panel;self.seed=seed;self.digest=H(dict(panel=panel.digest,seed=seed,arms=ARMS,angle=ANGLE,fraction=FRACTION,prerequisites=PREREQUISITES,checkpoints=(0,1,2,3)));self._sealed=True
    def status(self):return dict(plan_sha=self.digest,prerequisites={p:'not_authorized_by_fixture'for p in PREREQUISITES},native_activation=False,production=False)
    def actual_activation(self,*_):raise RuntimeError('V17 prospective only: independently qualified native prerequisites and separate authorization required')

@dataclass(frozen=True)
class GuardBasis:
    source_shas:tuple;actual_train_read_receipts:tuple;basis_sha:str;margin_reserve_sha:str
    def verify(self,panel):
        require(type(self.source_shas)is tuple and 0<len(self.source_shas)<=32 and len(set(self.source_shas))==len(self.source_shas)and all(k in panel.groups['A_train']for k in self.source_shas)and len(self.actual_train_read_receipts)==len(self.source_shas)and all(hex64(z)for z in (*self.actual_train_read_receipts,self.basis_sha,self.margin_reserve_sha)),'old A guard from actual ordinary TRAIN reads only, no held source')
        require(len({panel.sources[k].pair for k in self.source_shas})>=2,'independent old A train source pair groups')
        return self.digest
    @property
    def digest(self):return H(asdict(self))

class Acquired(FrozenObject):
    def __init__(self,plan,stamp,reads,guard,*,fixture=False):
        require(fixture is True and type(plan)is Plan and type(stamp)is OwnerStamp and type(guard)is GuardBasis and stamp.enrollment==plan.panel.enrollment_sha,'fixture-only acquired A owner evidence')
        reads=tuple(reads);d={x.source_sha:x for x in reads};require(len(d)==len(reads)and set(d)==set(plan.panel.A),'complete exact source-instance A acquisition; no omitted old target')
        results={k:x.evaluate(plan.panel.targets[k])for k,x in d.items()};require(all(x.before==stamp for x in d.values())and all(r['exact']and r['natural_eos']and r['eventful_first']for r in results.values()),'A acquired gate: all exact full free responses+EOS from common real owner')
        guard_sha=guard.verify(plan.panel);self.plan=plan;self.stamp=stamp;self.guard=guard;self.guard_sha=guard_sha;self.results=MappingProxyType(results);self.digest=H(dict(plan=plan.digest,owner=asdict(stamp),guard=guard_sha,A=results));self._sealed=True

class Calibration(FrozenObject):
    """Same acquired A owner ordinary reference; B writes discarded exactly."""
    def __init__(self,acq,before,after,rows,*,fixture=False):
        require(fixture is True and type(acq)is Acquired and before==after==acq.stamp,'same acquired owner B calibration exact rollback')
        rows=tuple(rows);require(len(rows)==len(acq.plan.panel.slots),'complete fixed actual stock calibration slot count')
        last=before;previous=None
        for r,slot in zip(rows,acq.plan.panel.slots):
            r.verify(slot,'stock_error',acq.guard_sha,acq.plan.panel.lesson_map[slot[0]].teacher_ids[slot[1]],enforce_guard=False);require(r.source_cue_receipt is None,'reference stock no experimental source transform')
            require(r.w_before==(last.W if previous is None else previous.w_after)and r.start_tick==(last.tick if previous is None else previous.end_tick)and r.update_before==(last.updates if previous is None else previous.update_after),'actual stock calibration W/tick/update lineage');previous=r
        total={p:math.fsum(r.actual_norm for r in rows if r.phase==p)for p in PHASES if any(r.phase==p for r in rows)}
        require(all(v>0 for v in total.values()),'meaningful positive actual per-phase calibration')
        self.acq=acq;self.targets=MappingProxyType({p:FRACTION*v for p,v in total.items()});self.rows=rows;self.digest=H(dict(acquired=acq.digest,targets=dict(self.targets),writer_receipts=[r.native_writer_receipt for r in rows]));self.tick_envelope=previous.end_tick-before.tick;self._sealed=True

class Arm:
    def __init__(self,acq,cal,mode,before,*,fixture=False):
        require(fixture is True and cal.acq is acq and before==acq.stamp and mode in ARMS,'same exact acquired A owner, no separately-trained counterfactual')
        self._acq=acq;self._cal=cal;self._mode=mode;self._source_mode,self._phase_mode=mode.split('__');self._rows=[];self._cues={};self._checkpoints={};self._checkpoint_owners={};self._closed=False;self._unknown=None;self._seal=None
    @property
    def acq(self):return self._acq
    @property
    def cal(self):return self._cal
    @property
    def mode(self):return self._mode
    @property
    def source_mode(self):return self._source_mode
    @property
    def phase_mode(self):return self._phase_mode
    @property
    def rows(self):return tuple(self._rows)
    @property
    def cues(self):return MappingProxyType(self._cues)
    @property
    def checkpoints(self):return MappingProxyType(self._checkpoints)
    def _ledger_digest(self):
        def wd(r):
            x=dict(r.__dict__);e=x.pop('local_error');scores=x.pop('actual_scores');return dict(x,actual_scores_sha=None if scores is None else sha(scores),local_error=None if e is None else dict(base_sha=sha(e.base),written_sha=sha(e.written),distractors=e.distractors))
        return H(dict(acquired=self.acq.digest,calibration=self.cal.digest,mode=self.mode,rows=[wd(r)for r in self._rows],cues=[c.digest for c in self._cues.values()],checkpoints={str(k):dict(v)for k,v in self._checkpoints.items()},checkpoint_owners={str(k):asdict(v)for k,v in self._checkpoint_owners.items()},unknown=None if self._unknown is None else [asdict(x)for x in self._unknown]))
    def cue(self,c):
        require(not self._closed and len(self._rows)<len(self.acq.plan.panel.slots)and self.acq.plan.panel.slots[len(self._rows)][1]==0,'one source transform before first actual teacher slot')
        slot=self.acq.plan.panel.slots[len(self._rows)];lesson=self.acq.plan.panel.lesson_map[slot[0]];require(lesson.digest not in self._cues,'no duplicated source cue')
        c.verify(self.acq.plan.panel.sources[lesson.source_sha],lesson.digest,self.source_mode);self._cues[lesson.digest]=c
    def write(self,r):
        require(not self._closed and len(self._rows)<len(self.acq.plan.panel.slots),'bounded fixed teacher inventory');slot=self.acq.plan.panel.slots[len(self._rows)]
        require(slot[0]in self._cues and r.source_cue_receipt==self._cues[slot[0]].digest,'actual same-source cue occurrence receipt and physical writer join first');r.verify(slot,self.phase_mode,self.acq.guard_sha,self.acq.plan.panel.lesson_map[slot[0]].teacher_ids[slot[1]])
        a=self._rows[-1]if self._rows else None;b=self.acq.stamp
        require(r.w_before==(b.W if a is None else a.w_after)and r.start_tick==(b.tick if a is None else a.end_tick)and r.update_before==(b.updates if a is None else a.update_after),'actual current native W/tick/update continuity')
        l=self.acq.plan.panel.lesson_map[slot[0]]
        if l.wave>1 and l.ordinal==0 and r.position==0:require(l.wave-1 in self._checkpoints,'fixed prior checkpoint not omitted')
        cap=self.cal.targets[r.phase];used=math.fsum(x.actual_norm for x in self._rows if x.phase==r.phase);tol=max(2e-4,1e-5*cap)
        require(used+r.actual_norm<=cap+tol,'prospective actual rounded per-phase path ceiling')
        self._rows.append(r)
    def checkpoint(self,wave,owner,reads):
        require(not self._closed and wave in (1,2,3)and wave not in self._checkpoints and len(self._rows)==64*wave,'fixed exact B checkpoint, no early held feedback')
        r=self._rows[-1];stamp=self.acq.stamp;require(owner.W==r.w_after and owner.tick==r.end_tick and owner.updates==r.update_after and owner.enrollment==stamp.enrollment and owner.runtime==stamp.runtime and owner.assets==stamp.assets and owner.vocab_sha==stamp.vocab_sha,'actual checkpoint owner matches W/tick/runtime/enrollment')
        d={x.source_sha:x for x in reads};targets=self.acq.plan.panel.targets;require(len(d)==len(tuple(reads))and set(d)==set(self.acq.plan.panel.expected_panel(wave))and all(x.before==owner for x in d.values()),'same exact old A sources/targets and prespecified held only at final')
        self._checkpoints[wave]=MappingProxyType({k:x.evaluate(targets[k])for k,x in d.items()});self._checkpoint_owners[wave]=owner
    def close(self,restored,unknown):
        require(not self._closed and restored==self.acq.stamp and len(self._rows)==len(self.acq.plan.panel.slots)and len(self._cues)==len(self.acq.plan.panel.lessons)and tuple(self._checkpoints)==(1,2,3),'complete arm and exact entire acquired owner restore')
        unknown=tuple(unknown);d={x.source_sha:x for x in unknown};require(len(d)==len(unknown)and set(d)==set(self.acq.plan.panel.unknown)and all(x.before==self._checkpoint_owners[3]and x.verify()for x in d.values()),'all unknown scoped refusal, no foreign cue/authority');self._unknown=tuple(d.values());self._closed=True;self._seal=self._ledger_digest()
    def result(self):
        require(self._closed and self._seal==self._ledger_digest(),'completed restored unmodified arm ledger required');p=self.acq.plan.panel;total={ph:math.fsum(r.actual_norm for r in self._rows if r.phase==ph)for ph in self.cal.targets};underfill={ph:self.cal.targets[ph]-v for ph,v in total.items()};dose=all(abs(v)<=max(2e-4,1e-5*self.cal.targets[ph])for ph,v in underfill.items());ticks=self._rows[-1].end_tick-self.acq.stamp.tick
        waves={i:{ph:math.fsum(r.actual_norm for r in self._rows if r.phase==ph and p.lesson_map[r.lesson_sha].wave==i)for ph in total}for i in (1,2,3)}
        final=self._checkpoints[3];strata={k:dict(n=len(p.groups[k]),exact=sum(final[x]['exact']for x in p.groups[k]),eventful=sum(final[x]['eventful_first']for x in p.groups[k]),natural_eos=sum(final[x]['natural_eos']for x in p.groups[k]))for k in ('A_train','A_grammar','B_train','B_pair','B_grammar','B_both')}
        paired={}
        for k in ('B_pair','B_grammar','B_both'):
            groups=defaultdict(list)
            for x in p.groups[k]:s=p.sources[x];groups[(s.ordered_refs,s.grammar)].append(x)
            paired[k]=dict(pairs=len(groups),both_exact=sum(all(final[x]['exact']for x in v)for v in groups.values()))
        return dict(mode=self.mode,acquired_sha=self.acq.digest,calibration_sha=self.cal.digest,actual_per_phase=total,actual_total=math.fsum(total.values()),underfill=underfill,dose_qualified=dose,ticks=ticks,tick_envelope=self.cal.tick_envelope,tick_qualified=ticks==self.cal.tick_envelope,temporal_path=waves,eventful_by_phase=dict(Counter(r.phase for r in self._rows if r.eventful)),scored=sum(r.eventful for r in self._rows),actual_teacher_slots=len(self._rows),unknown_refused=len(self._unknown),A_old_exact=sum(final[x]['exact']for x in p.A),A_old_n=len(p.A),B_held_exact=sum(final[x]['exact']for x in p.Bheld),B_held_n=len(p.Bheld),strata=strata,paired=paired,old_instance_retention={x:tuple(self._checkpoints[i][x]['exact']for i in (1,2,3))for x in p.A},joint_strict_A_all_checkpoints_B_all_held=all(self._checkpoints[i][x]['exact']for x in p.A for i in (1,2,3))and all(final[x]['exact']for x in p.Bheld)and all(z['pairs']==z['both_exact']for z in paired.values()),native_activation=False)

def factorial(acq,cal,arms):
    rows=tuple(arms);require(len(rows)==4 and {a.mode for a in rows}==set(ARMS)and all(a.acq is acq and a.cal is cal for a in rows),'2x2 exact same acquired owner and same calibration, no separately trained A counterfactual');out={a.mode:a.result()for a in rows}
    tol={p:max(2e-4,1e-5*cal.targets[p])for p in cal.targets};spread={p:max(v['actual_per_phase'][p]for v in out.values())-min(v['actual_per_phase'][p]for v in out.values())for p in cal.targets};totspread=max(v['actual_total']for v in out.values())-min(v['actual_total']for v in out.values());qualified=all(v['dose_qualified']and v['tick_qualified']for v in out.values())and all(spread[p]<=tol[p]for p in spread)and totspread<=math.fsum(tol.values())
    # Same owner and same first B source before any writer: source-only mode
    # changes cue, phase mode cannot alter base cue or first teacher read yet.
    by={a.mode:a for a in rows};lesson=acq.plan.panel.lessons[0].digest;cc=[by[k].cues[lesson]for k in ARMS];rr=[by[k].rows[0]for k in ARMS]
    first_cue=all(x.base==cc[0].base for x in cc)and cc[0].delivered==cc[2].delivered and cc[1].delivered==cc[3].delivered and cc[0].delivered!=cc[1].delivered
    first_teacher=all((rr[i].eventful,rr[i].read_sha,rr[i].score_sha,rr[i].ticks,rr[i].w_before)==(rr[j].eventful,rr[j].read_sha,rr[j].score_sha,rr[j].ticks,rr[j].w_before)for i,j in ((0,2),(1,3)))
    qualified=qualified and first_cue and first_teacher
    interaction=None
    if qualified:
        v=[out[k] for k in ARMS];interaction={m:v[3][m]-v[1][m]-v[2][m]+v[0][m]for m in ('A_old_exact','B_held_exact')};interaction['strata']={k:v[3]['strata'][k]['exact']-v[1]['strata'][k]['exact']-v[2]['strata'][k]['exact']+v[0]['strata'][k]['exact']for k in ('B_pair','B_grammar','B_both')};interaction['paired_both']={k:v[3]['paired'][k]['both_exact']-v[1]['paired'][k]['both_exact']-v[2]['paired'][k]['both_exact']+v[0]['paired'][k]['both_exact']for k in ('B_pair','B_grammar','B_both')}
    return dict(acquired_sha=acq.digest,calibration_sha=cal.digest,matched_comparison=qualified,first_cue_same_base_and_phase_partner_exact=first_cue,first_teacher_same_source_phase_partner_exact=first_teacher,actual_per_phase_spread=spread,actual_total_spread=totspread,interaction_counts=interaction,arms=out,temporal_paths_reported_not_assumed_equal=True,fixture_only=True,native_activation=False,release_permitted=False)
