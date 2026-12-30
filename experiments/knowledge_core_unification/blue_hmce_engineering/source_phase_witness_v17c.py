"""Additive position-aware guard and actual physical tick path certificates.
No authority, no native writer, no changes to frozen V17/V17a/V17b.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import base64,math
import numpy as np
from source_phase_factorial_v17 import H,hex64,require
from typed_geometry import sha,canon

@dataclass(frozen=True)
class GuardRead:
    source_instance_sha:str
    position:int
    prefix:tuple
    prefix_sha:str
    phase:str
    actual_read_sha:str
    feature_sha:str
    actual_receipt_sha:str
    def verify(self,panel):
        require(self.source_instance_sha in panel.groups['A_train'],'old A source train-only')
        target=panel.targets[self.source_instance_sha].tokens
        require(type(self.position)is int and self.position in (0,1) and self.prefix==target[:self.position] and self.phase==('ONSET'if self.position==0 else'STOP'),'actual learned onset or natural STOP after actual prefix')
        require(self.prefix_sha==sha(canon(self.prefix)) and all(hex64(z)for z in (self.actual_read_sha,self.feature_sha,self.actual_receipt_sha)),'exact source/position/prefix and actual native read provenance')
        return (self.source_instance_sha,self.position,self.prefix_sha)

@dataclass(frozen=True)
class GuardPositionBasis:
    rows:tuple
    basis_sha:str
    margin_reserve_sha:str
    owner_sha:str
    def verify(self,panel):
        require(type(self.rows)is tuple and len(self.rows)==32 and all(type(r)is GuardRead for r in self.rows),'32 native guard read rows, no dropped STOP')
        keys=[r.verify(panel)for r in self.rows];expected={(k,i,sha(canon(panel.targets[k].tokens[:i])))for k in panel.groups['A_train'] for i in (0,1)}
        require(len(expected)==32 and len(set(keys))==32 and set(keys)==expected and len({r.actual_receipt_sha for r in self.rows})==32,'exact 16 independently enrolled source instances and both actual positions')
        require(all(hex64(z)for z in (self.basis_sha,self.margin_reserve_sha,self.owner_sha)),'exact basis/reserve/common owner digest');return H(asdict(self))

def from_native_A(panel,raw_A,*,owner_sha,basis_sha,margin_reserve_sha,feature_hash):
    """Actual source/rank/decoder_component joins. feature_hash must compute
    pinned native data_sha256 on exact FP32 bytes; no independent authority."""
    rows=[];reads=[]
    for k in panel.groups['A_train']:
        p=raw_A[k];require(p['source_instance_sha']==k and p['exact'] and p['owner']['raw_owner']==owner_sha and p['actual']['learned_eos'] and p['actual']['eventless_decisions']==0,'same acquired owner actual natural free learned A train source')
        ranks=p['ranks'];require(len(ranks)==2,'exact committed free positions')
        for i,x in enumerate(ranks):
            prefix=tuple(x['prefix']);require(x['position']==i and x['eventful'] and prefix==panel.targets[k].tokens[:i],'actual committed free position and prefix')
            hits=[]
            for e in p['events']:
                if e['stage']=='decoder_component' and e['pos']==i and tuple(e['prefix'])==prefix:
                    b=base64.b64decode(e['read']['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy()
                    if feature_hash(a)==x['feature_sha256']:hits.append((b,a,e))
            require(hits,'exact actual committed native read/cap receipt')
            b,a,e=hits[-1];rec=H(dict(rank=x,event=e,source=k));rows.append(GuardRead(k,i,prefix,sha(canon(prefix)),'ONSET'if i==0 else'STOP',sha(b),x['feature_sha256'],rec));reads.append(a)
    out=GuardPositionBasis(tuple(rows),basis_sha,margin_reserve_sha,owner_sha);out.verify(panel);return out,np.stack(reads)

@dataclass(frozen=True)
class TickSlot:
    source_instance_sha:str
    lesson:str
    position:int
    phase:str
    ticks:tuple
    eventful:bool
    actual_dose:float
    native_receipt_sha:str
    @classmethod
    def from_writer(cls,r):
        return cls(r['source_instance_sha'],r['lesson'],r['position'],r['phase'],tuple(r['ticks']),r['scored'],float(r['actual_applied']),r['receipt_sha'])
    def verify(self):
        require(hex64(self.source_instance_sha) and hex64(self.native_receipt_sha) and type(self.lesson)is str and bool(self.lesson) and type(self.position)is int and self.position>=0 and self.phase in ('ONSET','CONTINUE','STOP'),'actual writer slot provenance')
        require(type(self.ticks)is tuple and len(self.ticks)>0 and all(type(z)is int and z>=1 for z in self.ticks) and all(b==a+1 for a,b in zip(self.ticks,self.ticks[1:])),'actual native chronological tick tuple, no inferred end/start')
        require(type(self.eventful)is bool and math.isfinite(self.actual_dose) and self.actual_dose>=0 and (self.eventful or self.actual_dose==0),'actual represented W dose and no eventless fill')
        return (self.source_instance_sha,self.lesson,self.position,self.phase)

def compare_tick_path(reference,comparison,*,reference_initial_tick,comparison_initial_tick):
    """Independent physical chronology comparison. Does not compare V18 norm;
    same duration/envelope is insufficient, all actual tick offsets are tested."""
    require(type(reference_initial_tick)is int and type(comparison_initial_tick)is int and reference_initial_tick>=0 and comparison_initial_tick>=0,'actual common-owner start ticks')
    def inspect_path(path,offset):
        require(type(path)is tuple and bool(path) and all(type(s)is TickSlot for s in path),'actual chronological writer records')
        keys=[];previous=offset
        for s in path:
            k=s.verify();require(s.ticks[0]>previous,'strict chronological actual physical writer windows, no overlap');previous=s.ticks[-1];keys.append(k)
        require(len(set(keys))==len(keys),'actual distinct teacher slots')
        return keys
    a=inspect_path(reference,reference_initial_tick);b=inspect_path(comparison,comparison_initial_tick);require(a==b,'same exact ordered source/lesson/phase roster')
    rows=[]
    for x,y in zip(reference,comparison):
        tx=tuple(t-reference_initial_tick for t in x.ticks);ty=tuple(t-comparison_initial_tick for t in y.ticks)
        rows.append(dict(source=x.source_instance_sha,lesson=x.lesson,position=x.position,phase=x.phase,reference_ticks=list(x.ticks),comparison_ticks=list(y.ticks),reference_offsets=list(tx),comparison_offsets=list(ty),window_exact=tx==ty,eventful_exact=x.eventful==y.eventful,reference_receipt=x.native_receipt_sha,comparison_receipt=y.native_receipt_sha,reference_dose=x.actual_dose,comparison_dose=y.actual_dose))
    z=dict(rows=rows,initial_owner_ticks_exact=reference_initial_tick==comparison_initial_tick,tick_offset_path_exact=all(r['window_exact']for r in rows),eventful_path_exact=all(r['eventful_exact']for r in rows),reference_envelope=reference[-1].ticks[-1]-reference_initial_tick,comparison_envelope=comparison[-1].ticks[-1]-comparison_initial_tick)
    z['absolute_tick_path_exact']=z['initial_owner_ticks_exact'] and z['tick_offset_path_exact'];z['physical_time_equivalence']=z['absolute_tick_path_exact'] and z['eventful_path_exact'];z['dose_equivalence_claim']=False;z['phase_efficacy_claim']=False;z['receipt_sha']=H(z);return z
