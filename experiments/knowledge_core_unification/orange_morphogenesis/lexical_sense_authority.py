"""M166 source-current lexical sense hypotheses routed by actual 64D cue.
Observed membership is a typed, decoded HDC relation; source proof only
qualifies a complete set. Corpus context and observed glosses rank that
set but never turn inferred sense into an observed fact. Two independent
source generations, exact revocation, no language output or action.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from .corpus_context_bank import ContextBank,_digest_array
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource,RelationMicrozone
from .lexical_merkle_index import LexicalMerkleIndex,record_leaf,tombstone_leaf

@dataclass(frozen=True)
class SenseRecord:
    synset:str
    raw_pin:str
    members:tuple
    gloss_words:tuple
    @classmethod
    def observe(cls,synset,raw_pin,members,gloss_words):
        if type(synset)is not str or not synset or type(raw_pin)is not str or len(raw_pin)!=64 or any(type(i)is not int or i<0 for i in members) or any(type(w)is not str or not w for w in gloss_words):raise ValueError('observed lexical source record')
        return cls(synset,raw_pin,tuple(sorted(set(members))),tuple(gloss_words))
    def digest(self):return sha256(repr((self.synset,self.raw_pin,self.members,self.gloss_words)).encode()).hexdigest()

@dataclass(frozen=True)
class SensePin:
    context:str
    lexical:str
    generation:int

@dataclass(frozen=True)
class SenseHypotheses:
    pin:SensePin
    lexical_receipt:object
    membership_receipt:object
    context_receipt:object
    hypotheses:tuple # (observed sense identity, contextual score | None, source record proof)
    status:str
    inferred:bool=True
    execution_permitted:bool=False

class LexicalSenseAuthority:
    def __init__(self,base,composer,atlas,records,word_encoder,*,merkle_pin=False):
        if type(base)is not ContextBank or type(composer)is not ContextComposer or composer.bank is not base or type(atlas)is not RelationAtlas or not callable(word_encoder) or type(merkle_pin)is not bool:raise ValueError('trusted lexical context/atlas/encoder')
        self.base=base;self.composer=composer;self.atlas=atlas;self._encoder=word_encoder;self._lock=RLock();self._records={};self._members={};self._retired=set();self._source_versions={};self._compiled={};self._decoded={};self._gloss={};self._generation=0
        for r in records:
            if type(r)is not SenseRecord or r!=SenseRecord.observe(r.synset,r.raw_pin,r.members,r.gloss_words) or r.synset in self._records or r.synset not in atlas.index or any(i>=base.n or f'lex:{i}' not in atlas.index for i in r.members):raise ValueError('source record integrity')
            self._records[r.synset]=r
            for i in r.members:self._members.setdefault(i,set()).add(r.synset)
        self._merkle=LexicalMerkleIndex(len(atlas.ids),((atlas.index[s],record_leaf(s,r.digest())) for s,r in self._records.items())) if merkle_pin else None
        self._pin=self._make_pin()
    def _pin_for(self,records,retired,generation,merkle_root=None):
        if self._merkle is not None:
            root=self._merkle.root if merkle_root is None else merkle_root
            lex=sha256(repr(('lex-merkle-v1',self.atlas.pin,len(self.atlas.ids),root.hex())).encode()).hexdigest()
        else:lex=sha256(repr((self.atlas.pin,sorted((s,r.digest()) for s,r in records.items()),sorted(retired))).encode()).hexdigest()
        return SensePin(self.base.pin(),lex,generation)
    def _make_pin(self):return self._pin_for(self._records,self._retired,self._generation)
    def pin(self):
        with self._lock:return self._pin
    def current(self,p):return p==self._pin and p.context==self.base.pin()
    def _member(self,row):
        ids=self._members.get(row,set())
        if not ids:return None
        if row not in self._compiled:
            pr=sha256(repr(tuple(sorted((s,self._records[s].digest()) for s in ids))).encode()).hexdigest()
            src=RelationSource.observe(f'lex:{row}',pr,[('has_sense',s) for s in ids]);self._compiled[row]=RelationMicrozone(self.atlas,src)
        return self._compiled[row]
    def _definition(self,sid,p):
        if sid not in self._gloss:
            r=self._records[sid];cues=tuple(self._encoder(w) for w in r.gloss_words[:32]);z=self.composer.compose(cues,expected_pin=p.context)
            if len(self._gloss)>=4096:self._gloss.clear()
            self._gloss[sid]=z
        return self._gloss[sid]
    def query(self,word_cue,context_cues,*,expected_pin,widths=(256,512,1024)):
        with self._lock:
            if not self.current(expected_pin):return None
            if type(widths)is not tuple or tuple(sorted(set(widths)))!=widths or any(type(w)is not int or not 1<=w<=self.atlas.width for w in widths):raise ValueError('ordered relation prefix budget')
            word=self.base.admit_prepared(word_cue,expected_pin=expected_pin.context)
            if word is None:return None
            zone=self._member(word.row)
            if zone is None:return SenseHypotheses(expected_pin,word,None,None,(),'no_observed_membership')
            key=(word.row,widths)
            if key in self._decoded:receipt=self._decoded[key]
            else:
                receipt=None
                for w in widths:
                    q=zone.hypotheses('has_sense',w,expected_pin=zone.pin());receipt=zone.qualify(q,expected_pin=zone.pin()) if q is not None else None
                    if receipt is not None:break
                self._decoded[key]=receipt
            if receipt is not None and receipt.candidate.pin!=zone.pin():raise ValueError('stale decoded membership')
            if receipt is None:return SenseHypotheses(expected_pin,word,None,None,(),'membership_uncertain')
            context=self.composer.compose(context_cues,expected_pin=expected_pin.context);found=[]
            for sid in receipt.candidate.targets:
                defn=None if context is None else self._definition(sid,expected_pin)
                score=None if context is None or defn is None else float(context[1]@defn[1])
                found.append((sid,score,self._records[sid].digest()))
            if not self.current(expected_pin):return None
            found.sort(key=lambda z:(z[1] is None,-z[1] if z[1] is not None else 0.,z[0]))
            # Ranking is inference, never contextual confirmation.
            status='context_ranked' if context is not None and any(x[1] is not None for x in found) else 'observed_membership_only'
            return SenseHypotheses(expected_pin,word,receipt,None if context is None else context[0],tuple(found),status)
    def requalify(self,result,word_cue,context_cues,*,expected_pin,widths=(256,512,1024)):
        if type(result)is not SenseHypotheses or result.pin!=expected_pin:return None
        q=self.query(word_cue,context_cues,expected_pin=expected_pin,widths=widths)
        return q if q==result else None
    def _valid_record(self,r):
        return type(r)is SenseRecord and r==SenseRecord.observe(r.synset,r.raw_pin,r.members,r.gloss_words) and r.synset in self.atlas.index and not any(i>=self.base.n or f'lex:{i}' not in self.atlas.index for i in r.members)
    def _publish_record(self,source,old,new,retired,versions):
        # Caller holds lexical and corpus owner locks. Stage all changed
        # memberships and next complete source digest before publishing.
        records=dict(self._records)
        if new is None:del records[source]
        else:records[source]=new
        oldrows=set(() if old is None else old.members);newrows=set(() if new is None else new.members);affected=oldrows|newrows;stage={}
        for i in affected:
            x=set(self._members.get(i,()))
            if i in oldrows:
                if source not in x:raise ValueError('inconsistent current lexical membership')
                x.remove(source)
            if i in newrows:x.add(source)
            stage[i]=x
        stage_merkle=None if self._merkle is None else self._merkle.stage(self.atlas.index[source],tombstone_leaf(source) if new is None else record_leaf(source,new.digest()))
        next_pin=self._pin_for(records,retired,self._generation+1,None if stage_merkle is None else stage_merkle.new_root)
        if stage_merkle is not None:self._merkle.commit(stage_merkle)
        self._records=records;self._retired=retired;self._source_versions[source]=versions
        for i,x in stage.items():
            if x:self._members[i]=x
            else:self._members.pop(i,None)
            self._compiled.pop(i,None)
        for k in tuple(self._decoded):
            if k[0] in affected:del self._decoded[k]
        self._gloss.pop(source,None);self._generation+=1;self._pin=next_pin;return next_pin
    def admit_source(self,record,*,expected_pin):
        """Add a newly observed lexical record, never inferred sense output."""
        with self._lock,self.base._lock:
            if not self.current(expected_pin) or not self._valid_record(record) or record.synset in self._records or record.synset in self._retired:raise ValueError('new current lexical source required')
            return self._publish_record(record.synset,None,record,self._retired.copy(),{record.raw_pin})
    def replace_source(self,record,*,expected_pin,expected_source):
        """Replace an existing observed lexical source snapshot atomically.
        Raw version replay protection is process-local, not external auth.
        """
        with self._lock,self.base._lock:
            if not self.current(expected_pin) or not self._valid_record(record):raise ValueError('current lexical source required')
            old=self._records.get(record.synset)
            if old is None or old.digest()!=expected_source:raise ValueError('current lexical record required')
            seen=self._source_versions.get(record.synset,set())|{old.raw_pin}
            if record.raw_pin in seen:raise ValueError('fresh observed lexical version required')
            return self._publish_record(record.synset,old,record,self._retired.copy(),seen|{record.raw_pin})
    def revoke(self,source,*,expected_pin,expected_source):
        with self._lock,self.base._lock:
            if not self.current(expected_pin) or source not in self._records or self._records[source].digest()!=expected_source:raise ValueError('current lexical source required')
            old=self._records[source]
            return self._publish_record(source,old,None,self._retired|{source},self._source_versions.get(source,set())|{old.raw_pin})
    def refresh_context(self,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or expected_pin.context==self.base.pin():raise ValueError('changed current corpus required')
            self._gloss.clear();self._generation+=1;self._pin=self._make_pin();return self._pin
    def diagnostic_membership(self,row):
        with self._lock:
            m=self._member(row);return None if m is None else m.diagnostic()
