"""Context inferred from raw sensors, learned marker features and independent witnesses.
Training assignments come from unsupervised context anchors, not true context IDs.
Current query targets are absent from this module's interface. A real observed
prior switch and hypothetical future switch are deliberately distinguished.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'wave2'),str(ROOT/'wave3')]
from relation_learning import tokens,require
from generalized_relations import CuePlanner,Step
from context_relations import ScopedModels,ScopedStep
from context_discovery import discover,training_assign,sensory_candidates

@dataclass(frozen=True)
class SensorObservation:
    identity:str
    context_sensor:tuple[float,...]
    entity_sensor:tuple[float,...]
@dataclass(frozen=True)
class RelationObservation:
    context_sensor:tuple[float,...]
    cue:tuple[str,...]
    before:str
    after:str|None
@dataclass(frozen=True)
class MarkerObservation:
    context_sensor:tuple[float,...]
    raw_words:tuple[str,...]
@dataclass(frozen=True)
class SwitchObservation:
    cue:tuple[str,...]
    before_sensor:tuple[float,...]
    after_sensor:tuple[float,...]
@dataclass(frozen=True)
class Witness:
    event_id:str
    tick:int
    before:str
    cue:tuple[str,...]
    observed_after:str
@dataclass(frozen=True)
class Request:
    raw_query:tuple[str,...]
    current_sensor:tuple[float,...]|None=None
    current_marker:tuple[str,...]=()
    previous_sensor:tuple[float,...]|None=None
    previous_marker:tuple[str,...]=()
    observed_prior_switch:tuple[str,...]|None=None
    observed_witnesses:tuple[Witness,...]=()
    query_tick:int=100
@dataclass(frozen=True)
class Decision:
    identity:str|None
    status:str
    identity_path:tuple[str,...]=()
    inferred_context_path:tuple[str,...]=()
    inferred_current_context:str|None=None
    witness_matches:int=0
    candidate_count:int=0
    failed_step:int|None=None


class DiscoveredContextKnowledge:
    """One actual inferred context assignment per admitted training observation."""
    def __init__(self,identities,groundings,anchors,sensors,relations,markers,switches,commands):
        self.ids=frozenset(identities);self.discovery=discover(anchors);self.context_ids=frozenset(x.uid for x in self.discovery.clusters)
        assigned=defaultdict(lambda:defaultdict(list));rejected=Counter()
        require(len(sensors)<=16384 and len(relations)<=8192 and len(markers)<=1024 and len(switches)<=1024,'bounded observed training receipts')
        for r in sensors:
            require(type(r)is SensorObservation and r.identity in self.ids,'observed stable sensory identity')
            c=training_assign(self.discovery,r.context_sensor)
            if c is None:rejected['sensor']+=1;continue
            assigned[c][r.identity].append(r.entity_sensor)
        # Equal fixed actual repeat count per admitted identity; no outcome-based
        # selection. If context sample coverage is insufficient, withhold chart.
        self.raw_contexts={}
        for c,rs in assigned.items():
            if len(rs)<4:rejected['context_inventory']+=1;continue
            n=min(map(len,rs.values()));n-=n%2
            if n<4:rejected['context_repeat']+=1;continue
            self.raw_contexts[c]={u:tuple(v[:n])for u,v in rs.items()}
        self.relation_cues=frozenset(tokens(r.cue)for r in relations);self.switch_cues=frozenset(tokens(r.cue)for r in switches)
        require(not self.relation_cues&self.switch_cues,'observed cue has conflicting operation kind')
        self.steps=[]
        for r in relations:
            require(type(r)is RelationObservation and r.before in self.ids and (r.after is None or r.after in self.ids),'observed transition identity scope')
            c=training_assign(self.discovery,r.context_sensor);roster=self.raw_contexts.get(c,{})
            if c is None or r.before not in roster or (r.after is not None and r.after not in roster):rejected['relation']+=1;continue
            self.steps.append(ScopedStep(c,r.cue,r.before,r.after))
        words=defaultdict(set)
        self.marker_train=[]
        for r in markers:
            require(type(r)is MarkerObservation,'observed lexical context marker');raw=tokens(r.raw_words);c=training_assign(self.discovery,r.context_sensor)
            if c is None:rejected['marker']+=1;continue
            self.marker_train.append((raw,c))
            for w in set(raw):words[w].add(c)
        self.marker_words={w:frozenset(v)for w,v in words.items()}
        switch_records=defaultdict(list)
        for r in switches:
            require(type(r)is SwitchObservation,'observed context switch');tokens(r.cue);a=training_assign(self.discovery,r.before_sensor);b=training_assign(self.discovery,r.after_sensor)
            if a is None or b is None:rejected['switch']+=1;continue
            switch_records[(a,r.cue)].append(b)
        self.switch_graph={};self.switch_conflicts=set()
        for k,vals in switch_records.items():
            if len(set(vals))>1:self.switch_conflicts.add(k)
            elif len(vals)>=2:self.switch_graph[k]=vals[0]
            else:rejected['switch_single_witness']+=1
        self.rejected=dict(rejected)
        # Query planner learns raw cue signatures from actual observed event types;
        # separate operation kind is training evidence, not inference argument.
        dummy=next(iter(self.ids));self.planner=CuePlanner(self.ids,groundings,[Step(c,dummy,dummy)for c in sorted(self.relation_cues|self.switch_cues)],commands)
        self.arms={a:ScopedModels(self.raw_contexts,self.steps,(),a)for a in ('local_chart','dense','graph')} if self.raw_contexts and self.steps else {}
    def lexical(self,words):
        if not words:return self.context_ids,'missing_marker',False
        words=tokens(words);inform=[self.marker_words[w]for w in words if w in self.marker_words and self.marker_words[w]!=self.context_ids]
        if not inform:return self.context_ids,'unavailable_marker_evidence',False
        cand=frozenset.intersection(*inform)
        if not cand:return cand,'conflicting_marker_evidence',False
        return cand,'reliable_marker'if len(cand)==1 else 'ambiguous_marker',len(cand)==1
    def direct(self,sensor,marker):
        a,ss,sd=sensory_candidates(self.discovery,sensor);b,ls,ld=self.lexical(marker)
        if not a:return a,ss,False
        if not b:return b,ls,False
        c=a&b
        if not c:return c,'context_evidence_conflict',False
        return c,'direct_evidence',bool(len(c)==1 and (sd or ld))
    def _step(self,arm,c,uid,cue):
        m=self.arms.get(arm)
        if m is None or c not in m.contexts or uid not in m.contexts[c] or cue not in m.cues[c]:return None,'unavailable_context_relation_support'
        y,st=m.models[c].step(uid,cue)
        if y is not None and y not in m.contexts[c]:return None,'unregistered_context_output'
        return y,st
    def decide(self,req,arm='local_chart',use_witness=True):
        require(type(req)is Request and arm in ('local_chart','dense','graph') and type(use_witness)is bool,'declared context inference arm');uid,cues,status=self.planner.parse(req.raw_query)
        if status!='ok':return Decision(None,status)
        require(type(req.query_tick)is int and req.query_tick>0 and type(req.observed_witnesses)is tuple and len(req.observed_witnesses)<=8,'bounded prior observed witness scope')
        witness_ids=set();wkeys=set();last=-1
        for w in req.observed_witnesses:
            require(type(w)is Witness and type(w.event_id)is str and w.event_id not in witness_ids and type(w.tick)is int and last<w.tick<req.query_tick and w.before in self.ids and w.observed_after in self.ids and w.before!=uid and w.cue in self.relation_cues and (w.before,w.cue)not in wkeys,'independent prior actual witness, not query target/duplicate')
            witness_ids.add(w.event_id);wkeys.add((w.before,w.cue));last=w.tick
        cand,status,direct=self.direct(req.current_sensor,req.current_marker)
        if not cand:return Decision(None,status)
        switch_unknown=False;switch_supported=False
        if req.observed_prior_switch is not None:
            require(req.observed_prior_switch in self.switch_cues,'known observed switch cue')
            previous,pst,prior_direct=self.direct(req.previous_sensor,req.previous_marker)
            if not previous:return Decision(None,pst)
            if len(previous)==1 and prior_direct:
                c=next(iter(previous));key=(c,req.observed_prior_switch)
                if key in self.switch_conflicts:return Decision(None,'contradictory_observed_switch')
                out=self.switch_graph.get(key)
                if out is not None:
                    cand=cand&{out};switch_supported=True
                    if not cand:return Decision(None,'observed_switch_context_conflict')
                else:switch_unknown=True
            else:switch_unknown=True
        # Missing/ambiguous context with incomplete discovered anchor coverage
        # cannot safely identify novel or merged context classes by exclusion.
        if not self.discovery.complete_support and not direct and not switch_supported:return Decision(None,'incomplete_discovered_context_support',candidate_count=len(cand))
        positives={c:0 for c in cand};survivors=set(cand)
        if use_witness:
            for w in req.observed_witnesses:
                for c in tuple(survivors):
                    y,st=self._step(arm,c,w.before,w.cue)
                    if (y is not None and y!=w.observed_after) or st=='observed_closed_domain':survivors.remove(c)
                    elif y==w.observed_after:positives[c]+=1
                    # Unavailable rival remains; absence of evidence is not contradiction.
        if not survivors:return Decision(None,'witness_context_conflict',candidate_count=0)
        if len(survivors)!=1:return Decision(None,'ambiguous_context',candidate_count=len(survivors))
        c=next(iter(survivors));matched=positives[c]
        # An actually observed switch lacking a learned transition map must be
        # resolved by two independent post-switch witnesses, even if a lone
        # contextual hint points at one cluster. Never invent the missing edge.
        if (switch_unknown or (not direct and not switch_supported)) and matched<2:
            return Decision(None,'insufficient_independent_context_witnesses',witness_matches=matched,candidate_count=1)
        current=c;path=[uid];contexts=[]
        for i,cue in enumerate(cues):
            if cue in self.switch_cues:
                key=(c,cue)
                if key in self.switch_conflicts:return Decision(None,'contradictory_hypothetical_switch',tuple(path),tuple(contexts),current,matched,1,i)
                next_c=self.switch_graph.get(key)
                if next_c is None:return Decision(None,'unseen_hypothetical_switch',tuple(path),tuple(contexts),current,matched,1,i)
                c=next_c
                if uid not in self.raw_contexts.get(c,{}):return Decision(None,'identity_not_grounded_in_switched_context',tuple(path),tuple(contexts),current,matched,1,i)
                contexts.append(c);continue
            y,st=self._step(arm,c,uid,cue)
            if y is None:return Decision(None,st,tuple(path),tuple(contexts),current,matched,1,i)
            uid=y;path.append(uid);contexts.append(c)
        return Decision(uid,'observed_identity',tuple(path),tuple(contexts),current,matched,1)
