"""Synthetic context-scoped compositional relation learning with stable identity.

Context markers are learned from observed raw context phrases; inference accepts
raw words and never a context ID, latent coordinate, operator label or target.
Context switches preserve the observed UID, not arbitrary local coordinate IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from types import SimpleNamespace
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'wave2')]
from relation_learning import GroundedMentions,tokens,require
from sensory_chart import validated_means
from local_rank_chart import learn_local_rank_chart
from generalized_relations import Step,ChartRelation,DenseSensor,ExactGraph

@dataclass(frozen=True)
class ContextGrounding:
    context_identity:str
    phrase:tuple[str,...]

@dataclass(frozen=True)
class ScopedStep:
    context_identity:str
    cue:tuple[str,...]
    before:str
    after:str|None

@dataclass(frozen=True)
class Outcome:
    identity:str|None
    status:str
    path:tuple[str,...]
    completed_contexts:tuple[str,...]
    failed_step:int|None=None


class ContextPlanner:
    def __init__(self,identities,groundings,context_groundings,observed_steps,observed_commands):
        self.mentions=GroundedMentions(SimpleNamespace(by_id={i:None for i in identities}),groundings)
        mapping=defaultdict(set)
        require(0<len(context_groundings)<=256,'bounded observed context grounding')
        for g in context_groundings:
            require(type(g)is ContextGrounding and type(g.context_identity)is str and bool(g.context_identity),'observed context identity');mapping[tokens(g.phrase)].add(g.context_identity)
        self.context_markers={k:frozenset(v)for k,v in mapping.items()};self.cues=frozenset(tokens(s.cue)for s in observed_steps)
        self.known=set(self.mentions.known)|{w for v in self.context_markers for w in v}|{w for v in self.cues for w in v}
        for cmd in observed_commands:self.known.update(tokens(cmd))
    def parse(self,text):
        text=tokens(text)
        if any(t not in self.known for t in text):return None,(),'unknown_raw_context_or_cue'
        spans=[]
        for i in range(len(text)):
            for k,v in self.context_markers.items():
                if text[i:i+len(k)]==k:spans.append((i,i+len(k),'context',v))
            for cue in self.cues:
                if text[i:i+len(cue)]==cue:spans.append((i,i+len(cue),'cue',cue))
        spans.sort(key=lambda x:(x[0],x[1],x[2]))
        if not spans or any(a[1]>b[0]for a,b in zip(spans,spans[1:])):return None,(),'ambiguous_raw_context_or_cue'
        # Learned complete multi-token context/cue spans can contain a token
        # that is also a grounded entity alias (e.g. observed scene marker
        # with the same word as a name). A complete recognized phrase claims
        # those exact token positions; do not reparse them as extra mentions.
        used={i for a,b,_,_ in spans for i in range(a,b)};mask='__observed_scope__';require(mask not in self.known,'reserved observation span mask collision')
        text_for_mentions=tuple(mask if i in used else w for i,w in enumerate(text));ms,st=self.mentions.resolve(text_for_mentions)
        if st!='ok':return None,(),st
        if len(ms)!=1:return None,(),'missing_or_multiple_start_identity'
        relevant={w for k in self.context_markers for w in k}|{w for k in self.cues for w in k}
        # A standalone token that is a genuinely resolved stable identity is
        # not a partial context cue; every other uncovered cue word abstains.
        if any(w in relevant and i not in used and i!=ms[0].index for i,w in enumerate(text)):return None,(),'incomplete_context_or_cue'
        plan=[];active=None;pending=False
        for _,_,kind,value in spans:
            if kind=='context':
                if pending or len(value)!=1:return None,(),'ambiguous_unconsumed_context'
                active=next(iter(value));pending=True
            else:
                if active is None:return None,(),'missing_context_grounding'
                plan.append((active,value));pending=False
        if not plan or pending:return None,(),'missing_action_after_context'
        return ms[0].identity,tuple(plan),'ok'


class ScopedModels:
    """Independent per-context observation scopes; no cross-state repair.

    arm=local_chart uses each context's learned chart. global_chart uses
    pooled sensory chart but identical context-scoped transition data; dense
    uses same local sensory means and edges; graph uses same exact edges.
    A context can be sensory-grounded but have no learned relation evidence.
    """
    def __init__(self,raw_contexts,observed_steps,pooled_contexts,arm):
        require(arm in ('local_chart','global_chart','dense','graph'),'declared model arm');self.arm=arm;self.contexts={k:set(v)for k,v in raw_contexts.items()};self.all_ids=set().union(*self.contexts.values())
        self.charts={};self.models={};self.cues={};self.global_chart=None
        visits=defaultdict(list)
        require(0<len(observed_steps)<=8192,'bounded observed context steps')
        for r in observed_steps:
            require(type(r)is ScopedStep and r.context_identity in self.contexts and r.before in self.contexts[r.context_identity] and (r.after is None or r.after in self.contexts[r.context_identity]),'actual same-context observed transition')
            visits[r.context_identity].append(Step(tokens(r.cue),r.before,r.after))
        if arm=='global_chart':
            require(len(pooled_contexts)>=2 and all(self.contexts[c]==self.all_ids for c in pooled_contexts),'matched full-inventory pooled context scope')
            pooled={u:tuple(v for c in pooled_contexts for v in raw_contexts[c][u])for u in self.all_ids};self.global_chart,_=learn_local_rank_chart(pooled)
        for c,obs in raw_contexts.items():
            step=visits[c];self.cues[c]=frozenset(x.cue for x in step)
            if arm=='local_chart':
                chart,_=learn_local_rank_chart(obs);self.charts[c]=chart
                if step:self.models[c]=ChartRelation(chart,step,self.contexts[c])
            elif arm=='global_chart':
                if step:self.models[c]=ChartRelation(self.global_chart,step,self.all_ids)
            elif arm=='dense':
                _,means=validated_means(obs)
                if step:self.models[c]=DenseSensor(means,step)
            elif step:self.models[c]=ExactGraph(self.contexts[c],step)
    def infer(self,planner,text):
        uid,plan,status=planner.parse(text)
        if status!='ok':return Outcome(None,status,(),())
        path=[uid];contexts=[]
        for i,(ctx,cue)in enumerate(plan):
            if ctx not in self.contexts:return Outcome(None,'unknown_observed_context',tuple(path),tuple(contexts),i)
            if uid not in self.contexts[ctx]:return Outcome(None,'identity_not_grounded_in_context',tuple(path),tuple(contexts),i)
            if cue not in self.cues[ctx]:return Outcome(None,'no_context_relation_support',tuple(path),tuple(contexts),i)
            nxt,status=self.models[ctx].step(uid,cue)
            if nxt is None:return Outcome(None,status,tuple(path),tuple(contexts),i)
            if nxt not in self.contexts[ctx]:return Outcome(None,'unregistered_context_output',tuple(path),tuple(contexts),i)
            uid=nxt;path.append(uid);contexts.append(ctx)
        return Outcome(uid,'observed_identity',tuple(path),tuple(contexts))
