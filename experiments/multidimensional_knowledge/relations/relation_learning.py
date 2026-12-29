"""Synthetic, detached compositional relation learning from observed transitions.

Stable identities expose sparse *observed* categorical coordinates. Relation
maps, lexical cues, mention and query roles are learned from training records.
Inference receives raw token sequences; no latent operator, source/destination
role tag, target, external parser, or native owner is supplied. Unknown and
ambiguous observations abstain. This is not a native language model.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
import math
from typing import Iterable

MAX_TOKENS = 64
MAX_ENTITIES = 4096
MAX_SLOTS = 8
MAX_VALUES = 32
MAX_RECORDS = 8192


def require(ok, msg):
    if not ok: raise ValueError(msg)


def tokens(x):
    require(type(x) is tuple and 0<len(x)<=MAX_TOKENS and all(type(t) is str and 0<len(t)<=64 and not any(c.isspace() for c in t) for t in x),'bounded immutable raw token sequence')
    return x


@dataclass(frozen=True)
class Result:
    identity: str | None
    status: str
    path: tuple[str,...] = ()
    coordinates: tuple[int,...] | None = None
    virtual_role_addresses: tuple[int,...] = ()
    inferred_query_slot: int | None = None


class SparseIdentitySpace:
    """Fixed identity namespace with supplied sparse categorical observations.

    Slot/value semantics are *not* learned: they are explicit observed sensor
    coordinates in this synthetic experiment. Roles and transforms are learned.
    No identity is manufactured from an unregistered coordinate combination.
    """
    def __init__(self, observations, sizes):
        require(type(sizes) is tuple and 1<=len(sizes)<=MAX_SLOTS and all(type(k)is int and 2<=k<=MAX_VALUES for k in sizes),'bounded slot sizes')
        self.sizes=sizes;self.by_id={};self.by_coord={}
        require(0<len(observations)<=MAX_ENTITIES,'bounded identity inventory')
        for uid,coords in observations:
            require(type(uid)is str and 0<len(uid)<=64 and uid not in self.by_id,'unique stable identity')
            require(type(coords)is tuple and len(coords)==len(sizes) and all(type(v)is int and 0<=v<s for v,s in zip(coords,sizes)) and coords not in self.by_coord,'unique observed coordinates')
            self.by_id[uid]=coords;self.by_coord[coords]=uid
    def sparse(self,uid):
        """Exact observed active addresses, one per independently supplied slot."""
        x=self.by_id[uid];offset=0;out=[]
        for value,s in zip(x,self.sizes):out.append(offset+value);offset+=s
        return tuple(out)


@dataclass(frozen=True)
class Grounding:
    # The observed identity and alias are training-grounding evidence, not inference tags.
    identity: str
    alias: str
    context: tuple[str,...]


@dataclass(frozen=True)
class Mention:
    identity: str
    index: int
    alias: str


class GroundedMentions:
    def __init__(self, space, groundings):
        require(0<len(groundings)<=MAX_RECORDS,'bounded grounding data');self.space=space
        self.aliases=defaultdict(set);self.context=defaultdict(Counter);self.known=set()
        for g in groundings:
            require(type(g)is Grounding and g.identity in space.by_id,'known observed grounding identity');tokens((g.alias,));tokens(g.context)
            self.aliases[g.alias].add(g.identity);self.known.add(g.alias);self.known.update(g.context)
            self.context[(g.alias,g.identity)].update(g.context)
        self.aliases={k:frozenset(v)for k,v in self.aliases.items()}
    def resolve(self, text):
        """Raw learned aliases, local context evidence only; no role input."""
        text=tokens(text);out=[]
        for i,t in enumerate(text):
            if t not in self.aliases:continue
            candidates=self.aliases[t]
            if len(candidates)==1:uid=next(iter(candidates))
            else:
                local=tuple(x for j,x in enumerate(text)if abs(j-i)<=2 and j!=i and x not in self.aliases)
                scored=[]
                for uid in sorted(candidates):
                    own=self.context[t,uid];others=tuple(self.context[t,x]for x in candidates if x!=uid)
                    # Only rival-distinguishing observed context counts; ambiguity abstains.
                    evidence=sum(own[x]>0 and not any(v[x]>0 for v in others)for x in local)
                    scored.append((evidence,uid))
                scored.sort(reverse=True)
                if scored[0][0]<=0 or (len(scored)>1 and scored[0][0]==scored[1][0]):return (), 'ambiguous_identity'
                uid=scored[0][1]
            out.append(Mention(uid,i,t))
        return tuple(out), 'ok'


@dataclass(frozen=True)
class Transition:
    """Observed causal source state, performed raw cue, observed terminal state."""
    cue: tuple[str,...]
    start: str
    end: str


@dataclass(frozen=True)
class DirectionalMap:
    # Each destination slot binds to one inferred source slot and learned mapping.
    choices: tuple[tuple[int,tuple[int,...]],...]
    support: int
    def apply(self,coords):return tuple(table[coords[src]]for src,table in self.choices)


def induce_map(space, transitions):
    """Infer deterministic full-coverage slot bindings; ambiguity => abstain.

    This hypothesis class is deliberately restricted to bijective per-slot
    transformations. No arbitrary nonlinear relation or topology claim.
    """
    require(0<len(transitions)<=MAX_RECORDS,'bounded observed transitions')
    xs=[space.by_id[r.start]for r in transitions];ys=[space.by_id[r.end]for r in transitions]
    choices=[]
    for dest,nout in enumerate(space.sizes):
        candidates=[]
        for src,nin in enumerate(space.sizes):
            if nout!=nin:continue
            table={};valid=True
            for x,y in zip(xs,ys):
                key=x[src];value=y[dest]
                if key in table and table[key]!=value:valid=False;break
                table[key]=value
            if valid and set(table)==set(range(nin)) and set(table.values())==set(range(nout)):
                candidates.append((src,tuple(table[k]for k in range(nin))))
        if len(candidates)!=1:return None, 'incomplete_or_ambiguous_coordinate_binding'
        choices.append(candidates[0])
    if len({s for s,_ in choices})!=len(space.sizes):return None,'not_a_permutation_of_source_slots'
    model=DirectionalMap(tuple(choices),len(transitions))
    if not all(model.apply(x)==y for x,y in zip(xs,ys)):return None,'observed_transition_conflict'
    return model,'learned'


class LearnedRelations:
    def __init__(self,space,groundings,observed,command_examples):
        require(0<len(observed)<=MAX_RECORDS,'bounded observed training transitions');self.space=space;self.mentions=GroundedMentions(space,groundings);self.groups=defaultdict(list);self.exact={}
        for r in observed:
            require(type(r)is Transition and r.start in space.by_id and r.end in space.by_id,'known actual observed endpoints');tokens(r.cue)
            self.groups[r.cue].append(r);k=(r.start,r.cue)
            if k in self.exact and self.exact[k]!=r.end:raise ValueError('conflicting observed transition table')
            self.exact[k]=r.end
        self.models={};self.status={}
        for cue,rs in self.groups.items():self.models[cue],self.status[cue]=induce_map(space,rs)
        self.known=set(self.mentions.known)|{x for c in self.groups for x in c}
        for ex in command_examples:self.known.update(tokens(ex))
    def _plan(self,text):
        text=tokens(text);ms,status=self.mentions.resolve(text)
        if status!='ok':return None,(),status
        if len(ms)!=1:return None,(),'missing_or_multiple_start_identity'
        if any(x not in self.known for x in text):return None,(),'unknown_raw_cue_or_context'
        spans=[]
        for i in range(len(text)):
            for cue in self.groups:
                if text[i:i+len(cue)]==cue:spans.append((i,i+len(cue),cue))
        spans.sort()
        if any(a[1]>b[0]for a,b in zip(spans,spans[1:])):return None,(),'ambiguous_overlapping_cues'
        if any(a<=ms[0].index<b for a,b,_ in spans):return None,(),'cue_entity_collision'
        if not spans:return None,(),'no_learned_relation_cue'
        # If stray relation-valued token wasn't part of any complete cue, abstain.
        cue_vocab={t for c in self.groups for t in c};occupied={i for a,b,_ in spans for i in range(a,b)}
        if any(t in cue_vocab and i not in occupied for i,t in enumerate(text)):return None,(),'incomplete_relation_cue'
        return ms[0].identity,tuple(c for _,_,c in spans),'ok'
    def infer(self,text,mode='ordered'):
        require(mode in ('ordered','bag','exact') and type(mode)is str,'known comparison mode')
        start,cues,status=self._plan(text)
        if status!='ok':return Result(None,status)
        if mode=='bag':cues=tuple(sorted(cues)) # matched learned map but order erased
        cur=start;path=[cur]
        for cue in cues:
            if mode=='exact':
                dest=self.exact.get((cur,cue))
                if dest is None:return Result(None,'unseen_exact_transition',tuple(path))
            else:
                model=self.models[cue]
                if model is None:return Result(None,self.status[cue],tuple(path))
                x=self.space.by_id[cur];y=model.apply(x);dest=self.space.by_coord.get(y)
                if dest is None:return Result(None,'unregistered_composed_identity',tuple(path))
            cur=dest;path.append(cur)
        return Result(cur,'observed_identity',tuple(path),self.space.by_id[cur])


@dataclass(frozen=True)
class RoleObservation:
    scene: tuple[str,...]
    question: tuple[str,...]
    observed_start: str
    observed_end: str
    observed_answer: str


def _logodds(count_a,count_b,feature):
    return math.log((count_a[feature]+1)/(count_b[feature]+1))


class LearnedRoleBinder:
    """Learn sparse virtual endpoint roles from observed start/end trajectories.

    Role coordinates 0 and 1 mean observed source/terminal *time slots*, not
    grammatical labels supplied at inference. The question role and mention
    assignment are inferred from training co-occurrences of raw cue features.
    """
    def __init__(self,space,groundings,observations):
        require(0<len(observations)<=MAX_RECORDS,'bounded role observations');self.mentions=GroundedMentions(space,groundings);self.space=space
        self.mcounts=(Counter(),Counter());self.qcounts=(Counter(),Counter());self.known_scene=set(self.mentions.known);self.known_q=set();self.memo={}
        for o in observations:
            require(type(o)is RoleObservation and o.observed_start!=o.observed_end and o.observed_answer in (o.observed_start,o.observed_end),'actual role supervision from observed endpoint identity')
            scene=tokens(o.scene);q=tokens(o.question);self.known_scene.update(scene);self.known_q.update(q)
            ms,stat=self.mentions.resolve(scene)
            require(stat=='ok' and len(ms)==2 and {m.identity for m in ms}=={o.observed_start,o.observed_end},'observed endpoint mentions not uniquely grounded')
            for rank,m in enumerate(ms):
                slot=0 if m.identity==o.observed_start else 1
                self.mcounts[slot].update(self._features(scene,m,rank))
            qrole=0 if o.observed_answer==o.observed_start else 1;self.qcounts[qrole].update(set(q))
            key=scene,q
            if key in self.memo and self.memo[key]!=o.observed_answer:raise ValueError('conflicting observed role answer')
            self.memo[key]=o.observed_answer
    def _features(self,scene,m,rank):
        # Lexical identities/alias are masked in context; no special role words.
        out=[('mention_order',rank)]
        for d in (-2,-1,1,2):
            j=m.index+d
            if 0<=j<len(scene):out.append((d,'<observed_entity>'if scene[j] in self.mentions.aliases else scene[j]))
        return tuple(out)
    @staticmethod
    def _choose(score):
        return None if abs(score)<=1e-12 else 0 if score>0 else 1
    def infer(self,scene,question,mode='learned'):
        require(mode in ('learned','position','exact'),'known role comparison mode');scene=tokens(scene);question=tokens(question)
        if any(t not in self.known_scene for t in scene) or any(t not in self.known_q for t in question):return Result(None,'unknown_raw_context_or_question')
        ms,stat=self.mentions.resolve(scene)
        if stat!='ok':return Result(None,stat)
        if len(ms)!=2 or ms[0].identity==ms[1].identity:return Result(None,'missing_or_duplicate_observed_roles')
        if mode=='exact':
            out=self.memo.get((scene,question));return Result(out,'observed_identity'if out else 'unseen_exact_scene')
        qscore=math.fsum(_logodds(*self.qcounts,x)for x in set(question));qrole=self._choose(qscore)
        if qrole is None:return Result(None,'ambiguous_query_role')
        if mode=='position':ordered=ms
        else:
            diffs=[math.fsum(_logodds(*self.mcounts,x)for x in self._features(scene,m,r))for r,m in enumerate(ms)]
            assignment=self._choose(diffs[0]-diffs[1])
            if assignment is None:return Result(None,'ambiguous_mention_role_assignment')
            ordered=ms if assignment==0 else ms[::-1]
        # Sparse virtual role coordinate bank: disjoint slot offsets, learned
        # mention assignment. Read queried bank and resolve stable observed UID;
        # never insert a target identity into the read path.
        width=sum(self.space.sizes)
        addresses=tuple(sorted(role*width+a for role,m in enumerate(ordered)for a in self.space.sparse(m.identity)))
        active={a-qrole*width for a in addresses if qrole*width<=a<(qrole+1)*width}
        pos=0;coords=[]
        for size in self.space.sizes:
            vals=[a-pos for a in active if pos<=a<pos+size]
            if len(vals)!=1:return Result(None,'invalid_sparse_role_coordinates')
            coords.append(vals[0]);pos+=size
        chosen=self.space.by_coord.get(tuple(coords))
        if chosen is None:return Result(None,'unregistered_bound_identity')
        return Result(chosen,'observed_identity',tuple(m.identity for m in ordered),tuple(coords),addresses,qrole)
