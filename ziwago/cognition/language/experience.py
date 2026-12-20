"""Teaching-set diagnostic only. No imports from inference and no effect on token scores.

For two alternative views of an event, their two target identities give one
unsigned incidence row. A null vector satisfies z[a] = -z[b] on each edge.
A connected component with an odd cycle forces z=0. Every other component,
including an isolated identity, supports exactly one independent ambiguity.
"""
from collections import deque


def coverage(vocabulary, pairs):
    """Report exact rank and single-edge repairs for distinct-identity pairs."""
    names = tuple(vocabulary)
    index = {x:i for i,x in enumerate(names)}
    if not names or len(index) != len(names):
        raise ValueError("Expected distinct identities")
    n = len(names)
    adjacent = [set() for _ in names]
    for pair in pairs:
        if isinstance(pair, (str, bytes)):
            raise ValueError("Expected a pair of identities")
        try:
            a,b = pair
            i,j = index[a], index[b]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("Invalid pair or unknown identity") from exc
        if i == j:
            raise ValueError("Expected distinct participants")
        adjacent[i].add(j)
        adjacent[j].add(i)
    sign = [0]*n
    directions = []
    for i in range(n):
        if sign[i]:
            continue
        sign[i] = 1
        members = []
        visit = deque([i])
        bipartite = True
        while visit:
            u = visit.popleft()
            members.append(u)
            for v in adjacent[u]:
                if not sign[v]:
                    sign[v] = -sign[u]
                    visit.append(v)
                elif sign[v] == sign[u]:
                    bipartite = False
        if bipartite:
            direction = [0]*n
            for u in members:
                direction[u] = sign[u]
            directions.append(direction)
    # A row increases rank exactly when it is not orthogonal to the nullspace.
    augmenting = [(a, names[j]) for i,a in enumerate(names) for j in range(i+1, n)
                  if any(v[i] + v[j] for v in directions)]
    return dict(rank=n-len(directions), nullity=len(directions), missing=directions,
                augmenting=augmenting)


class ActiveExperience:
    """Evidence about completed paired lessons, separate from decoder state.

    A proposed batch is a list of anonymous participant pairs only. Eligibility
    comes from the teaching source. The policy never receives answer texts,
    scores, test examples or the mapping from a person to a grammatical role.
    """
    def __init__(self, vocabulary):
        self.vocabulary = tuple(vocabulary)
        if not self.vocabulary or len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("Distinct identities required")
        self._index = {v: i for i,v in enumerate(self.vocabulary)}
        self._attempts = {}

    def _edge(self, pair):
        if not isinstance(pair,(tuple,list)) or len(pair)!=2:
            raise ValueError("A lesson must join two identities")
        a,b = pair
        if a==b or a not in self._index or b not in self._index:
            raise ValueError("Unknown or identical participants")
        return (a,b) if self._index[a]<self._index[b] else (b,a)

    def observe(self, key, pair, *, observed, committed):
        if (not isinstance(key,str) or not key.strip() or type(committed) is not bool
                or not isinstance(observed,(list,tuple)) or len(observed)!=2
                or any(type(v) is not bool for v in observed)):
            raise ValueError("Invalid teaching receipt")
        edge = self._edge(pair)
        previous = self._attempts.get(key)
        if previous is not None:
            if edge != previous[0]:
                raise ValueError("A lesson id cannot change participants")
            if previous[1] and all(previous[2]):
                return False
        self._attempts[key] = (edge, committed, tuple(observed))
        return committed and all(observed)

    def contains(self, key):
        return key in self._attempts and self._attempts[key][1] and all(self._attempts[key][2])

    def _completed(self):
        return [v[0] for k,v in self._attempts.items() if self.contains(k)]

    def extended(self,full_vocabulary):
        """Append new identities, preserving all prior attempts on a fork."""
        names=list(full_vocabulary)
        if tuple(names[:len(self.vocabulary)])!=self.vocabulary:
            raise ValueError("Existing identity order must be a prefix")
        return type(self).from_state(dict(self.state_dict(),vocabulary=names))

    def stats(self):
        pairs = self._completed()
        n = len(self.vocabulary)
        return dict(**coverage(self.vocabulary,pairs),completed=len(pairs),
                    attempted=len(self._attempts),unseen_edges=n*(n-1)//2-len(set(pairs)))

    def gains(self, options):
        old = set(self._completed())
        rank = coverage(self.vocabulary,old)["rank"]
        scores = {}
        for key,batch in options.items():
            if not isinstance(key,str) or not key.strip():
                raise ValueError("Missing source identifier")
            edges = [self._edge(pair) for pair in batch]
            if (len(edges)*2 != len(self.vocabulary)
                    or {v for pair in edges for v in pair} != set(self.vocabulary)):
                raise ValueError("Each offered batch must expose each participant once")
            new = set(edges) - old
            scores[key] = (coverage(self.vocabulary, old|new)["rank"]-rank, len(new))
        return scores

    def propose(self, options):
        scores = self.gains(options)
        useful = [k for k in scores if scores[k][1]]
        return min(useful, key=lambda k: (-scores[k][0],-scores[k][1],k), default=None)

    def unobserved(self, pairs):
        complete = set(self._completed())
        return [pair for pair in pairs if self._edge(pair) not in complete]

    def single_partner(self):
        """Removing this identity's sole partner would erase all its support."""
        partners={key:set() for key in self.vocabulary}
        for a,b in self._completed():
            partners[a].add(b)
            partners[b].add(a)
        return {key:next(iter(group)) for key,group in partners.items() if len(group)==1}

    def diversify(self, options):
        """Request the smallest new subset within an equal-exposure offer.

        A fully ranked graph can still contain a leaf. Extra exposures to
        that same partner cannot test whether the identity generalizes.
        """
        leaves=self.single_partner()
        batches={key:list(pairs) for key,pairs in options.items()}
        self.gains(batches)  # check offer balance
        requests={}
        for key,batch in batches.items():
            needed=[p for p in self.unobserved(batch) if any(i in leaves for i in p)]
            fixed=set(leaves).intersection(v for pair in needed for v in pair)
            if fixed:
                requests[key]=(len(fixed),needed)
        if not requests:
            return None
        winner=min(requests,key=lambda k:(-requests[k][0],len(requests[k][1]),k))
        return winner,requests[winner][1]

    def repair(self, probes):
        """Find a recurring prediction error among equally supported lessons.

        A probe must be externally verified and have a fresh physical trace
        at each decision. Never promote a model's own answer to a target.
        Compare batches with equal participant and token budgets.
        """
        errors = {}
        blocked = []
        size = None
        seen = set()
        completed = set(self._completed())
        for key,batch in probes.items():
            if not isinstance(key,str) or not key or not batch:
                raise ValueError("Missing probe identity or teaching data")
            mistakes = 0
            participants = []
            total = 0
            usable = True
            for item in batch:
                pair = item["pair"]
                edge = self._edge(pair)
                uid = item["uid"]
                if not isinstance(uid,str) or not uid or uid in seen or self.contains(uid):
                    raise ValueError("Duplicate or committed teaching probe")
                seen.add(uid)
                if edge not in completed:
                    raise ValueError("Unseen pair belongs to exploration")
                participants.extend(pair)
                gold = item["targets"]
                if len(gold)!=2 or not all(gold) or [v[0] for v in gold]!=list(pair):
                    raise ValueError("Both perspectives must identify their participant")
                predicted = item["predictions"]
                labels = list(gold[0])+list(gold[1])
                if len(predicted)!=len(labels) or len(item["flags"])!=len(labels):
                    raise ValueError("Wrong number of decisions")
                if (item.get("verified") is not True or not all(v is True for v in item["flags"])
                        or any(p is None for p in predicted)):
                    usable = False
                mistakes += sum(a!=b for a,b in zip(predicted,labels))
                total += len(labels)
            if (set(participants)!=set(self.vocabulary) or len(set(participants))!=len(participants)
                    or (size is not None and size!=total)):
                raise ValueError("Unbalanced diagnostic batches")
            size=total
            if usable:
                errors[key]=mistakes
            else:
                blocked.append(key)
        candidate = min(errors, key=lambda k:(-errors[k],k), default=None)
        selected = candidate if candidate is not None and errors[candidate] else None
        return dict(selected=selected,errors=errors,blocked=blocked,decisions_per_batch=size)

    def state_dict(self):
        return dict(version=1, vocabulary=list(self.vocabulary),
                    receipts=[(key,list(edge),committed,list(observed))
                              for key,(edge,committed,observed) in self._attempts.items()])

    @classmethod
    def from_state(cls, state):
        if (not isinstance(state,dict) or set(state)!={"version","vocabulary","receipts"}
                or state["version"]!=1):
            raise ValueError("Unknown experience format")
        obj = cls(state["vocabulary"])
        for key,pair,committed,observed in state["receipts"]:
            if key in obj._attempts:
                raise ValueError("Duplicate teaching receipt")
            obj.observe(key,pair,committed=committed,observed=observed)
        return obj
