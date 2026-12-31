"""Witness-supported slot-local morphology with ambiguity refusal."""
from collections import defaultdict
from ..purple_vsa2_morph_proposals_p172.morph import rule,Proposal

def klass(c):return 'V' if c in 'aeiou' else 'Y' if c=='y' else 'C'
def features(s):
    z=''.join(klass(c) for c in s)
    return ((5,'tail3',s[-3:]),(4,'tail2',s[-2:]),(4,'last-class3',s[-1]+z[-3:]),(3,'last-class2',s[-1]+z[-2:]),(3,'last',s[-1]),(2,'class3-len',z[-3:]+str(len(s)<=4)),(2,'class3',z[-3:]),(1,'class2',z[-2:]),(0,'all','all'))
def abstract(s,f):
    rem,add=rule(s,f)
    if not rem and len(add)>1 and add[0]==s[-1] and add[1:] in ('ed','ing'):add='<LAST>'+add[1:]
    return rem,add

def apply(s,r):
    rem,add=r
    if rem and not s.endswith(rem):return None
    if add.startswith('<LAST>'):add=s[-1]+add[6:]
    return (s[:-len(rem)] if rem else s)+add
class Model:
    def __init__(self,rows):
        groups=defaultdict(lambda:defaultdict(set))
        for s,forms in rows:
            for i,f in enumerate(forms):
                r=abstract(s,f)
                for level,key,value in features(s):groups[(i,level,key,value)][r].add(s)
        self.groups={k:{r:tuple(sorted(v)) for r,v in z.items()} for k,z in groups.items()}
    def slot(self,s,i):
        by=defaultdict(list)
        for l,k,v in features(s):
            g=self.groups.get((i,l,k,v),{});n=len({x for xs in g.values() for x in xs})
            if n>=2:by[l].append(g)
        if not by:return None
        # All evidence at highest supported feature level must agree.
        groups=by[max(by)];r={r for g in groups for r in g}
        if len(r)!=1:return None
        return apply(s,next(iter(r)))
    def propose(self,surface,stems):
        if not surface.isascii() or not surface.isalpha() or not surface.islower():return Proposal('refused')
        hits={s for s in stems if surface==s or any(self.slot(s,i)==surface for i in range(3))}
        return Proposal('hypothesis_only',next(iter(hits)),1.) if len(hits)==1 else Proposal('refused')
