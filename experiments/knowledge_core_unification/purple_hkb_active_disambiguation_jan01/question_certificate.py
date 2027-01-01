"""Optimistic exact question-separation certificate, never a factual admission."""
from itertools import combinations
from collections import Counter
from experiments.knowledge_core_unification.hkb.contract import require
from active import QUESTIONS,Hypothesis,narrow

def certificate(support,asked,budget):
 require(len(support)<=64 and type(budget)is int and 0<=budget<=len(QUESTIONS) and len(set(asked))==len(asked) and set(asked)<=set(QUESTIONS),'question certificate bounds')
 remaining=tuple(k for k in QUESTIONS if k not in asked);n=len(support);i_min=[None]*n;witness=[None]*n;all_min=None;all_witness=None;ops=0
 for count in range(len(remaining)+1):
  for subset in combinations(remaining,count):
   vals=[tuple(p.val(k) for k in subset) for p in support];cnt=Counter(vals);ops+=n
   for i,x in enumerate(vals):
    if cnt[x]==1 and i_min[i] is None:i_min[i]=count;witness[i]=subset
   if len(cnt)==n and all_min is None and n:all_min=count;all_witness=subset
 return dict(remaining_questions=remaining,support_count=n,minimum_per_candidate=tuple(i_min),minimum_example_questions=tuple(witness),optimistically_resolvable_at_budget=sum(z is not None and z<=budget for z in i_min),irreducible_if_all_remaining_qualified=sum(z is None for z in i_min),minimum_shared_open_loop=all_min,minimum_shared_example=all_witness,budget=budget,ops=ops,model='optimistic: exact truthful qualified future observations; absence/conflict may prevent resolution',source_authority=False,execution_permitted=False)
def verify_certificate(support,asked,budget,claim):
 expected=certificate(support,asked,budget);require(expected==claim,'incomplete separation certificate');return True

def strong_check(support,asked,budget,cert):
 # Independent hitting-set interpretation: every distinct competitor must differ
 # on at least one requested question. This checks exact minima incl. irreducible.
 remaining=tuple(k for k in QUESTIONS if k not in asked)
 for i,p in enumerate(support):
  differences=[set(k for k in remaining if p.val(k)!=q.val(k)) for q in support if p!=q]
  sizes=[len(s) for j in range(len(remaining)+1) for s in combinations(remaining,j) if all(set(s)&d for d in differences)]
  require((min(sizes) if sizes else None)==cert['minimum_per_candidate'][i],'hit-set minimum differs')
 return True
