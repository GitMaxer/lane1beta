"""Use unqualified proposals solely to schedule minimal exact corroboration."""
from itertools import combinations
from math import prod
from corroborate import *

def choose_provisional(paths,obs,asked,avail,domains,budget):
 # paths = complete STRICT compatible surviving paths (independent confirmed constraints).
 claims={x['name']:x for x in classify(obs,'strict')};single={x['name']:x for x in classify(obs,'single')}
 values={q:x['value'] for q,x in single.items() if x['status']=='single_qualified' and claims[q]['status']!='corroborated'}
 proposed=tuple(p for p in paths if all(p.val(q)==v for q,v in values.items()));ops=len(paths)*len(values)
 if not proposed:return None,ops
 options={}
 for q in values:
  qualified=[x for x in obs if x['name']==q and x['status']=='qualified']
  # Need a distinct declared source domain; actual group separation validated on arrival.
  candidates=[c for c in CHANNELS if (q,c) not in asked and any(x['domain']!=domains[c] for x in qualified)]
  if candidates:options[q]=min(candidates,key=lambda c:(-avail[q,c],c))
 # Exact minimal subset attaining same provisional support; current observed values only.
 plans=[]
 for n in range(len(options)+1):
  for subset in combinations(sorted(options),n):
   outcome=tuple(p for p in paths if all(p.val(q)==values[q] for q in subset));ops+=len(paths)*len(subset)
   if outcome==proposed:plans.append((n,-prod(avail[q,options[q]] for q in subset),subset))
  if plans:break
 need=min(plans)[0] if plans else CAP+1
 selected=min(plans)[2] if plans else ()
 if len(proposed)==1:
  # No unique proposal becomes a return value. Only a selected corroboration action.
  if not selected or need>budget:return None,ops
  q=min(selected,key=lambda q:(-avail[q,options[q]],q));return (q,options[q]),ops
 # Ask new high-separation provisional question only if one extra observation
 # plus eventual independent confirmation fits the remaining optimistic plan.
 new=[]
 if budget>=need+2 or not values and budget>=2:
  for q in QUESTIONS:
   if q in claims and claims[q]['status']=='corroborated' or q in values:continue
   chans=[c for c in CHANNELS if (q,c) not in asked and any((q,d) not in asked and domains[d]!=domains[c] for d in CHANNELS)]
   if not chans:continue
   c=min(chans,key=lambda c:(-avail[q,c],c));u,r,n=expected_partition(proposed,(q,),{q:1.});ops+=n
   gain=(len(proposed)-r)*avail[q,c]
   if gain>0:new.append((-gain,-u,q,c))
 if new:
  _,_,q,c=min(new);return (q,c),ops
 # Otherwise corroborate a known useful constraint, preferably from the minimal plan.
 ranked=[]
 for q,c in options.items():
  gain=len(paths)-sum(p.val(q)==values[q] for p in paths);ops+=len(paths)
  if gain:ranked.append((q not in selected,-gain*avail[q,c],q,c))
 if ranked:
  _,_,q,c=min(ranked);return (q,c),ops
 # Fallback to strict greedy for missing/weak (no proposal authority).
 a,n=choose(paths,obs,asked,avail,domains,'strict',budget);return a,ops+n
