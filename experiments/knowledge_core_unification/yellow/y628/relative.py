"""Exact shifted integer-reachability bitset. Same Y619 witness and old
work/absolute cap guards, no expanded search authority. No native action."""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y619.mapping import MAX_WORK,MAX_BITSET_UNITS
from experiments.knowledge_core_unification.yellow.y590.frontier import need

def exact_best_relative(lists,cap,work_budget=MAX_WORK):
 """For channel i minimum m_i, replace u_i with nonnegative v_i=u_i−m_i;
 sum offset cap R=cap−Σm_i. Every feasible absolute total corresponds
 bijectively to a relative total ≤R. No lost optimum or tie. Preserve old
 absolute cap and exact old work accounting (even for offsets pruned by
 nonnegative lower bounds) so bounded unknown/refusal never changes.
 """
 if any(not x for x in lists):return None,0,False,None
 mins=[min(x) for x in lists];min_total=sum(mins)
 if min_total>cap:return None,0,False,min_total
 if cap>MAX_BITSET_UNITS:return None,0,True,min_total
 need(all(type(u) is int and u>=0 for x in lists for u in x),'nonnegative integer exact channel units')
 n=len(lists);relative_cap=cap-min_total;suffix=[0]*(n+1);suffix[n]=1;mask=(1<<(relative_cap+1))-1;work=0;sufmin=[0]*(n+1)
 for i in range(n-1,-1,-1):sufmin[i]=mins[i]+sufmin[i+1]
 for i in range(n-1,-1,-1):
  bits=0;later=suffix[i+1];maximum=cap-sufmin[i+1]
  for u in lists[i]:
   if u>maximum:continue  # exactly the original eligible shift accounting
   work+=1
   if work>work_budget:return None,work,True,min_total
   v=u-mins[i]
   if v<=relative_cap:bits|=(later<<v)&mask
  suffix[i]=bits
 if not suffix[0]:return None,work,False,min_total
 best_offset=suffix[0].bit_length()-1;mass=min_total+best_offset;remaining=best_offset;assignment=[];cost=F(0)
 for i,opts in enumerate(lists):
  chosen=None
  # Exactly the existing Y619 deterministic lex per-fact local error/unit/
  # electrode order, NOT an invented globally min squared cost objective.
  for u,(er,e,gain) in sorted(opts.items(),key=lambda z:(z[1][0],z[0],z[1][1])):
   work+=1
   if work>work_budget:return None,work,True,min_total
   v=u-mins[i]
   if v<=remaining and ((suffix[i+1]>>(remaining-v))&1):chosen=(i,u,e,gain);cost+=er;remaining-=v;break
  need(chosen is not None,'complete exact relative bitset original witness reconstruction');assignment.append(chosen)
 need(remaining==0,'exact original total via nonnegative offset witness');return dict(total=mass,cost=cost,assignment=assignment),work,False,min_total

def widths(lists,cap):
 """Theoretical bigint bit-domain upper bounds (not measured RSS/speed)."""
 if any(not x for x in lists):return dict(applicable=False,reason='empty_exact_channel')
 low=sum(min(x) for x in lists)
 if low>cap:return dict(applicable=False,reason='proved_lower_exceeds_cap',min_exact_total=low)
 if cap>MAX_BITSET_UNITS:return dict(applicable=False,reason='old_absolute_cap_guard',min_exact_total=low)
 return dict(applicable=True,old_absolute_bits=cap+1,relative_bits=cap-low+1,min_exact_total=low,absolute_cap=cap,old_limited_guard_unchanged=True,physical_authority=False)
