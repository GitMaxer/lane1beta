"""Stable exact source schedule controls, no held outcome input."""
def context(s):return int(s.split("-")[1])
def schedule(historical,optimum,mode):
 old=list(historical);new=list(optimum)
 if len(old)!=12 or len(new)!=12 or len(set(old))!=12 or len(set(new))!=12:raise ValueError("fixed 12 unique source lessons")
 if any(sum(context(s)==c for s in seq)!=6 for c in (0,1)for seq in (old,new)):raise ValueError("balanced exact context counts")
 if mode in ("historical_sorted","historical_reverse"):return [s for q in zip(*[sorted((s for s in old if context(s)==c),reverse=mode=="historical_reverse")for c in (0,1)])for s in q]
 if mode!="optimal_replaced":raise ValueError("predeclared schedule mode")
 if len(set(old)&set(new))!=11:raise ValueError("expected predeclared one-source change on actual seed")
 added={c:iter(sorted(s for s in set(new)-set(old)if context(s)==c))for c in (0,1)}
 result=[s if s in new else next(added[context(s)])for s in old]
 if set(result)!=set(new)or any(context(a)!=context(b)for a,b in zip(old,result)):raise ValueError("source/context slot mismatch")
 return result
