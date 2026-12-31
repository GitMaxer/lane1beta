"""Detached independent evidence selection; observations are source-only."""
from collections import Counter
import itertools,json,math
from ziwago.cognition.language.role_alignment import align_spans,_segments
from certificate import fit_pair_maps,canonical_certificate

def key(m):return json.dumps(m,sort_keys=True,separators=(',',':'))
def candidate_set(pairs):
    candidates={}
    for i,j in itertools.combinations(range(len(pairs)),2):
        try:m=fit_pair_maps([pairs[i],pairs[j]])
        except ValueError:continue
        k=key(m)
        candidates.setdefault(k,m)
    out=[]
    for k,m in sorted(candidates.items()):
        support=0
        for a,b in pairs:
            ca=canonical_certificate(a,[m]);cb=canonical_certificate(b,[m])
            support+=ca is not None and ca==cb
        out.append((m,support))
    return out

def pair_majority(candidates):
    if not candidates:return None
    best=max(s for _,s in candidates)
    top=[m for m,s in candidates if s==best]
    return top[0] if best>=3 and len(top)==1 else None

def slots_for(ids,m):
    c=canonical_certificate(ids,[m])
    if c is None:return None
    f=m[0];markers=(set(f['source'])|set(f['destination']))-{None}
    slots=_segments(list(c[1]),f['destination'],markers)
    return slots if slots is not None and len(slots)==2 else None

def assess(scores,minimum=.6,margin=.25):
    """2x2 ordered affinity matrix; witness columns are chronological pulses."""
    if len(scores)!=2 or any(len(row)!=2 for row in scores) or not all(math.isfinite(x) for r in scores for x in r):
        raise ValueError("invalid affinity")
    direct=scores[0][0]+scores[1][1]
    transposed=scores[0][1]+scores[1][0]
    if min(scores[0][0],scores[1][1])>=minimum and direct-transposed>=margin:return 'support'
    if min(scores[0][1],scores[1][0])>=minimum and transposed-direct>=margin:return 'contradict'
    return 'unresolved'

def choose(candidates,observations,score_fn):
    """Five independent event IDs required. Never count duplicates as new votes."""
    if len(observations)!=5 or len({o['event_id'] for o in observations})!=5:
        return None,[], 'insufficient_independent_events'
    rows=[]
    for m,training_support in candidates:
        evidence=[]
        for o in observations:
            slots=slots_for(o['ids'],m)
            if slots is None:
                evidence.append({'vote':'unrecognized','scores':None});continue
            scores=score_fn(slots,o)
            evidence.append({'vote':assess(scores),'scores':scores})
        counts=Counter(x['vote'] for x in evidence)
        rows.append(dict(map=m,training_support=training_support,votes=dict(counts),evidence=evidence))
    accepted=[r['map'] for r in rows if r['votes'].get('support',0)>=4]
    if len(accepted)!=1:return None,rows,'unresolved_or_conflicting'
    return accepted[0],rows,'licensed'

def permutation_closure(candidates,pairs):
    """Bounded two-slot frame hypotheses, even zero paired-sample support.
    Only frames actually induced from native complete observations qualify.
    """
    from ziwago.cognition.language.role_alignment import validate_span_alignment
    generated={}
    for m,_ in candidates:
        f=m[0]
        if len(f['slots'])!=2:continue
        for perm in itertools.permutations(range(2)):
            inverse=[perm.index(j) for j in range(2)]
            forward=validate_span_alignment(dict(source=f['source'],destination=f['destination'],slots=list(perm)))
            reverse=validate_span_alignment(dict(source=f['destination'],destination=f['source'],slots=inverse))
            mm=(forward,reverse)
            generated[key(mm)]=mm
    result=[]
    for _,m in sorted(generated.items()):
        s=0
        for a,b in pairs:
            ca=canonical_certificate(a,[m]);cb=canonical_certificate(b,[m])
            s+=ca is not None and ca==cb
        result.append((m,s))
    return result

def validate_receipt(observations,hash_vector):
    if len(observations)!=5 or len({o['event_id'] for o in observations})!=5:return False
    times=[]
    for o in observations:
        if len(o['frames'])!=2 or len(o['observed'])!=2:return False
        for f,v in zip(o['frames'],o['observed']):
            if type(f['tick']) is not int or f['context_sha']!=f['input_sha'] or hash_vector(v)!=f['context_sha']:return False
        a,b=[f['tick'] for f in o['frames']]
        if b!=a+1:return False
        times.extend((a,b))
    return len(times)==len(set(times))

def dual_choose(candidates,a,b,score_fn,hash_vector):
    if not validate_receipt(a,hash_vector) or not validate_receipt(b,hash_vector):
        return None,'invalid_receipt',[],[]
    if len({o['instrument'] for o in a})!=1 or len({o['instrument'] for o in b})!=1 or a[0]['instrument']==b[0]['instrument']:
        return None,'not_distinct_sources',[],[]
    if set(o['event_id'] for o in a)&set(o['event_id'] for o in b):
        return None,'overlapping_events',[],[]
    if {f['tick'] for o in a for f in o['frames']}&{f['tick'] for o in b for f in o['frames']}:
        return None,'overlapping_physical_observations',[],[]
    x,ra,sa=choose(candidates,a,score_fn);y,rb,sb=choose(candidates,b,score_fn)
    if x is None or y is None or key(x)!=key(y):return None,'disagreement_or_missing_support',ra,rb
    return x,'licensed',ra,rb
