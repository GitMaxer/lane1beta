"""Observational HDC load and confidence audit. No writer/readout mutation.

Effective dimension is sample spectral participation ratio, not capacity theorem.
Only available source/read vectors enter geometry; zeros never define cosine.
Calibration uses observed full-vocabulary top-two gap, not target-aware gates.
"""
import math
from collections import Counter
import numpy as np

def require(c,msg):
    if not c: raise ValueError(msg)

def quantiles(xs):
    if len(xs)==0:return None
    a=np.asarray(xs,dtype=np.float64)
    require(a.ndim==1 and np.isfinite(a).all(),'invalid values')
    return {'min':float(a.min()),'p05':float(np.quantile(a,.05)),
            'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(a.max())}

def rank_participation(matrix):
    require(matrix.ndim==2 and np.isfinite(matrix).all(),'rank matrix')
    if not matrix.size:return 0.
    # Work in rows; scale robustly and use SVD (small sample n, actual D up to 516).
    scale=float(np.max(np.abs(matrix)))
    if scale==0:return 0.
    lam=np.linalg.svd(matrix/scale,compute_uv=False)**2
    return float(np.sum(lam)**2/np.dot(lam,lam)) if np.any(lam) else 0.

def pair_tail(v):
    return {'n':len(v),'cosine':quantiles(v),'near_ge_099':sum(x>=.99 for x in v),
            'near_ge_095':sum(x>=.95 for x in v)}

def geometry(rows, dim):
    """rows: unique source, class (observed ground truth audit only), optional vector.
    All rows from one declared owner/arm/seam. Caller must prove joins."""
    require(type(dim) is int and dim>0,'bad D')
    require(rows and all(isinstance(r.get('source'),str) and r['source'] and isinstance(r.get('group'),str) and r['group'] and isinstance(r.get('label'),str) and r['label'] for r in rows),'missing source/group/label')
    require(len({r['group'] for r in rows})==1,'geometry mixes physical owners or seams')
    require(len({r['source'] for r in rows})==len(rows),'duplicate source')
    measured=[r for r in rows if r.get('vector') is not None]
    x=np.array([r['vector'] for r in measured],dtype=np.float64).reshape(-1,dim)
    require(all(np.asarray(r['vector']).shape==(dim,) for r in measured) and np.isfinite(x).all(),'invalid vector shape/finite')
    n=len(x);norm=np.linalg.norm(x,axis=1)
    require(np.isfinite(norm).all(),'nonfinite norm')
    keep=norm>0.;unit=x[keep]/norm[keep,None]
    labels=[r['label'] for r,k in zip(measured,keep) if k]
    # Count raw numeric equal vectors even if their norm is zero.
    raw_alias=Counter()
    for i in range(n):
        for j in range(i):
            rel='same_label' if measured[i]['label']==measured[j]['label'] else 'different_label'
            if np.array_equal(x[i],x[j]):raw_alias[rel]+=1
    same=[];different=[];nn=[]
    gram=np.clip(unit@unit.T,-1,1)
    for i,label in enumerate(labels):
        opposite=[];match=[]
        for j,other in enumerate(labels):
            if j==i:continue
            val=float(gram[i,j])
            if label==other:match.append(val)
            else:opposite.append(val)
            if j<i:(same if label==other else different).append(val)
        if opposite and match:nn.append(max(match)-max(opposite))
    if n:
        # Centered raw spectrum is sensitive to norm and independent of unit angular statistic.
        # Avoid numerical pseudo-rank when all rows exactly identical.
        centered=x-x[0];centered=centered-centered.mean(axis=0)
        raw_pr=rank_participation(centered)
    else:raw_pr=0.
    angular_pr=rank_participation(unit)
    num=int(sum(keep))
    return {'nominal_d':dim,'source_rows':len(rows),'measured_rows':n,'unavailable_rows':len(rows)-n,
            'zero_norm_rows':int(n-num),'angular_rows':num,
            'class_counts':dict(sorted(Counter(r['label'] for r in measured).items())),
            'norms':quantiles(norm),'centered_raw_pr':raw_pr,'centered_max_sample_rank':max(0,min(dim,n-1)),
            'unit_gram_pr':angular_pr,'unit_max_sample_rank':min(dim,num),
            'observed_angular_load_n_over_pr':float(num/angular_pr) if angular_pr>0 else None,
            'raw_equal_pairs':{'same_label':raw_alias['same_label'],'different_label':raw_alias['different_label']},
            'same_label_pairs':pair_tail(same),'different_label_pairs':pair_tail(different),
            'nn_same_minus_diff':quantiles(nn),'nn_overlap_count':sum(x<=0. for x in nn),'nn_comparable':len(nn)}

EOS=50256
def full_scores(logits,target, winner):
    """Only call with genuine eventful full-vocab receipts. Targets used POSTHOC."""
    s=np.asarray(logits,dtype=np.float64)
    require(s.shape==(50257,) and np.isfinite(s).all(),'not full finite vocabulary')
    require(type(target) is int and 0<=target<EOS and type(winner) is int and 0<=winner<=EOS,'bad words')
    require(int(np.argmax(s))==winner,'argmax disagreement')
    competitor=s.copy();competitor[winner]=-np.inf
    top2=float(s[winner]-competitor.max())
    rival=s.copy();rival[target]=-np.inf;rival[EOS]=-np.inf
    return {'winner':winner,'top2_margin':top2,'target_vs_content':float(s[target]-rival.max()),
            'target_vs_eos':float(s[target]-s[EOS]),'winner_tied':bool(top2==0)}

def split_rows(rows,fit_owners,fit_conjunctions,held_owners,held_conjunctions):
    """Discard mixed cross cells; owners and conjunction families must be disjoint.
    A conjunction is entire externally certified group, not isolated templates."""
    sets=(set(fit_owners),set(fit_conjunctions),set(held_owners),set(held_conjunctions))
    f_o,f_c,h_o,h_c=sets
    require(all(sets) and not f_o&h_o and not f_c&h_c,'overlapping split')
    require(all(isinstance(r.get('owner'),str) and r['owner'] and isinstance(r.get('conjunction'),str) and r['conjunction'] and isinstance(r.get('source'),str) and r['source'] for r in rows),'missing grouping')
    require(len({(r['owner'],r['source']) for r in rows})==len(rows),'duplicate owner/source')
    fit=[r for r in rows if r['owner'] in f_o and r['conjunction'] in f_c]
    held=[r for r in rows if r['owner'] in h_o and r['conjunction'] in h_c]
    require(set(r['owner'] for r in fit)==f_o and set(r['owner'] for r in held)==h_o and
            set(r['conjunction'] for r in fit)==f_c and set(r['conjunction'] for r in held)==h_c,'incomplete declared split')
    require(not {r['source'] for r in fit}&{r['source'] for r in held},'source reused across split')
    return fit,held,len(rows)-len(fit)-len(held)

def valid_case(r):
    require(type(r.get('exact')) is bool,'missing exact endpoint')
    e=r.get('eventful');s=r.get('score');winner=r.get('winner')
    require(type(e) is bool,'event status')
    if not e:
        require(s is None and winner is None and not r['exact'],'eventless score/decision')
        return False,'first_eventless'
    require(type(winner) is int and 0<=winner<=EOS,'missing actual winner')
    require(not r['exact'] or (type(r.get('target')) is int and r['target']==winner and winner!=EOS),'exact/winner contradiction')
    if s is None:
        return False,'score_unavailable'
    require(s['winner']==winner and math.isfinite(s['top2_margin']) and s['top2_margin']>=0.,'invalid scored winner')
    if winner==EOS:
        require(not r['exact'],'immediate EOS exact')
        return False,'premature_eos'
    return True,'exact_native_eos' if r['exact'] else ('correct_first_incomplete' if r.get('target')==winner else 'wrong_content')

def evaluate(rows,threshold):
    require(threshold is None or (math.isfinite(threshold) and threshold>=0),'bad threshold')
    states=Counter();behavior=Counter();accept=[];owners=Counter();bad_owners=set()
    for r in rows:
        eligible,state=valid_case(r);states[state]+=1
        behavior['first_eventless' if not r['eventful'] else 'premature_eos' if r['winner']==EOS else 'exact_native_eos' if r['exact'] else 'correct_first_incomplete' if r.get('target')==r['winner'] else 'wrong_content']+=1
        if eligible and threshold is not None and r['score']['top2_margin']>0 and r['score']['top2_margin']>=threshold:
            accept.append(r);owners[r['owner']]+=1
            if not r['exact']:bad_owners.add(r['owner'])
    bad=sum(not r['exact'] for r in accept)
    n=len(owners)
    # Optimistic idealized independent-owner zero-failure bound; not a calibrated probability.
    bound=float(1-.05**(1/n)) if n and not bad_owners else None
    return {'rows':len(rows),'status_counts':dict(sorted(states.items())),'behavior_counts':dict(sorted(behavior.items())),'accepted':len(accept),'accepted_wrong_or_incomplete':bad,
            'accepted_error_rate':bad/len(accept) if accept else None,
            'accepted_coverage_all':len(accept)/len(rows) if rows else None,
            'accepted_owners':n,'accepted_owners_with_errors':len(bad_owners),
            'accepted_conjunctions':len({r['conjunction'] for r in accept}),
            'optimistic_zero_owner_failure_upper95':bound}

GRID=(0.,.01,.05,.1,.25,.5,1.,2.,4.,8.)
def calibrate(rows,fit_owners,fit_conjunctions,held_owners,held_conjunctions,
              grid=GRID):
    """Descriptive fit-only rule. Min 2 owners and 2 conjunction groups accepted.
    Strict risk ≤.1 cannot be represented by 2 independent owners. Never infer
    runtime abstention or authority from observational lexical correctness."""
    require(tuple(sorted(set(grid)))==tuple(grid) and len(grid)>0 and all(math.isfinite(x) and x>=0 for x in grid),'invalid fixed candidate grid')
    fit,held,excluded=split_rows(rows,fit_owners,fit_conjunctions,held_owners,held_conjunctions)
    trials=[dict(threshold=x,**evaluate(fit,x)) for x in grid]
    eligible=[t for t in trials if t['accepted_wrong_or_incomplete']==0 and t['accepted_owners']>=2 and t['accepted_conjunctions']>=2]
    selected=max(eligible,key=lambda a:(a['accepted'],-a['threshold']))['threshold'] if eligible else None
    f=evaluate(fit,selected);h=evaluate(held,selected)
    # Not a promotion gate: fit choice itself introduces selection; only descriptive.
    return {'fit':f,'held':h,'fit_grid':trials,'fit_threshold':selected,
            'fit_conjunctions':sorted(fit_conjunctions),'held_conjunctions':sorted(held_conjunctions),
            'fit_owners':sorted(fit_owners),'held_owners':sorted(held_owners),'mixed_cross_cells_excluded':excluded,
            'strict_risk_claim':False,'runtime_release_permitted':False,
            'reason':'descriptive fit-selected thresholds; tiny dependent cohort; source authority not tested'}
