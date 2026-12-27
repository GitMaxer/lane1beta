"""Discover a boundary alphabet from equivalent prompt pairs, not answers.

Contiguous nuisance-span hypothesis: deleting one nonempty span from each
input should produce the longest identical ordered remainder. Endpoints
with repeated support identify boundary pairs. Ambiguous alignments abstain;
there is no fallback to predetermined token IDs or lexical blacklists.
"""
from __future__ import annotations

from collections import defaultdict
import re
import torch

from ziwago.organism.trainer_handoff import data_sha256
from .sensory_reliability import _ids
from .role_boundary import _alphabet,fit_boundary_scaffold,validate_boundary

SCHEMA='ziwago.research.boundary_discovery.v1'


def deletion_candidates(ids,*,max_span=8,min_retained=2):
    if (type(max_span) is not int or max_span<3 or type(min_retained) is not int or min_retained<1
            or not isinstance(ids,tuple) or len(ids)>64 or any(type(t) is not int or t<0 for t in ids)):
        raise ValueError('invalid or unbounded sensory sequence')
    by=defaultdict(list)
    for start in range(len(ids)):
        for end in range(start+3,min(len(ids),start+max_span)+1):
            remaining=ids[:start]+ids[end:]
            if len(remaining)<min_retained:continue
            endpoints=(ids[start],ids[end-1])
            # This scaffold assumes distinct marker identities unavailable
            # as literal retained roles in this example.
            if endpoints[0]==endpoints[1] or set(endpoints)&set(remaining):continue
            by[remaining].append((start,end,endpoints))
    return by


def align_equivalent(a,b,*,max_span=8,min_retained=2):
    if a==b:raise ValueError('equivalence examples must have distinct input forms')
    left=deletion_candidates(a,max_span=max_span,min_retained=min_retained)
    right=deletion_candidates(b,max_span=max_span,min_retained=min_retained)
    shared=left.keys()&right.keys()
    if not shared:return dict(status='no_common_ordered_remainder',max_retained=0,alternatives=0)
    longest=max(map(len,shared))
    best=[r for r in shared if len(r)==longest]
    alternatives=sum(len(left[r])*len(right[r]) for r in best)
    if alternatives!=1:
        return dict(status='ambiguous_longest_remainder',max_retained=longest,alternatives=alternatives)
    remainder=best[0]
    return dict(status='unique',max_retained=longest,alternatives=1,remainder=remainder,
                left=left[remainder][0],right=right[remainder][0])


@torch.no_grad()
def discover_boundaries(core,prompt_pairs,*,min_support=4,max_span=8,min_retained=2):
    """Learn a globally disjoint marker alphabet with independent input support.

    Every offered pair must uniquely align. Distinct retained sequences
    count toward each endpoint pair's support; repeated variants cannot
    inflate support. No query labels or response data enter the function.
    """
    pairs=tuple(prompt_pairs)
    if (type(min_support) is not int or min_support<2 or not min_support<=len(pairs)<=1024
            or any(not isinstance(p,tuple) or len(p)!=2 or any(not isinstance(t,str) or not t.strip() for t in p) for p in pairs)):
        raise ValueError('explicit bounded paired input inventory required')
    source=[];seen=set();support=defaultdict(set);receipts=[];fail=[]
    with core.evaluation_context():
        for p,q in pairs:
            a,b=_ids(core,p),_ids(core,q)
            if a==b or a in seen or b in seen:raise ValueError('duplicate or identical paired input')
            seen.update((a,b));source.append((a,b))
            match=align_equivalent(a,b,max_span=max_span,min_retained=min_retained)
            receipts.append(match)
            if match['status']!='unique':
                fail.append((len(receipts)-1,match['status']));continue
            for span in (match['left'],match['right']):
                support[span[2]].add(match['remainder'])
    if fail:
        raise ValueError(f'boundary discovery abstained: {len(fail)}/{len(pairs)} unaligned or ambiguous pairs')
    if not support or any(len(v)<min_support for v in support.values()):
        raise ValueError('insufficient independent retained-sequence support')
    alphabet=_alphabet(tuple(sorted(support)))
    reports=tuple((p,len(support[p])) for p in alphabet)
    evidence=dict(schema=SCHEMA,marker_pairs=alphabet,min_support=min_support,max_span=max_span,
                  min_retained=min_retained,pair_count=len(pairs),unique_pairs=len(pairs),
                  support=reports,input_pairs_sha256=data_sha256(tuple(source)),
                  alignment_sha256=data_sha256(tuple(receipts)),
                  retained_lengths=tuple(r['max_retained'] for r in receipts),
                  span_lengths=tuple((r['left'][1]-r['left'][0],r['right'][1]-r['right'][0]) for r in receipts),
                  release_permitted=False)
    return evidence,data_sha256(evidence)


def validate_discovery(evidence,sha):
    fields={'schema','marker_pairs','min_support','max_span','min_retained','pair_count','unique_pairs',
            'support','input_pairs_sha256','alignment_sha256','retained_lengths','span_lengths','release_permitted'}
    if (not isinstance(evidence,dict) or set(evidence)!=fields or evidence.get('schema')!=SCHEMA
            or data_sha256(evidence)!=sha or evidence['release_permitted'] is not False
            or any(type(evidence[k]) is not int for k in ('min_support','max_span','min_retained','pair_count','unique_pairs'))
            or not 2<=evidence['min_support']<=evidence['pair_count']<=1024
            or evidence['max_span']<3 or evidence['min_retained']<1 or evidence['unique_pairs']!=evidence['pair_count']
            or any(not isinstance(evidence[k],str) or not re.fullmatch(r'[0-9a-f]{64}',evidence[k])
                   for k in ('input_pairs_sha256','alignment_sha256'))):
        raise ValueError('invalid or unpinned boundary discovery')
    markers=_alphabet(evidence['marker_pairs'])
    support=evidence['support']
    if (not isinstance(support,tuple) or any(not isinstance(r,tuple) or len(r)!=2 for r in support)
            or tuple(p for p,_ in support)!=markers
            or any(type(n) is not int or not evidence['min_support']<=n<=evidence['pair_count'] for _,n in support)):
        raise ValueError('invalid boundary support')
    lengths=evidence['retained_lengths'];spans=evidence['span_lengths']
    if (not isinstance(lengths,tuple) or not isinstance(spans,tuple) or len(lengths)!=evidence['pair_count']
            or len(spans)!=len(lengths) or any(type(n) is not int or n<evidence['min_retained'] for n in lengths)
            or any(not isinstance(s,tuple) or len(s)!=2 or any(type(n) is not int or not 3<=n<=evidence['max_span'] for n in s)
                   for s in spans)):
        raise ValueError('invalid inferred alignment geometry')
    return evidence


def fit_discovered_scaffold(core,anchor_prompts,discovery,*,expected_discovery_sha256):
    evidence=validate_discovery(discovery,expected_discovery_sha256)
    return fit_boundary_scaffold(core,tuple(anchor_prompts),evidence['marker_pairs'])


def extend_discovered_scaffold(core,anchor_prompts,prior,*,expected_prior_sha256,prior_discovery,
                               expected_prior_discovery_sha256,new_discovery,expected_new_discovery_sha256):
    """Merge newly discovered endpoints only after anchoring old learned ones.

    Preserve exact old fixed-frame and nuisance-control metadata. No readout
    or native owner writes; caller must explicitly install detached profile.
    """
    old=validate_boundary(prior,expected_prior_sha256)
    first=validate_discovery(prior_discovery,expected_prior_discovery_sha256)
    new=validate_discovery(new_discovery,expected_new_discovery_sha256)
    old_pairs=set(old['marker_pairs'])
    if old_pairs!=set(first['marker_pairs']):
        raise ValueError('old profile is not bound to prior discovery')
    additions=set(new['marker_pairs'])-old_pairs
    if not additions or not old_pairs.intersection(new['marker_pairs']):
        raise ValueError('new marker discovery needs a known anchor and new identity')
    alphabet=_alphabet(tuple(sorted(old_pairs|additions)))
    profile,sha=fit_boundary_scaffold(core,tuple(anchor_prompts),alphabet)
    for k in ('width','fixed_span','nuisance_ids','fit_prompt_sha256','fit_prompt_count'):
        if profile[k]!=old[k]:raise RuntimeError('extension changed old sensor evidence')
    return profile,sha,dict(added_marker_pairs=tuple(sorted(additions)),prior_profile_sha256=expected_prior_sha256,
        prior_discovery_sha256=expected_prior_discovery_sha256,new_discovery_sha256=expected_new_discovery_sha256,
        release_permitted=False)
