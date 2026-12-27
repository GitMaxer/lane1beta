"""Fresh randomized symbolic panel, crossed pair novelty and wrapper novelty."""
from __future__ import annotations
import random
from .compositional import WORDS,N_ATOMS,EOS,OPS,CompositionCase,score_contrasts
from .native_continual import SequenceCase,TRAIN_SPLITS,TEST_SPLITS


def panel(seed):
    if type(seed) is not int:raise ValueError('integer seed required')
    rng=random.Random(seed+81017)
    ids=list(range(1,31));rng.shuffle(ids)
    # Keep id 0 a cue (never a surface output without a leading whitespace).
    token_ids=dict(zip(WORDS,(0,*ids,EOS)))
    cue_out=[token_ids[f'out{i}'] for i in range(N_ATOMS)];rng.shuffle(cue_out)
    offsets=list(range(1,6));rng.shuffle(offsets)
    groups={}
    for stage,d in enumerate(offsets):
        names=(f'train{stage+1}',f'seen{stage+1}') if stage<3 else (('development',) if stage==3 else ('reserve',))
        for name in names:
            wrappers=(0,1) if name.startswith('train') else (0,2)
            split=TRAIN_SPLITS[stage] if name.startswith('train') else TEST_SPLITS[min(stage,2)]
            for wrapper in wrappers:
                cases=[]
                for i in range(N_ATOMS):
                    pair=tuple(sorted((i,(i+d)%N_ATOMS)))
                    family=f'{seed}:{name}:{wrapper}:{pair[0]}:{pair[1]}'
                    for order,(a,b) in enumerate((pair,pair[::-1])):
                        for op in OPS:
                            target=(cue_out[a],cue_out[b]) if op=='copy' else (cue_out[b],cue_out[a])
                            seq=SequenceCase(f'{family}:{order}:{op}',family,f'{op} cue{a} cue{b} tag{wrapper}',split,target+(EOS,))
                            cases.append(CompositionCase(seq,pair,order,op,wrapper))
                groups[name,wrapper]=tuple(cases)
    sets=[{c.pair for c in groups[n,0]} for n in ('train1','train2','train3','development','reserve')]
    if len(set.union(*sets))!=sum(map(len,sets)) or len(set.union(*sets))!=55:
        raise RuntimeError('unordered pair leakage')
    return token_ids,tuple(offsets),groups


def semantic_key(c):
    return c.pair,c.order,c.operation


def matched(cases_a,cases_b):
    a={semantic_key(c):c for c in cases_a};b={semantic_key(c):c for c in cases_b}
    if not a or len(a)!=len(cases_a) or len(b)!=len(cases_b) or set(a)!=set(b):
        raise ValueError('mismatched semantic inventories')
    for key,c in a.items():
        other=b[key]
        if c.wrapper==other.wrapper or c.sequence.target_ids!=other.sequence.target_ids:
            raise ValueError('mismatched wrapper contrast')
        yield c,other


def compare_wrappers(cases_a,report_a,cases_b,report_b):
    """Pair by semantics, not wrapper-specific receipt IDs."""
    # Validate raw exactness and every complete order/operator family first.
    score_contrasts(cases_a,report_a);score_contrasts(cases_b,report_b)
    a={r['case_id']:r for r in report_a['rows']};b={r['case_id']:r for r in report_b['rows']}
    if (set(a)!={c.sequence.case_id for c in cases_a} or set(b)!={c.sequence.case_id for c in cases_b}
            or len(a)!=len(report_a['rows']) or len(b)!=len(report_b['rows'])):
        raise ValueError('wrapper receipt mismatch')
    both=lost=gained=agree=0
    for c,other in matched(cases_a,cases_b):
        x,y=a[c.sequence.case_id],b[other.sequence.case_id]
        if tuple(x['expected_ids'])!=c.sequence.target_ids or tuple(y['expected_ids'])!=other.sequence.target_ids:
            raise ValueError('wrapper receipt target mismatch')
        both+=int(x['completed_exact'] and y['completed_exact'])
        lost+=int(x['completed_exact'] and not y['completed_exact'])
        gained+=int(not x['completed_exact'] and y['completed_exact'])
        agree+=int(tuple(x['decision_ids'])==tuple(y['decision_ids']))
    return dict(cases=len(a),both_exact=both,familiar_only=lost,shifted_only=gained,
                equal_outputs=agree,release_permitted=False)


def context_component_gate(multi, ridge):
    """Conservative paired candidate gate on frozen reports, not a release gate.

    No arm may regress exact, role/order/operation contrasts, native EOS or
    event availability on either reserve wrapper, or lose baseline-correct
    old items on either wrapper. Require strictly better shifted reserve.
    """
    reasons=[]
    reserve_a=multi['stage3']['groups']['reserve']
    reserve_b=ridge['stage3']['groups']['reserve']
    for w in ('0','2'):
        a,b=reserve_a['variants'][w],reserve_b['variants'][w]
        ar={r['case_id']:r for r in a['rows']};br={r['case_id']:r for r in b['rows']}
        if (len(ar)!=len(a['rows']) or len(br)!=len(b['rows']) or set(ar)!=set(br) or
                any(tuple(ar[k]['expected_ids'])!=tuple(br[k]['expected_ids']) for k in ar)):
            raise ValueError('unmatched reserve inventory')
        lost=sum(ar[k]['completed_exact'] and not br[k]['completed_exact'] for k in ar)
        if lost:reasons.append(f'reserve_wrapper_{w}:lost_{lost}_previously_correct')
        for metric in ('exact','learned_eos'):
            if b[metric]<a[metric]:reasons.append(f'reserve_wrapper_{w}:{metric}_regression')
        if b['eventless']>a['eventless']:reasons.append(f'reserve_wrapper_{w}:eventless_regression')
        for metric in ('order_pair_exact','operation_pair_exact','quadruple_exact'):
            if b['contrasts'][metric]<a['contrasts'][metric]:
                reasons.append(f'reserve_wrapper_{w}:{metric}_regression')
    if reserve_b['paired']['both_exact']<reserve_a['paired']['both_exact']:
        reasons.append('cross_wrapper_joint_exact_regression')
    if reserve_b['variants']['2']['exact']<=reserve_a['variants']['2']['exact']:
        reasons.append('no_shifted_reserve_exact_improvement')
    for group in ('seen1','seen2'):
        for wrapper in ('0','2'):
            r=ridge['stage3']['retention'][group][wrapper]
            if not r['baseline_correct']:reasons.append(f'{group}_wrapper_{wrapper}:no_baseline_competence')
            if r['lost_correct']:reasons.append(f'{group}_wrapper_{wrapper}:retention_loss')
            if r['eventless_delta']>0 or r['eos_delta']<0:
                reasons.append(f'{group}_wrapper_{wrapper}:physical_or_eos_regression')
    # Also compare old/known absolute competence to the equal-budget ordinary
    # arm. Retaining a weaker acquired baseline is not sufficient.
    for stage,group_names in (('stage1',('seen1',)),('stage2',('seen2',)),
                              ('stage3',('seen1','seen2','seen3'))):
        ma=multi[stage]['groups'];rb=ridge[stage]['groups']
        for group in group_names:
            if group not in ma or group not in rb:raise ValueError('unmatched known-pair inventory')
            for wrapper in ('0','2'):
                a=ma[group]['variants'][wrapper];b=rb[group]['variants'][wrapper]
                ar={r['case_id']:r for r in a['rows']};br={r['case_id']:r for r in b['rows']}
                if len(ar)!=len(a['rows']) or len(br)!=len(b['rows']) or set(ar)!=set(br) or any(
                        tuple(ar[k]['expected_ids'])!=tuple(br[k]['expected_ids']) for k in ar):
                    raise ValueError('unmatched known-pair rows')
                if any(ar[k]['completed_exact'] and not br[k]['completed_exact'] for k in ar):
                    reasons.append(f'{stage}/{group}/wrapper_{wrapper}:old_competence_regression')
                if b['learned_eos']<a['learned_eos'] or b['eventless']>a['eventless']:
                    reasons.append(f'{stage}/{group}/wrapper_{wrapper}:eos_or_event_regression')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)
