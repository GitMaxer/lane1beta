"""Balanced same-token dual-role minimal contrasts with explicit span markers."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random

from .native_continual import SequenceCase,TRAIN_SPLITS,TEST_SPLITS

N=11
EOS=31
OPS=('copy','swap')
MARKERS=(('[',']'),('{','}'),('<','>'))
PLACEMENTS=('suffix','before','between')
WORDS=tuple([f'cue{i}' for i in range(N)]+[f'out{i}' for i in range(N)]+list(OPS)+
            [m for pair in MARKERS for m in pair]+['unused','<|endoftext|>'])


@dataclass(frozen=True)
class DualRoleCase:
    sequence:SequenceCase
    family:int
    variant:int
    operation:str
    placement:str
    marker:int
    operands:tuple[int,int]
    nuisance:int


def _prompt(op,operands,nuisance,placement,marker):
    a,b=(f'cue{i}' for i in operands);left,right=MARKERS[marker]
    span=[left,f'cue{nuisance}',right]
    if placement=='suffix':words=[op,a,b]+span
    elif placement=='before':words=span+[op,a,b]
    elif placement=='between':words=[op,a]+span+[b]
    else:raise ValueError('unknown placement')
    return ' '.join(words)


def panel(seed):
    if type(seed) is not int:raise ValueError('integer seed required')
    rng=random.Random(seed+89077)
    ids=list(range(1,31));rng.shuffle(ids)
    token_ids=dict(zip(WORDS,(0,*ids,EOS)))
    outputs=[token_ids[f'out{i}'] for i in range(N)];rng.shuffle(outputs)
    offsets=list(range(1,6));rng.shuffle(offsets)
    groups={}
    plans={'train':(('suffix',0),),'seen':(('suffix',0),('before',1)),
           'development':(('suffix',0),),
           'reserve':(('suffix',0),('suffix',1),('before',0),('before',1),('between',1),('before',2))}
    for stage,d in enumerate(offsets):
        names=(f'train{stage+1}',f'seen{stage+1}') if stage<3 else (('development',) if stage==3 else ('reserve',))
        for name in names:
            kind='train' if name.startswith('train') else 'seen' if name.startswith('seen') else name
            split=TRAIN_SPLITS[stage] if kind=='train' else TEST_SPLITS[min(stage,2)]
            for placement,marker in plans[kind]:
                cases=[]
                for i in range(N):
                    a,b,n=i,(i+d)%N,(i+2*d)%N
                    if len({a,b,n})!=3:raise RuntimeError('invalid dual-role atoms')
                    family=f'{seed}:{name}:{placement}:{marker}:{i}'
                    for variant,(operands,nuisance) in enumerate((((a,b),n),((n,b),a))):
                        for op in OPS:
                            target=tuple(outputs[a] for a in operands)
                            if op=='swap':target=target[::-1]
                            seq=SequenceCase(f'{family}:{variant}:{op}',family,_prompt(op,operands,nuisance,placement,marker),
                                             split,target+(EOS,))
                            cases.append(DualRoleCase(seq,i,variant,op,placement,marker,operands,nuisance))
                if len({c.sequence.prompt for c in cases})!=44:raise RuntimeError('duplicate dual-role prompts')
                groups[name,placement,marker]=tuple(cases)
    sets=[{tuple(sorted(c.operands)) for c in groups[n,'suffix',0]}
          for n in ('train1','train2','train3','development','reserve')]
    if len(set.union(*sets))!=sum(map(len,sets)) or len(set.union(*sets))!=55:
        raise RuntimeError('operand pair leakage')
    return token_ids,tuple(offsets),groups


def semantic_key(c):
    return c.operands,c.operation


def matched(a,b):
    ca={semantic_key(c):c for c in a};cb={semantic_key(c):c for c in b}
    if not ca or len(ca)!=len(a) or len(cb)!=len(b) or set(ca)!=set(cb):
        raise ValueError('mismatched semantic inventory')
    for key,c in ca.items():
        d=cb[key]
        if c.sequence.target_ids!=d.sequence.target_ids or c.nuisance!=d.nuisance:
            raise ValueError('meaning changed across matched placement')
        yield c,d


def dual_contrasts(cases,report):
    cases=tuple(cases);rows={r['case_id']:r for r in report['rows']}
    if not cases or len(rows)!=len(report['rows']) or set(rows)!={c.sequence.case_id for c in cases}:
        raise ValueError('mismatched dual-role rows')
    families={}
    for c in cases:
        row=rows[c.sequence.case_id];obs=tuple(row['decision_ids'])
        if (tuple(row['expected_ids'])!=c.sequence.target_ids or row['family_id']!=c.sequence.family_id
            or row['completed_exact'] is not (obs==c.sequence.target_ids and row['finish_reason']=='learned_eos' and not row['eventless_decisions'])):
            raise ValueError('invalid exact role receipt')
        key=c.variant,c.operation;family=families.setdefault(c.family,{})
        if key in family:raise ValueError('duplicate role contrast')
        family[key]=(c,row)
    dual=collapse=opso=opcollapse=quad=dual_distinct=op_distinct=0
    for f in families.values():
        if set(f)!={(v,o) for v in (0,1) for o in OPS}:raise ValueError('incomplete dual role family')
        for op in OPS:
            (a,ar),(b,br)=f[0,op],f[1,op]
            if (Counter(a.sequence.prompt.split())!=Counter(b.sequence.prompt.split())
                or a.operands[0]!=b.nuisance or b.operands[0]!=a.nuisance or a.operands[1]!=b.operands[1]
                or a.sequence.target_ids==b.sequence.target_ids):
                raise ValueError('invalid same-bag meaning-changing contrast')
            dual+=int(ar['completed_exact'] and br['completed_exact'])
            collapse+=int(tuple(ar['decision_ids'])==tuple(br['decision_ids']))
            dual_distinct+=int(ar['research_role_boundary']['chosen_pole_sha256']!=br['research_role_boundary']['chosen_pole_sha256'])
        for v in (0,1):
            (a,ar),(b,br)=f[v,'copy'],f[v,'swap']
            if a.sequence.target_ids[:2]!=b.sequence.target_ids[:2][::-1]:
                raise ValueError('invalid operation contrast')
            opso+=int(ar['completed_exact'] and br['completed_exact'])
            opcollapse+=int(tuple(ar['decision_ids'])==tuple(br['decision_ids']))
            op_distinct+=int(ar['research_role_boundary']['chosen_pole_sha256']!=br['research_role_boundary']['chosen_pole_sha256'])
        quad+=int(all(r['completed_exact'] for _,r in f.values()))
    receipts=[r['research_role_boundary'] for r in report['rows']]
    return dict(dual_role_pairs=2*len(families),dual_role_exact=dual,dual_role_collapsed=collapse,
        operation_pairs=2*len(families),operation_pair_exact=opso,operation_pair_collapsed=opcollapse,
        dual_role_distinct_chosen_poles=dual_distinct,operation_distinct_chosen_poles=op_distinct,
        quadruples=len(families),quadruple_exact=quad,
        fallback_cases=sum(r['fallback_reason'] is not None for r in receipts),
        release_permitted=False)


def paired_variants(a,ra,b,rb):
    x={r['case_id']:r for r in ra['rows']};y={r['case_id']:r for r in rb['rows']}
    if len(x)!=len(ra['rows']) or len(y)!=len(rb['rows']) or set(x)!={c.sequence.case_id for c in a} or set(y)!={c.sequence.case_id for c in b}:
        raise ValueError('variant receipt mismatch')
    both=equal=same=0
    for c,d in matched(a,b):
        u,v=x[c.sequence.case_id],y[d.sequence.case_id]
        if tuple(u['expected_ids'])!=c.sequence.target_ids or tuple(v['expected_ids'])!=d.sequence.target_ids:
            raise ValueError('paired variant target mismatch')
        both+=int(u['completed_exact'] and v['completed_exact'])
        equal+=int(tuple(u['decision_ids'])==tuple(v['decision_ids']))
        same+=int(u['research_role_boundary']['chosen_pole_sha256']==v['research_role_boundary']['chosen_pole_sha256'])
    return dict(cases=len(x),both_exact=both,equal_outputs=equal,same_chosen_pole=same,release_permitted=False)
