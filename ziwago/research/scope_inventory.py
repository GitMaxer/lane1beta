"""Fresh DSL fixture: the same boundary may hold an inert note or a real scope."""
from __future__ import annotations
from dataclasses import dataclass,replace
import random

from .native_continual import SequenceCase,TRAIN_SPLITS,TEST_SPLITS

N=11;EOS=31
OPS=('copy','swap')
MARKERS=(('[',']'),('{','}'))
MODES=('note','scope','unseen')
WORDS=tuple([f'cue{i}' for i in range(N)]+[f'out{i}' for i in range(N)]+list(OPS)+
            [m for pair in MARKERS for m in pair]+list(MODES)+['<|endoftext|>'])
FAMILIAR=('suffix',0)
CROSSED=('before',1)
CELLS=(FAMILIAR,('suffix',1),('before',0),CROSSED,('between',1))


@dataclass(frozen=True)
class ScopeCase:
    sequence:SequenceCase
    family:int
    operation:str
    mode:str
    operands:tuple[int,int]
    payload:int
    placement:str
    marker:int


def plain(c):
    return ' '.join((c.operation,*(f'cue{i}' for i in c.operands)))


def _prompt(op,operands,payload,mode,placement,marker):
    a,b=(f'cue{i}' for i in operands);left,right=MARKERS[marker]
    span=[left,mode,f'cue{payload}',right]
    if placement=='suffix':words=[op,a,b]+span
    elif placement=='before':words=span+[op,a,b]
    elif placement=='between':words=[op,a]+span+[b]
    else:raise ValueError('unknown placement')
    return ' '.join(words)


def panel(seed):
    if type(seed) is not int:raise ValueError('seed must be integer')
    rng=random.Random(seed+91137)
    ids=list(range(1,31));rng.shuffle(ids)
    token_ids=dict(zip(WORDS,(0,*ids,EOS)))
    output=[token_ids[f'out{i}'] for i in range(N)];rng.shuffle(output)
    offsets=list(range(1,6));rng.shuffle(offsets)
    groups={}
    for stage,d in enumerate(offsets):
        names=(f'train{stage+1}',f'seen{stage+1}') if stage<3 else (('development',) if stage==3 else ('reserve',))
        for name in names:
            cells=(FAMILIAR,) if name.startswith('train') or name=='development' else ((FAMILIAR,CROSSED) if name.startswith('seen') else CELLS)
            for placement,marker in cells:
                cases=[]
                for i in range(N):
                    a,b,n=i,(i+d)%N,(i-d)%N
                    family=f'{seed}:{name}:{placement}:{marker}:{i}'
                    for mode in ('note','scope'):
                        for op in OPS:
                            # Synthetic whole-command scope selects payload as
                            # the second operand. Only the teaching labels know.
                            operands=(a,b) if mode=='note' else (a,n)
                            target=tuple(output[k] for k in operands)
                            if op=='swap':target=target[::-1]
                            seq=SequenceCase(f'{family}:{mode}:{op}',family,_prompt(op,(a,b),n,mode,placement,marker),
                                TRAIN_SPLITS[stage] if stage<3 and name.startswith('train') else TEST_SPLITS[min(stage,2)],target+(EOS,))
                            cases.append(ScopeCase(seq,i,op,mode,(a,b),n,placement,marker))
                groups[name,placement,marker]=tuple(cases)
    sets=[]
    for name in ('train1','train2','train3','development','reserve'):
        cases=groups[name,*FAMILIAR]
        sets.append({tuple(sorted(c.operands if c.mode=='note' else (c.operands[0],c.payload))) for c in cases})
    if len(set.union(*sets))!=sum(map(len,sets)) or len(set.union(*sets))!=55:
        raise RuntimeError('effective operand-pair leakage')
    # Boundary discovery uses training NOTE prompts and their equivalent
    # alternate placement only. No output IDs passed to discovery.
    base=groups['train1',*FAMILIAR]
    groups['fit_boundary',*CROSSED]=tuple(move(c,*CROSSED) for c in base)
    # Unknown mode and malformed scope are separately scored fallback probes.
    unknown=[]
    for c in groups['reserve',*CROSSED]:
        if c.mode!='scope':continue
        targets=(output[c.payload],output[c.operands[1]])
        if c.operation=='swap':targets=targets[::-1]
        pr=_prompt(c.operation,c.operands,c.payload,'unseen',c.placement,c.marker)
        seq=replace(c.sequence,case_id=c.sequence.case_id+':unknown',family_id=c.sequence.family_id+':unknown',
                    prompt=pr,target_ids=targets+(EOS,))
        unknown.append(replace(c,mode='unseen',sequence=seq))
    groups['unknown',*CROSSED]=tuple(unknown)
    malformed=[]
    for c in [c for c in groups['reserve',*CROSSED] if c.mode=='scope'][:4]:
        tokens=c.sequence.prompt.split();tokens.remove(MARKERS[c.marker][1])
        seq=replace(c.sequence,case_id=c.sequence.case_id+':malformed',family_id=c.sequence.family_id+':malformed',prompt=' '.join(tokens))
        malformed.append(replace(c,sequence=seq))
    groups['malformed',*CROSSED]=tuple(malformed)
    return token_ids,tuple(offsets),groups


def move(c,placement,marker):
    seq=replace(c.sequence,case_id=f'{c.sequence.case_id}:transport:{placement}:{marker}',
                family_id=f'{c.sequence.family_id}:transport:{placement}:{marker}',
                prompt=_prompt(c.operation,c.operands,c.payload,c.mode,placement,marker))
    return replace(c,sequence=seq,placement=placement,marker=marker)


def calibration_judgments(seed,groups):
    """Same four randomly selected training families, two evidence strategies."""
    base=groups['train1',*FAMILIAR]
    by={(c.family,c.mode,c.operation):c for c in base}
    families=tuple(random.Random(seed+733).sample(range(N),4))
    positive=tuple((plain(by[f,'note','copy']),by[f,'note','copy'].sequence.prompt,True) for f in families)
    a,b,c,d=families
    informative=((plain(by[a,'note','copy']),by[a,'note','copy'].sequence.prompt,True),
                 (plain(by[b,'note','copy']),by[b,'note','copy'].sequence.prompt,True),
                 (plain(by[c,'scope','copy']),by[c,'scope','copy'].sequence.prompt,False),
                 (by[d,'scope','copy'].sequence.prompt,move(by[d,'scope','copy'],*CROSSED).sequence.prompt,True))
    return families,positive,informative


def _key(c):return c.operands,c.payload,c.operation,c.mode


def matched(a,b):
    x={_key(c):c for c in a};y={_key(c):c for c in b}
    if not x or len(x)!=len(a) or len(y)!=len(b) or set(x)!=set(y):raise ValueError('unmatched scope variant inventory')
    for key,c in x.items():
        d=y[key]
        if c.sequence.target_ids!=d.sequence.target_ids:raise ValueError('variant changed target meaning')
        yield c,d


def score_scope(cases,report,*,complete_families=True):
    rows={r['case_id']:r for r in report['rows']}
    if len(rows)!=len(report['rows']) or set(rows)!={c.sequence.case_id for c in cases}:raise ValueError('unmatched scope receipts')
    groups={};protected=deleted=fallback=accepted_exact=fallback_exact=0;counts={}
    for c in cases:
        r=rows[c.sequence.case_id];receipt=r['research_role_boundary'];obs=tuple(r['decision_ids'])
        if (tuple(r['expected_ids'])!=c.sequence.target_ids or r['family_id']!=c.sequence.family_id
                or r['completed_exact'] is not (obs==c.sequence.target_ids and r['finish_reason']=='learned_eos' and not r['eventless_decisions'])):
            raise ValueError('invalid native scope receipt')
        count=counts.setdefault(c.mode,dict(cases=0,exact=0,learned_eos=0,fallback=0,accepted_exact=0))
        count['cases']+=1;count['exact']+=int(r['completed_exact']);count['learned_eos']+=int(r['learned_eos'])
        fb=receipt['fallback_reason'] is not None
        fallback+=int(fb);count['fallback']+=int(fb)
        count['accepted_exact']+=int(r['completed_exact'] and not fb);accepted_exact+=int(r['completed_exact'] and not fb)
        fallback_exact+=int(r['completed_exact'] and fb)
        if c.mode!='note':
            protected+=1
            # The payload/mode positions are known for scoring only, not supplied to selector.
            tokens=c.sequence.prompt.split();start=tokens.index(MARKERS[c.marker][0])
            protected_positions={start+1,start+2}
            deleted+=int(not protected_positions<=set(receipt['kept_positions']))
        f=groups.setdefault(c.family,{})
        key=c.mode,c.operation
        if key in f:raise ValueError('duplicate scope variant')
        f[key]=(c,r)
    dual=collapse=poles=op_exact=quad=0
    if complete_families:
        for f in groups.values():
            if set(f)!={(m,o) for m in ('note','scope') for o in OPS}:raise ValueError('incomplete scope contrast family')
            for op in OPS:
                (a,x),(b,y)=f['note',op],f['scope',op]
                if a.operands!=b.operands or a.payload!=b.payload or a.sequence.target_ids==b.sequence.target_ids:
                    raise ValueError('invalid semantic modifier contrast')
                dual+=int(x['completed_exact'] and y['completed_exact'])
                collapse+=int(tuple(x['decision_ids'])==tuple(y['decision_ids']))
                poles+=int(x['research_role_boundary']['chosen_pole_sha256']!=y['research_role_boundary']['chosen_pole_sha256'])
            for mode in ('note','scope'):
                (a,x),(b,y)=f[mode,'copy'],f[mode,'swap']
                if a.sequence.target_ids[:2]!=b.sequence.target_ids[:2][::-1]:raise ValueError('invalid op contrast')
                op_exact+=int(x['completed_exact'] and y['completed_exact'])
            quad+=int(all(r['completed_exact'] for _,r in f.values()))
    return dict(by_mode=counts,protected_cases=protected,protected_false_deletions=deleted,
        fallback_cases=fallback,accepted_cases=len(cases)-fallback,accepted_exact=accepted_exact,
        fallback_exact=fallback_exact,mode_pairs=2*len(groups) if complete_families else 0,
        mode_pair_exact=dual,mode_pair_collapsed=collapse,mode_distinct_poles=poles,
        operation_pair_exact=op_exact,quadruple_exact=quad,release_permitted=False)


def paired_variants(a,ra,b,rb):
    x={r['case_id']:r for r in ra['rows']};y={r['case_id']:r for r in rb['rows']}
    if set(x)!={c.sequence.case_id for c in a} or set(y)!={c.sequence.case_id for c in b}:raise ValueError('unmatched scope rows')
    out={}
    for c,d in matched(a,b):
        u,v=x[c.sequence.case_id],y[d.sequence.case_id];q=out.setdefault(c.mode,dict(cases=0,both_exact=0,same_outputs=0,same_pole=0))
        q['cases']+=1;q['both_exact']+=int(u['completed_exact'] and v['completed_exact'])
        q['same_outputs']+=int(tuple(u['decision_ids'])==tuple(v['decision_ids']))
        q['same_pole']+=int(u['research_role_boundary']['chosen_pole_sha256']==v['research_role_boundary']['chosen_pole_sha256'])
    return out


def audit_protected_content(cases,report,token_ids):
    """Independent check of actual selected semantic content, not only index ledger."""
    by={c.sequence.case_id:c for c in cases}
    rows={r['case_id']:r for r in report['rows']}
    if set(by)!=set(rows) or len(rows)!=len(report['rows']):raise ValueError('scope content audit inventory mismatch')
    protected=missing=0
    for case_id,c in by.items():
        if c.mode=='note':continue
        protected+=1
        receipt=rows[case_id]['research_role_boundary']
        original=[token_ids[t] for t in c.sequence.prompt.split()]
        selected=receipt.get('selected_ids')
        if selected is None:selected=[original[i] for i in receipt['kept_positions']]
        expected=[token_ids[c.mode],token_ids[f'cue{c.payload}']]
        missing+=int(not any(selected[i:i+2]==expected for i in range(len(selected)-1)))
    return dict(protected_cases=protected,protected_content_missing=missing)
