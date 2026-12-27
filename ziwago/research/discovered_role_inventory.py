"""Fresh dual-role fixture with variable-length nuisance and input-only C calibration."""
from __future__ import annotations

from dataclasses import replace
from .dual_role_inventory import panel as base_panel,MARKERS,N,semantic_key


def variant(c,placement,marker,payload_count):
    """Alter only supplied scaffold placement, marker and irrelevant payload."""
    if payload_count not in (1,2,3):raise ValueError('unsupported fixture payload')
    # The same extra cue IDs occur under both role variants of a family;
    # neither true operand nor the swapped nuisance identity is duplicated.
    triple=set(c.operands+(c.nuisance,))
    extras=[(c.family+i)%N for i in range(N) if (c.family+i)%N not in triple]
    left,right=MARKERS[marker]
    span=[left,f'cue{c.nuisance}',*[f'cue{i}' for i in extras[:payload_count-1]],right]
    a,b=(f'cue{i}' for i in c.operands);op=c.operation
    if placement=='suffix':tokens=[op,a,b]+span
    elif placement=='before':tokens=span+[op,a,b]
    elif placement=='between':tokens=[op,a]+span+[b]
    else:raise ValueError('unknown placement')
    seq=replace(c.sequence,case_id=f'{c.sequence.case_id}:v9:{placement}:{marker}:{payload_count}',
                family_id=f'{c.sequence.family_id}:v9:{placement}:{marker}:{payload_count}',prompt=' '.join(tokens))
    return replace(c,sequence=seq,placement=placement,marker=marker)


FAMILIAR=('suffix',0,1)
JOINT=('before',1,2)
SUPPORTED=(FAMILIAR,('suffix',1,1),('before',0,2),JOINT,('between',1,3))
NEW=(('before',2,2),('between',2,3))
CALIBRATION=('suffix',2,2)


def panel(seed):
    token_ids,offsets,base=base_panel(seed)
    groups={}
    for i in range(1,4):
        for name,cells in ((f'train{i}',(FAMILIAR,)),(f'seen{i}',(FAMILIAR,JOINT))):
            original=base[name,'suffix',0]
            for cell in cells:groups[name,*cell]=tuple(variant(c,*cell) for c in original)
    for cell in SUPPORTED+NEW:groups['reserve',*cell]=tuple(variant(c,*cell) for c in base['reserve','suffix',0])
    # Calibration B forms use A's actual training semantic keys; C forms
    # use a separate offset, only first 4 families (16 inputs). No C response
    # labels exposed to discovery, no reserve identities in calibration.
    groups['fit_B',*JOINT]=tuple(variant(c,*JOINT) for c in base['train1','suffix',0])
    dev=base['development','suffix',0]
    calibration=dev[:16]
    holdout=dev[16:]
    groups['calibrate_C',*FAMILIAR]=tuple(variant(c,*FAMILIAR) for c in calibration)
    groups['calibrate_C',*CALIBRATION]=tuple(variant(c,*CALIBRATION) for c in calibration)
    groups['development',*FAMILIAR]=tuple(variant(c,*FAMILIAR) for c in holdout)
    groups['development',*NEW[0]]=tuple(variant(c,*NEW[0]) for c in holdout)
    for g,cases in groups.items():
        if len({c.sequence.prompt for c in cases})!=len(cases):
            raise RuntimeError(f'duplicate prompt inventory {g}')
    cal_pairs={tuple(sorted(c.operands)) for c in groups['calibrate_C',*FAMILIAR]}
    eval_pairs={tuple(sorted(c.operands)) for c in groups['reserve',*FAMILIAR]}
    if cal_pairs & eval_pairs:raise RuntimeError('calibration reserve operand-pair leakage')
    # Development's non-calibration families can share operands across adjacent
    # families in the same offset; not used as independent reserve.
    return token_ids,offsets,groups
