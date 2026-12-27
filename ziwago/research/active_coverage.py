"""Input-only budgeted orientation coverage and physical capture accounting.

The selector is deliberately handed a target-free view of each candidate.
D-optimal greedy blocks use cheap sensory geometry, not native teacher
features or reserve labels; no unselected native forwards are performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import math
import random
import time
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import _ordered_bind
from .scope_policy import scope_view
from .sensory_reliability import _vectors
from .native_continual import capture_training_sequence

ARMS=('sparse','random','structured','doptimal','full')
D=128


@dataclass(frozen=True)
class InputOption:
    case_id:str
    prompt:str
    block:int
    mode:str
    operation:str
    orientation:int

    def __post_init__(self):
        if (any(not isinstance(x,str) or not x.strip() for x in (self.case_id,self.prompt,self.mode,self.operation))
            or type(self.block) is not int or self.block<0 or type(self.orientation) is not int or self.orientation not in (0,1)):
            raise ValueError('invalid target-free input option')


def input_options(cases):
    """Expose prompt/pair metadata only, never the target IDs."""
    return tuple(InputOption(c.sequence.case_id,c.sequence.prompt,c.family//2,c.mode,c.operation,c.family%2) for c in cases)


def _blocks(options):
    groups={}
    if not options or any(type(o) is not InputOption for o in options):raise ValueError('target-free input options required')
    if len({o.case_id for o in options})!=len(options) or len({o.prompt for o in options})!=len(options):
        raise ValueError('duplicate candidate inventory')
    for o in options:
        g=groups.setdefault((o.block,o.mode),{})
        key=(o.operation,o.orientation)
        if key in g:raise ValueError('duplicate input orientation')
        g[key]=o
    for g in groups.values():
        ops=sorted({k[0] for k in g})
        if len(ops)!=2 or set(g)!={(op,ori) for op in ops for ori in (0,1)}:
            raise ValueError('complete two-operation/two-orientation blocks required')
    return groups


def _feature(core,o):
    _ids,selected,_text,receipt=scope_view(core,o.prompt)
    if receipt['fallback_reason'] is not None:raise ValueError('candidate scope not supported')
    x=_vectors(core,selected)
    lex=x.sum(0)
    if float(lex.norm())<=1e-12:raise ValueError('degenerate lexical geometry')
    lex=lex/lex.norm()
    ordered=torch.as_tensor(_ordered_bind(x.numpy(),innovations=True),dtype=torch.float64)
    z=torch.cat((lex,ordered))/math.sqrt(2)
    if z.shape!=(D,) or not torch.isfinite(z).all():raise ValueError('invalid candidate geometry')
    return z


def _gain(matrix,z):
    # log det(I + Z A^-1 Z^T) using only a 2x2 determinant per option.
    chol=torch.linalg.cholesky(matrix)
    q=torch.cholesky_solve(z.T,chol)
    sign,ld=torch.linalg.slogdet(torch.eye(len(z),dtype=torch.float64)+z@q)
    if float(sign)<=0 or not torch.isfinite(ld):raise ValueError('invalid determinant gain')
    return float(ld)


@torch.no_grad()
def select_inputs(core,options,*,arm,seed,stage,prior=None,ridge=.1):
    """Choose one sample per operation per family/mode at half budget.

    Structured choices also cover both orientations exactly once per block.
    Greedy D-optimal chooses between the two complementary assignments,
    using pure input geometry and a Gram accumulated over previous choices.
    No unselected actual teacher/decoder calls. The returned Gram is not
    the native readout Gram.
    """
    if arm not in ARMS or type(seed) is not int or type(stage) is not int or stage<1 or type(ridge) not in (int,float) or not math.isfinite(ridge) or ridge<=0:
        raise ValueError('invalid selection configuration')
    options=tuple(options);groups=_blocks(options)
    if prior is None:matrix=torch.eye(D,dtype=torch.float64)*ridge
    elif (not isinstance(prior,torch.Tensor) or prior.shape!=(D,D) or prior.dtype!=torch.float64
            or prior.device.type!='cpu' or not torch.isfinite(prior).all() or not torch.equal(prior,prior.T)):
        raise ValueError('invalid prompt geometry Gram')
    else:matrix=prior.clone()
    torch.linalg.cholesky(matrix)
    start_logdet=float(torch.linalg.slogdet(matrix).logabsdet);rng=random.Random(seed*1009+stage)
    before=data_sha256(core.export_runtime_state());tick=core.chemistry.tick
    selected=[];features={};start=time.monotonic()
    mode_order=sorted({key[1] for key in groups})
    with core.evaluation_context():
        if arm=='doptimal':
            for o in options:features[o.case_id]=_feature(core,o)
        for key,g in sorted(groups.items()):
            ops=sorted({k[0] for k in g})
            if arm=='full':chosen=[g[op,ori] for op in ops for ori in (0,1)]
            elif arm=='sparse':chosen=[g[op,0] for op in ops]
            elif arm=='random':chosen=[g[op,rng.randrange(2)] for op in ops]
            elif arm=='structured':
                first=(key[0]+mode_order.index(key[1])+stage)%2;chosen=[g[ops[0],first],g[ops[1],1-first]]
            else:
                pairs=([g[ops[0],0],g[ops[1],1]],[g[ops[0],1],g[ops[1],0]])
                scores=[_gain(matrix,torch.stack([features[o.case_id] for o in pair])) for pair in pairs]
                chosen=pairs[int(scores[1]>scores[0])]
            for o in chosen:
                if o.case_id not in features:features[o.case_id]=_feature(core,o)
            z=torch.stack([features[o.case_id] for o in chosen]);update=z.T@z
            # FP64 BLAS may round symmetric entries differently at ~1e-17.
            # Canonicalize ONLY our newly computed mathematical rank update,
            # never repair an untrusted incoming prior.
            if float((update-update.T).abs().max())>1e-12:raise RuntimeError('invalid Gram update asymmetry')
            matrix=matrix+(update+update.T)*.5
            selected.extend(chosen)
        if core.chemistry.tick!=tick:raise RuntimeError('prompt-only selection advanced physical clock')
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('prompt-only selection changed owner')
    chosen_ids={o.case_id for o in selected}
    if len(chosen_ids)!=len(selected) or len(selected)!=(len(options) if arm=='full' else len(options)//2):
        raise RuntimeError('selection exceeded budget')
    # Preserve the frozen original candidate ordering for actual observation.
    selected=tuple(o.case_id for o in options if o.case_id in chosen_ids)
    covered=len({(o.block,o.mode,o.orientation) for o in options if o.case_id in chosen_ids})
    return dict(selected_ids=selected,gram=matrix,report=dict(
        arm=arm,candidate_count=len(options),selected_count=len(selected),blocks=len(groups),orientation_cells=covered,
        max_orientation_cells=2*len(groups),geometry_vectors=len(features),selector_physical_ticks=0,
        logdet_gain=float(torch.linalg.slogdet(matrix).logabsdet)-start_logdet,
        selected_sha256=data_sha256(selected),geometry_gram_sha256=data_sha256(matrix),
        elapsed_seconds=time.monotonic()-start,release_permitted=False))


@torch.no_grad()
def capture_with_cost(core,case,*,query_preparation_mode='scope_gate'):
    """Measure exploratory real prefill/one-step and teacher ticks separately.

    TrainingCapture.physical_ticks counts training teacher steps alone. The
    production rollout used to attain exact prefill is also actual physical
    work, restored later, and must be charged to this acquisition budget.
    """
    name='pure_neural_generate_response';native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);costs=[]
    @wraps(native)
    def observed(*args,**kwargs):
        start=core.chemistry.tick
        out=native(*args,**kwargs)
        delta=core.chemistry.tick-start
        if type(delta) is not int or delta<=0:raise RuntimeError('invalid exploratory physical receipt')
        costs.append(delta)
        return out
    setattr(core,name,observed)
    try:receipt=capture_training_sequence(core,case,query_preparation_mode=query_preparation_mode)
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)
    if len(costs)!=1:raise RuntimeError('expected one actual native exploratory capture')
    return receipt,dict(exploratory_ticks=costs[0],teacher_ticks=receipt.physical_ticks,
                        physical_acquisition_ticks=costs[0]+receipt.physical_ticks)
