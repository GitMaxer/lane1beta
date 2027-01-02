"""Non-anticipating rounds for conservative calibrated numeric set convergence."""
from dataclasses import dataclass,field
import struct
import numpy as np
from .prepared_facet_metric import _validate
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .candidate_set_calibration import CandidateSetCalibration
from .interval_candidate_set import lift_candidate_set
from .fast_correlated_interval_set import lift_fast_correlated_candidate_set
from .correlated_interval_set import lift_correlated_candidate_set
from .missing_calibrated_witness import MissingSetWitness,missing_set_witness
from .missing_witness_memo import MissingWitnessMemo
from .counterfactual_set_priority import choose_counterfactual_set_priority
from .rank_boundary_priority import rank_boundary_influence

@dataclass(frozen=True)
class ProgressiveIntervalSet:
    status:str
    possible:tuple
    guaranteed_numeric_inclusion:tuple
    exact_numeric_set:bool
    depths:tuple
    codes:tuple
    lower:tuple
    upper:tuple
    logical_bits:int
    final_wire_bytes:int
    round_wire:bytes
    rounds:int
    evaluations:int
    policy:str
    set_engine:str='independent'
    ambiguity_witness:MissingSetWitness|None=None
    ambiguity_checks:int=0
    ambiguity_bounds_cached:int=0
    ambiguity_extrema_cached:int=0
    lookahead_evaluations:int=0
    rank_influence_evaluations:int=0
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def progressive_calibrated_read(prepared,calibration,*,candidates,points,budget_bits,policy='adaptive',round_width=8,max_depth=16,stop_when_converged=True,set_engine='independent',ambiguity_check_interval=0,ambiguity_cache=False,lookahead_candidates=0,lookahead_every=1,rank_influence=False):
    if set_engine not in ('independent','correlated_fast','correlated_exact')or type(prepared)is not PreparedDirectedScore or type(calibration)is not CandidateSetCalibration or policy not in ('adaptive','fixed_uniform','fixed_query')or type(round_width)is not int or not 1<=round_width<=64 or type(max_depth)is not int or not 1<=max_depth<=16 or type(stop_when_converged)is not bool:
        raise ValueError('explicit bounded calibrated round policy')
    if type(ambiguity_cache)is not bool or type(ambiguity_check_interval)is not int or not 0<=ambiguity_check_interval<=64:
        raise ValueError('explicit bounded ambiguity check cadence')
    if (type(lookahead_candidates)is not int or not 0<=lookahead_candidates<=64 or type(lookahead_every)is not int or not 1<=lookahead_every<=64 or
        (lookahead_candidates and (lookahead_candidates<round_width or policy!='adaptive'or set_engine=='correlated_exact'))):
        raise ValueError('bounded optional adaptive set lookahead')
    if type(rank_influence)is not bool or (rank_influence and (policy!='adaptive'or calibration.mode!='rank'or lookahead_candidates)):
        raise ValueError('explicit optional rank-only influence policy')
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=3 or not 1<=len(p)<=256 or p.shape[1:]!=(prepared.D//2,3)or type(candidates)is not tuple or len(candidates)!=len(p)or type(budget_bits)is not int or not 0<=budget_bits<=len(p)*(prepared.D//2)*2*max_depth:
        raise ValueError('bounded explicit progressive observation inventory and quota')
    known,_=_validate(p);n,d=known.shape
    if set_engine=='independent':lift=lift_candidate_set
    elif set_engine=='correlated_fast':lift=lift_fast_correlated_candidate_set
    else:lift=lambda cal,**kw:lift_correlated_candidate_set(cal,engine='sweep',**kw)
    depths=np.zeros((n,d),dtype=np.int64);codes=np.zeros_like(depths)
    cells=[TriangleEnvelope((0,)*d,(0,)*d,engine='vectorized')for _ in range(n)]
    init=fast_bounds(prepared,tuple(cells));lo=np.array(init.lower);hi=np.array(init.upper);width=np.asarray(init.facet_width).copy();priority=width.copy()
    records=bytearray();count=n;bits=0;rounds=0
    witness=None;checks=0;lookahead_evals=0;influence_evals=0
    use_guard=bool(ambiguity_check_interval and stop_when_converged and n<=32 and not known.all())
    mask=tuple(tuple(map(bool,row))for row in known)if use_guard else ()
    memo=MissingWitnessMemo(prepared)if use_guard and ambiguity_cache else None
    candidate_index={c:i for i,c in enumerate(candidates)}
    while True:
        selection=lift(calibration,candidates=candidates,lower=tuple(map(float,lo)),upper=tuple(map(float,hi)))
        if selection.exact_numeric_set and stop_when_converged:break
        if use_guard and rounds%ambiguity_check_interval==0:
            checks+=1
            witness=missing_set_witness(prepared,calibration,candidates=candidates,cells=tuple(cells),known=mask,set_engine='correlated_fast'if set_engine!='independent'else'independent',memo=memo)
            if witness is not None:break
        remaining=(budget_bits-bits)//2
        if remaining<=0:break
        eligible=known&(depths<max_depth)
        if policy=='adaptive':
            ambiguous=set(selection.possible)-set(selection.guaranteed_numeric_inclusion)
            ai=np.asarray(sorted(candidate_index[c]for c in ambiguous),dtype=int)
            active=np.zeros(n,bool);active[ai]=True
            if len(ai):
                if calibration.mode=='rank':
                    active|=np.any((lo[:,None]<=hi[ai][None,:])&(hi[:,None]>=lo[ai][None,:]),axis=1)
                elif calibration.mode=='gap':active|=lo<=hi.min()
                else:active[:]=True
            elif not stop_when_converged:active[:]=True
            eligible&=active[:,None]
            strength=np.ones(n);strength[ai]=2.
            if calibration.mode in ('gap','normalized_gap'):strength[lo<=hi.min()]=np.maximum(strength[lo<=hi.min()],1.5)
            scores=width*strength[:,None]
            if rank_influence and calibration.threshold is not None:
                z=rank_boundary_influence(lo,hi,calibration.threshold)
                influence=np.asarray(z.influence);peak=float(influence.max());influence_evals+=1
                if peak>0:scores*=1+influence[:,None]/peak
        elif policy=='fixed_query':scores=priority*np.exp2(-depths)
        else:scores=-depths+priority/(2*max(float(np.max(priority)),1.))
        ids=np.flatnonzero(eligible.ravel())
        if not len(ids):break
        ordered=ids[np.argsort(-scores.ravel()[ids],kind='stable')]
        quota=min(round_width,remaining,len(ids))
        if lookahead_candidates and rounds%lookahead_every==0 and len(ids)>quota:
            pick,evaluated=choose_counterfactual_set_priority(prepared,calibration,candidates=candidates,cells=tuple(cells),lower=lo,upper=hi,
                shortlist=tuple(map(int,ordered[:lookahead_candidates])),round_width=quota,lift=lift)
            choice=np.asarray(pick,dtype=int);lookahead_evals+=evaluated
        else:choice=ordered[:quota]
        ci,fi=np.unravel_index(choice,depths.shape);next_depth=depths[ci,fi]+1
        revealed=triangular_envelope(p[ci,fi],next_depth,engine='vectorized')
        words=[]
        for i,j,k,code in zip(ci,fi,next_depth,revealed.codes,strict=True):
            if code>>2!=codes[i,j]:raise ValueError('non-nested actual source triangle prefix')
            child=code&3;words.append((int(i)<<8)|(int(j)<<2)|child)
            depths[i,j]=k;codes[i,j]=code
        records.extend(struct.pack('!H',len(words)));records.extend(struct.pack('!'+'H'*len(words),*words));bits+=2*len(words);rounds+=1
        affected=np.unique(ci)
        for i in affected:cells[i]=TriangleEnvelope(tuple(map(int,depths[i])),tuple(map(int,codes[i])),engine='vectorized')
        v=fast_bounds(prepared,tuple(cells[i]for i in affected));lo[affected]=v.lower;hi[affected]=v.upper;width[affected]=v.facet_width;count+=len(affected)
    result=lift(calibration,candidates=candidates,lower=tuple(map(float,lo)),upper=tuple(map(float,hi)))
    return ProgressiveIntervalSet("irreducible_numeric_set_ambiguity"if witness else result.status,result.possible,result.guaranteed_numeric_inclusion,result.exact_numeric_set,
           tuple(tuple(map(int,v))for v in depths),tuple(tuple(map(int,v))for v in codes),tuple(map(float,lo)),tuple(map(float,hi)),
           bits,sum(len(encode_triangle_wire(c))for c in cells),bytes(records),rounds,count,policy,set_engine,witness,checks,memo.bound_calls if memo else 0,memo.extrema_calls if memo else 0,lookahead_evals,influence_evals)
