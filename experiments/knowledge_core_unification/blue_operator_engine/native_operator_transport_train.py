"""Conditional matched native A→B training of physically calibrated lifts.

Requires TWO independently qualified fixed-W transport receipts. This is
fail-closed; a failed/insufficient physical sensitivity gate is not bypassed.
Only the orientation map changes, not source HKB, selector, or native training.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
from .native_operator import run
from .native_operator_bank import build
from ..blue_wave17_hypergraph.native_candidate import req

def load(p):
    p=Path(p);b=p.read_bytes()
    d=json.loads(lzma.decompress(b)if p.suffix=='.xz'else b)
    req(d.get('status')=='complete'and d.get('restored_exact') is True
        and d.get('qualification',{}).get('pass_gate')is True,'unqualified actual physical transport')
    return d

ARMS=('stock','transport_random','transport_sensitive','transport_same_subspace_sham','transport_reverse')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--independent',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cal=load(a.calibration);ind=load(a.independent)
    req(cal['seed']!=ind['seed'],'independent physical calibration owner required')
    req(cal['probe_dim']==ind['probe_dim'] and len(cal['cal_prompts'])==len(ind['cal_prompts']) and len(cal['held_prompts'])==len(ind['held_prompts']),
        'independent calibration protocol mismatch')
    lifts=cal['lifts'];bases={'stock':lifts['random'],**{'transport_'+k:v for k,v in lifts.items()}}
    def factory(stage,arm,seed,geo,rows,fr,previous,eos_id):
        p=build(stage,'strong_fixed',seed,geo,rows,fr,previous,eos_id=eos_id)
        req(p.fixed_plan==cal['source_plan'],'calibrated source operator mismatch')
        return p
    metadata=dict(kind='physically_calibrated_isometric_transport',calibration_pin=sha256(a.calibration.read_bytes()).hexdigest(),
                  independent_pin=sha256(a.independent.read_bytes()).hexdigest(),calibration_owner=cal['owner_pin'],
                  independent_owner=ind['owner_pin'])
    run(cal['seed'],a.assets,a.out,arms=ARMS,a_waves=3,provider_factory=factory,
        experiment_metadata=metadata,basis_by_arm=bases,expected_projector_pin=cal['projector_pin'])
