"""Optional future CPU-only latency-prior ablation, never default.

Compare the frozen source CAL fixed baseline, token/sequence observed reward,
and independent CPU latency prior on a fresh native owner. The prior is
learned from speed seed12161 only; 12163 was held timing diagnostic. All
programs keep the common deterministic declared work cap. No plan is
selected using native held labels or measured held timing.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from .native_operator import run
from .native_operator_bank import build
from .native_operator_latency import read_cost_prior

ARMS=('strong_fixed','adaptive','stable_token','adaptive_seq','adaptive_seq_latency')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--a-waves',type=int,choices=(2,3,4),default=3);p.add_argument('--arms',nargs='+',default=ARMS);p.add_argument('--histogram-sham',action='store_true')
    a=p.parse_args()
    prior=read_cost_prior(a.prior)
    if a.seed in (12131,12137,12143,12149,12157,12161,12163):
        raise ValueError('latency ablation requires fresh owner seed')
    pin=sha256(a.prior.read_bytes()).hexdigest()
    def factory(stage,arm,seed,geo,rows,fr,previous,eos_id):
        return build(stage,arm,seed,geo,rows,fr,previous,eos_id=eos_id,cost_prior=prior)
    run(a.seed,a.assets,a.out,arms=a.arms,a_waves=a.a_waves,provider_factory=factory,experiment_metadata={'latency_prior_pin':pin,'latency_prior':prior},histogram_sham=a.histogram_sham)
    d=json.loads(a.out.read_text());d['latency_prior_pin']=pin;d['latency_prior']=prior
    a.out.write_text(json.dumps(d,allow_nan=False))
