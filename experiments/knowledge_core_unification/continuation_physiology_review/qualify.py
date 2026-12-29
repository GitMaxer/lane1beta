"""Read-only qualification of archival Stage132/133, independent of production runtime."""
from __future__ import annotations
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'tools/probes/ca3_fix/results'
PIN132='ab427bf63e6fa94ec5a59fc97aef89d16db6da7d56039fcacc8372fd7e2f8cdf'
PIN133='a58eecdeb224d28826b172ab914bd3a56dab1eeae3f6fee860735a0add2d4050'
def require(v,msg):
    if not v:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(root):
    for row in (root/'SHA256SUMS').read_text().splitlines():
        expected,p=row.split(maxsplit=1);p=(root/p.lstrip('*')).resolve()
        require(p.is_relative_to(root.resolve()) and sha(p)==expected,'archival source mismatch')
def summarize(d):
    require(set(d['mechanisms'])=={'ahp','ado'},'mechanisms')
    out={};n_pulses=0
    for mechanism,r in d['mechanisms'].items():
        require(r['status']=='complete' and r['train_ticks']==496 and r['updates']==94,'native terminal or exposure')
        require(set(r['arms'])=={'baseline',mechanism+'_late',mechanism+'_early'},'arm inventory')
        for kind,g in r['arms'].items():
            v=g['groups'];f=v['free/joint'];t=v['teacher/joint'];h=v['free/heldout_joint']
            require(f['n']==t['n']==16 and h['n']==12,'panel inventory')
            for k in ('free/all','teacher/all'):
                c=v[k];require(c['first_four_route_equal']==c['n'],'route parity')
                require(c['pulse_cells']==c['pulse_state_input_exact'],'unmatched source state')
                if kind!='baseline':require(c['pulse_cells']==2*c['n'],'pulse inventory')
                else:require(c['pulse_cells']==0,'baseline pulse')
                n_pulses+=c['pulse_cells']
            out[mechanism+'/'+kind]=dict(free_joint_event=f['eventful'],free_joint_exact=f['exact'],teacher_joint_event=t['eventful'],teacher_joint_exact=t['exact'],held_joint_exact=h['exact'],median_free_peak=f['median_pyr_peak'])
    require(n_pulses==320,'paired pulse count')
    return dict(status='ARCHIVED_REPLAY_QUALIFIED_RESEARCH_ONLY',matched_pulse_pool_steps=n_pulses,observed=out,adaptive_policy_qualified=False,release_permitted=False)
def run():
    a=BASE/'current-role-continuation-physiology';b=BASE/'current-role-continuation-single-pulse';prior=BASE/'current-role-centered-credit-fresh/results/phase-main.jsonl.gz'
    manifest(a);manifest(b)
    x=subprocess.check_output([sys.executable,str(a/'audit.py'),str(a/'results/phase-main.jsonl.gz'),str(prior)])
    y=subprocess.check_output([sys.executable,str(b/'audit.py'),str(b/'results'),str(a/'results/phase-main.jsonl.gz')])
    require(hashlib.sha256(x).hexdigest()==PIN132 and hashlib.sha256(y).hexdigest()==PIN133,'exact archived summary drift')
    return dict(stage132_sha256=PIN132,stage133_sha256=PIN133,**summarize(json.loads(y)))
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,indent=2))
