"""Prospective deterministic charged traversal (V5 overlay / current cutset)."""
import hashlib,json,os,subprocess,sys,unittest
from dataclasses import asdict
from pathlib import Path
from .benchmark_regular_goal_overlay_transfer import conflict_world,transfer_menu
from .benchmark_regular_goal_overlays import FULL,S,OWNER
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_goal_overlays import evaluate_hypothetical_goal_overlays,verify_hypothetical_goal_overlays
from .test_observed_cutset_groups import group_fixture
from .observed_cutset import CutsetIntent,read_cutset_count


def probe(core_path):
    c=load_core(core_path);b=bind_hkb_read(c.read)
    seed=10047414;w,q,laws=conflict_world(c,seed,9,1)
    ts,ps,pairs=transfer_menu(w,q,laws,seed+7,True)
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    k=dict(targets=ts,proposals=ps,pairs=pairs,declared_universe=True,budget=FULL)
    out={}
    for method,evidence in [('literal','membership'),('packed','membership'),('packed_reverse','membership'),('literal','witness'),('packed_reverse','witness')]:
        def read(cap):return evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,**k,total_work_units=cap,method=method,evidence=evidence)
        z=read(1000000);assert z.complete
        lo=read(z.work-1);hi=read(z.work);fixed=read(3100)
        assert not lo.complete and not lo.outcomes and not lo.current_goals and hi==z
        assert fixed.work<=3100 and (fixed.complete or not fixed.outcomes and not fixed.current_goals)
        v=verify_hypothetical_goal_overlays(b,w,pin,q,laws,z,**k,total_work_units=1000000,evidence=evidence);assert v.ok
        out[method+'_'+evidence]=[asdict(z),asdict(lo),asdict(fixed),asdict(v)]
    w,p,cutset,order=group_fixture(c,373304,3,'k4_forest','complete');i=CutsetIntent(p,cutset,order,True)
    def read(cap):return read_cutset_count(b,w,i,budget=cap,method='condition_grouped')
    z=read(1000000);assert z.count_independently_verified and z.condition_output_independently_verified and z.pattern_count==729
    lo=read(z.work_units-1);hi=read(z.work_units);fixed=read(4674)
    assert hi==z and not lo.condition_output_independently_verified and lo.work_units<=z.work_units-1
    assert fixed.work_units<=4674
    out['cutset']=[asdict(z),asdict(lo),asdict(fixed)]
    # Full result bytes (including exact current receipt order, work, cap and
    # refusal diagnostics), not just count/shape. No new golden threshold.
    raw=json.dumps(out,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()


class TestLogicalWorkPortability(unittest.TestCase):
    def test_hash_seed_independent_exact_work_and_boundary(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not path:self.skipTest('actual pinned HKB required')
        # Pytest may import this package under its short name; explicitly
        # bind child import to the identical source directory.
        parent=Path(__file__).resolve().parent.parent
        code='import sys; sys.path.insert(0,sys.argv[2]); from goa_yellow.test_logical_work_portability import probe; print(probe(sys.argv[1]))'
        outputs=[]
        for seed in ('0','2','123'):
            env=dict(os.environ,PYTHONHASHSEED=seed)
            outputs.append(subprocess.check_output([sys.executable,'-c',code,str(Path(path).resolve()),str(parent)],env=env,text=True,timeout=60).strip())
        self.assertEqual(len(set(outputs)),1)
        self.assertEqual(len(outputs[0]),64)
