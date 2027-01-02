"""Deterministic charged cutset connectivity at all tiny cap cutoffs."""
import hashlib,json,os,subprocess,sys,unittest
from dataclasses import asdict,replace
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_cutset_groups import group_fixture
from .observed_cutset import CutsetIntent,read_cutset_count


def probe(core):
    c=load_core(core);b=bind_hkb_read(c.read);out=[]
    for kind in ('k4_tail','k4_forest','overlap'):
        w,p,C,O=group_fixture(c,373304,3,kind,'complete')
        for pattern in (p,replace(p,atoms=p.atoms[::-1])):
            i=CutsetIntent(pattern,C,O);z=read_cutset_count(b,w,i,budget=1000000,method='condition_grouped')
            assert z.count_independently_verified
            for cap in (*range(0,320),z.work_units-1,z.work_units):
                x=read_cutset_count(b,w,i,budget=cap,method='condition_grouped');assert x.work_units<=cap
                if cap==z.work_units:assert x==z
                elif not x.count_independently_verified:assert not x.current_edges and not x.conditions
                out.append(asdict(x))
    return hashlib.sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class TestCutsetLowCapPortability(unittest.TestCase):
    def test_exact_low_cap_receipts_independent_of_hash_seed(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not path:self.skipTest('actual pinned current HKB required')
        parent=Path(__file__).resolve().parent.parent
        code='import sys; sys.path.insert(0,sys.argv[2]); from goa_yellow.test_cutset_low_cap_portability import probe; print(probe(sys.argv[1]))'
        out=[]
        for seed in ('0','1','123'):
            env=dict(os.environ,PYTHONHASHSEED=seed)
            out.append(subprocess.check_output([sys.executable,'-c',code,str(Path(path).resolve()),str(parent)],env=env,text=True,timeout=60).strip())
        self.assertEqual(len(set(out)),1)
        self.assertEqual(len(out[0]),64)
