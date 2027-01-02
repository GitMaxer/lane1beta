"""Deterministic metered MRV cutoffs with exact complete result parity."""
import hashlib,json,os,subprocess,sys,unittest
from dataclasses import asdict
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_cutset_groups import group_fixture
from .test_observed_cutset import TOPO
from .observed_cutset import CutsetIntent,read_cutset_count


def probe(core):
    c=load_core(core);b=bind_hkb_read(c.read);out=[]
    for kind,n,reg,j in (('overlap',8,'duplicate_filtered',2),('articulation',8,'duplicate_filtered',2),('star6',16,'sparse',3)):
        idx=tuple(TOPO).index(kind)
        w,p,C,O=group_fixture(c,12834000+idx*100+j,n,kind,reg)
        for method in ('condition_bucket','condition_grouped','condition_stream','direct_stream'):
            i=CutsetIntent(p,C,O,method!='direct_stream');full=read_cutset_count(b,w,i,budget=1000000,method=method)
            caps={16384,65536,262144,1000000}
            if full.count_independently_verified and (not i.include_conditions or full.condition_output_independently_verified):caps|={full.work_units-1,full.work_units}
            for cap in sorted(caps):
                x=read_cutset_count(b,w,i,budget=cap,method=method);assert x.work_units<=cap
                if not x.count_independently_verified:assert not x.current_edges and not x.conditions
                out.append(asdict(x))
    return hashlib.sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class TestCutsetMRVPortability(unittest.TestCase):
    def test_exact_capped_receipts_hash_seed_independent(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not path:self.skipTest('actual pinned current HKB required')
        parent=Path(__file__).resolve().parent.parent
        code='import sys; sys.path.insert(0,sys.argv[2]); from goa_yellow.test_cutset_mrv_portability import probe; print(probe(sys.argv[1]))'
        out=[]
        for seed in ('0','2','123'):
            env=dict(os.environ,PYTHONHASHSEED=seed)
            out.append(subprocess.check_output([sys.executable,'-c',code,str(Path(path).resolve()),str(parent)],env=env,text=True,timeout=60).strip())
        self.assertEqual(len(set(out)),1)
        self.assertEqual(len(out[0]),64)
