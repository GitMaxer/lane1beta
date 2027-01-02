"""Independent same-world public exact-receipt cap portability regression."""
import hashlib,json,os,subprocess,sys,unittest
from dataclasses import asdict
from pathlib import Path
from .benchmark_regular_goal_overlay_transfer import conflict_world,transfer_menu
from .benchmark_regular_goal_overlays import S,OWNER
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveHypotheticalIntent,RecursiveHypotheticalConflictIntent,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint


def probe(core_path):
    c=load_core(core_path);b=bind_hkb_read(c.read);out={}
    for seed,n,variant,arms in (
        (10047121,8,0,(('conflict','projected',2480),('completion','branch',198947))),
        (10047414,9,1,(('completion','symbolic',3560),('conflict','symbolic',3200))),
    ):
        w,q,laws=conflict_world(c,seed,n,variant);ts,ps,pairs=transfer_menu(w,q,laws,seed+7,True)
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        for kind,method,edge in arms:
            i=RecursiveHypotheticalConflictIntent(pin,laws,q,ts[0],ps,True,'conflicts',method) if kind=='conflict' else RecursiveHypotheticalIntent(pin,laws,q,ts[0],ps,True,method)
            try:intent_fingerprint(i)
            except ValueError:pass
            else:raise AssertionError('hypothetical intent entered native stock allowlist')
            def read(cap):
                x=dispatch(w,i,budget=cap,hkb_binding=b);assert x==fast_dispatch(w,i,budget=cap,hkb_binding=b)
                r=x.result;assert r is not None and x.charged==r.work<=cap and r.pin==pin and r.target==ts[0]
                assert not x.execution_permitted and not r.execution_permitted and not r.hkb_support_qualified and not r.write_permitted
                if not r.complete:assert not getattr(r,'incompatible',()) and not getattr(r,'plans',())
                return r
            z=read(1000000);assert z.complete
            lo=read(z.work-1);hi=read(z.work);fixed=read(edge)
            assert not lo.complete and hi==z
            out[str((seed,kind,method))]=[asdict(z),asdict(lo),asdict(fixed)]
    return hashlib.sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class TestHypotheticalWorkPortability(unittest.TestCase):
    def test_hash_seed_independent_public_exact_work_and_boundary(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not path:self.skipTest('actual pinned HKB required')
        parent=Path(__file__).resolve().parent.parent
        code='import sys; sys.path.insert(0,sys.argv[2]); from goa_yellow.test_hypothetical_work_portability import probe; print(probe(sys.argv[1]))'
        outputs=[]
        for seed in ('0','2','123'):
            env=dict(os.environ,PYTHONHASHSEED=seed)
            outputs.append(subprocess.check_output([sys.executable,'-c',code,str(Path(path).resolve()),str(parent)],env=env,text=True,timeout=60).strip())
        self.assertEqual(len(set(outputs)),1)
        self.assertEqual(len(outputs[0]),64)
