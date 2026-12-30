"""Reproducible V7 source witness and targeted property-map law controls. No native owner."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
from crossed_v7 import inventory,certificate,teacher
from property_bridge_v7 import PropertyBridgeV7,PropertyConfig,law_inventory,measurements,LAW_VARIANTS
from typed_geometry import sha,canon
def record(s):
    return {'source_id':s.source_id,'raw':s.prompt,'raw_sha':s.digest,'revision':s.revision,'split':s.split,'window':s.window,'category':s.category,
            'measurement_receipts':[m.digest for m in measurements(s)]}
def run(law,variant):
    rows,held=law_inventory(law,variant);m=PropertyBridgeV7(PropertyConfig(enabled=True))
    windows=[m.observe_window([s for s in rows if s.window==w],w)for w in (0,1)]
    report=m.fit()['report'];snap=m.snapshot();assert m.verify_snapshot(snap)
    expected={f'{c}:{d}'for c in ('Dawn','Night')for d in ('A_to_B','B_to_A')}if law=='contextual'else{'shared:A_to_B','shared:B_to_A'}if law=='global'else set()
    assert set(report['active'])==expected
    diag={k:m.diagnostic([s for s in held if s.category==k])for k in ('law_held_new_pair_fact','law_held_interpolation')}
    q=np.random.default_rng(np.random.SeedSequence([3817,variant])).normal(size=64).astype(np.float32)
    receipts=[];status=Counter()
    for s in held:
        rr=[]
        for mode in ('active','shared','wrong_route','blind_bank','stock'):
            r=m.sidecar(s.raw,q,mode)
            assert r.vector_bytes==q.tobytes()
            status.update(x['status']for p in r.participants for x in p['directions'].values())
            rr.append(dict(mode=mode,digest=r.digest,status=r.status,participants=r.participants))
        receipts.append(dict(source_id=s.source_id,raw_sha=s.digest,category=s.category,arms=rr))
    summary=dict(law=law,variant=variant,values=LAW_VARIANTS[variant],windows=windows,report=report,diagnostic=diag,
                 snapshot_sha=snap['sha256'],snapshot_verified=True,sidecar_base_sha=sha(q.tobytes()),held_sources=len(held),sidecar_cases=len(held)*5,direction_status=dict(status))
    full=dict(summary=summary,snapshot=snap,train_sources=[record(s)for s in rows],held_sources=[record(s)for s in held],sidecar_receipts=receipts)
    return summary,full

def audit_prior(repo):
    from crossed_panel import inventory as v4inventory,relation_eval as v4relation,required_response
    paths={'v4':repo/'experiments/knowledge_core_unification/blue_hmce_engineering/crossed_panel.py',
           'g2':repo/'experiments/knowledge_core_unification/blue_hmce_relation_gate/run_v4_gate.py',
           'g2_prereg':repo/'experiments/knowledge_core_unification/blue_hmce_relation_gate/V4_NATIVE_PREREGISTRATION.md'}
    counts={c:len(s)for c,s in v4relation('B').items()}
    tr=[s for s in v4inventory('B')if s.split in ('fit','cal')]
    assert all(required_response(s.raw).encode()not in s.raw for s in tr)
    g=paths['g2'].read_text().splitlines();p=paths['g2_prereg'].read_text()
    return dict(pins={k:sha(v.read_bytes())for k,v in paths.items()},v4_train_hidden_badge=Counter(required_response(s.raw)for s in tr),v4_known_held_categories=counts,
                g2_source_lines={k:[i+1 for i,line in enumerate(g)if pattern in line]for k,pattern in [
                    ('train_both_fit_cal','train=[x for x in v4.inventory'),('hidden_teacher_mapping','v4.required_response(s.raw)'),('badge_absence_check','B badge absent from raw evidence'),('unknown_no_target',"category=='unknown_ref_geometry'")]},
                g2_prereg_strict_seen_not_precondition='Strict seen gate measured not precondition' in p,
                limitation='V4/G2 hidden arbitrary badge transfer only interpretable given independently measured prior known-ref badge acquisition. G2 all96 FIT/CAL native train, unknown refs no label, strict seen gate not precondition. V6 showed novel category only context change at same core; not evidence of truly new ordered pair/fact relation inference. No G2 native efficacy reanalysis here.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--full',type=Path,required=True);a=p.parse_args()
    panels={task:certificate(inventory(task))for task in ('identity','mass','kind','texture','badge')}
    a.panel.write_text(json.dumps(panels,sort_keys=True,indent=2)+'\n')
    summaries=[];full=[]
    for variant in range(3):
        for law in ('contextual','global','linear_null'):
            s,f=run(law,variant);summaries.append(s);full.append(f)
            print(variant,law,s['report']['active'],'held',s['held_sources'],'sidecar',s['sidecar_cases'],flush=True)
    prior=audit_prior(a.repo)
    out={'scope':'exact grammar-controlled source geometry and property bridges, no native reads/writes; no acquired knowledge claim',
         'prior_label_audit':prior,'law_variants':summaries,'panel_rows':{k:v['rows']for k,v in panels.items()}}
    a.summary.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    # Deterministic gzip, complete raw source receipts, model coefficients, per-case sidecar observed facts and residuals.
    a.full.write_bytes(gzip.compress(canon({'scope':out['scope'],'law_variants':full}),mtime=0))
