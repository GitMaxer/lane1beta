"""Fresh direct scoped-orientation-bank -> semantic role blocks -> operator.

Context dispatch is externally supplied by the authored source scope, not
learned predicate classification. Exact bank/model/source/view pins checked.
The earlier mixed global orientation anchor failure remains independent.
"""
import argparse,json,re
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation_interface import fit_pair,pair_fit_rows
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import (
    OrientationBank,ContextReceipt
)
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_benchmark import (
    BY,TRANSFER_SCOPE,transfer_fit_rows,make_evidence
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.scoped_role_bridge import route_scoped
from experiments.knowledge_core_unification.hmce.vsa2_residual.role_joint_probe import run_joint
from experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe import ASSETS,SOURCE_FILES


def model_scopes(core):
    rng=np.random.default_rng(814193)
    pool=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items()
                if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
    pool=iter([pool[int(i)] for i in rng.choice(len(pool),size=320,replace=False)])
    seen=set()
    def name():
        i,n=next(pool);assert i not in seen;seen.add(i);return n
    def alloc(tag,n,k):
        return [(f'{tag}:{i}',tuple(name() for _ in range(k))) for i in range(n)]
    fit_a,fit_b=alloc('bank-by-fit',16,4),alloc('bank-transfer-fit',16,4)
    an_a,an_b=alloc('bank-by-anchor',4,2),alloc('bank-transfer-anchor',4,2)
    ca_a,ca_b=alloc('bank-by-cal',16,2),alloc('bank-transfer-cal',16,2)
    pair_a_rows=pair_fit_rows(core,fit_a,mixed=False)
    pair_b_rows=transfer_fit_rows(core,fit_b)
    pair_a=fit_pair(pair_a_rows);pair_b=fit_pair(pair_b_rows)
    anchor_a,_=make_evidence(core,an_a,BY,'anchor')
    anchor_b,_=make_evidence(core,an_b,TRANSFER_SCOPE,'anchor')
    cal_a,guard_a=make_evidence(core,ca_a,BY,'cal')
    cal_b,guard_b=make_evidence(core,ca_b,TRANSFER_SCOPE,'cal')
    stats={'excluded_native_lexical_ids':len(seen),'pair_fit_rows_by':len(pair_a_rows),
           'pair_fit_rows_transfer':len(pair_b_rows),'pair_fit_groups_per_scope':16,
           'anchor_groups_per_scope':4,'calibration_groups_per_scope':16,
           'pair_pins':{BY:pair_a.digest(),TRANSFER_SCOPE:pair_b.digest()}}
    result={}
    for arm,a,b in (('declared_scope',cal_a,cal_b),('same_marker_unknown_cal',guard_a,guard_b)):
        first=OrientationBank();status={}
        for ctx,p,an,ca in ((BY,pair_a,anchor_a,a),(TRANSFER_SCOPE,pair_b,anchor_b,b)):
            try:new=first.with_context(ctx,p,an,ca,expected_digest=first.digest())
            except ValueError as exc:
                status[ctx]=str(exc);new=first
            else:status[ctx]='qualified'
            if ctx==BY:after_by=new
            first=new
        result[arm]=(after_by,first,status)
    return result,seen,stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8323,8339])
    p.add_argument('--restore',action='store_true',help='restore and verify v2 snapshot before reading')
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    pref='experiments/knowledge_core_unification/hmce/vsa2_projector/'
    producer_hashes={pref+f:sha256((a.root/(pref+f)).read_bytes()).hexdigest() for f in
        ('scoped_orientation_bank.py','scoped_orientation_benchmark.py','role_orientation_interface.py',
         'role_orientation_curriculum.py','role_orientation.py')}
    scope=('actual Flat read, restored exact scoped orientation bank v2 source receipt to semantic roles, authored context and span scope' if a.restore else
           'actual Flat read, exact scoped orientation bank source receipt to semantic roles, authored context and span scope')
    report={'scope':scope,
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,'assets':ASSETS,
            'source_sha256':hashes,'producer_source_sha256':producer_hashes,'rows':[]}
    for seed in a.seeds:
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation='coincidence',collect_telemetry=False)
        try:
            models,excluded,stats=model_scopes(core)
            print(seed,'producer',stats,flush=True)
            out={'seed':seed,'producer_fit':stats,'arms':{}}
            for arm,(old,bank,status) in models.items():
                if a.restore:
                    expected=bank.digest()
                    restored=OrientationBank.restore(bank.snapshot(),expected_digest=expected)
                    assert restored.digest()==expected
                    assert {e.context:e.model.digest() for e in restored.entries}=={e.context:e.model.digest() for e in bank.entries}
                    bank=restored
                manifest={e.context:e.model.digest() for e in bank.entries}
                pin=bank.digest();anchor_digest=sha256(json.dumps(
                    {e.context:e.model.anchor_pin for e in bank.entries},sort_keys=True).encode()).hexdigest()
                counts={};retention={'checked':0,'changed':0}
                def build(tokens,spans,scope,source_sha):
                    ctx={'transfer':TRANSFER_SCOPE,'by':BY}.get(scope,'unsupported-domain/v1')
                    receipt=ContextReceipt.from_observation(ctx,source_sha,tokens,spans)
                    if ctx==BY and any(e.context==BY for e in old.entries):
                        retention['checked']+=1
                        retention['changed']+=int(old.predict(receipt,tokens,spans)!=bank.predict(receipt,tokens,spans))
                    z=route_scoped(bank,receipt,tokens,spans,expected_bank_pin=pin,
                                   expected_context=ctx,expected_model_pin=manifest.get(ctx),
                                   expected_source_sha=source_sha)
                    counts[z.status]=counts.get(z.status,0)+1
                    return z
                result=run_joint(core,None,pin,anchor_digest,excluded,source_builder=build)
                assert retention['changed']==0
                print(seed,arm,status,counts,retention,flush=True)
                out['arms'][arm]={'scope_status':status,'bank_pin':pin,'old_bank_pin':old.digest(),
                    'model_pins':manifest,'anchor_pins':{e.context:e.model.anchor_pin for e in bank.entries},
                    'calibration_coverage':{e.context:e.model.calibration_coverage for e in bank.entries},
                    'old_by_retention':retention,'source_bridge_status_counts':counts,'joint':result}
            report['rows'].append(out)
        finally:core.close()
    print('RESULT_JSON_BEGIN')
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
