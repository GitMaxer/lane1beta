"""Joint learned orientation candidate and structural role operator on actual Flat input."""
import argparse,json,re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation_interface import (
    pair_fit_rows,fit_pair,anchor_and_calibrate,ClauseEvidence,_score
)
from experiments.knowledge_core_unification.hmce.vsa2_residual.role_joint_probe import run_joint
from experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe import ASSETS,SOURCE_FILES


def model_scopes(core):
    rng=np.random.default_rng(814185)
    pool=sorted((int(i),t[1:]) for t,i in core.vsa_encoder.vocab.items()
                if re.fullmatch(r'Ġ[A-Z][a-z]{3,8}',t))
    pool=iter([pool[int(i)] for i in rng.choice(len(pool),size=320,replace=False)])
    seen=set()
    def name():
        i,n=next(pool);assert i not in seen;seen.add(i);return i,n
    groups=[(f'producer-pair:{i}',tuple(name()[1] for _ in range(4))) for i in range(24)]
    pair_rows=pair_fit_rows(core,groups,mixed=True)
    pair=fit_pair(pair_rows)
    def clause(group,phrase,slot):
        a,b=name(),name()
        text=f'{a[1]} {phrase} {b[1]}.'
        ids=core.encode_text(text)
        assert ids[0]==a[0] and ids[-2]==b[0]
        v=np.stack([core.get_vec64(t).detach().float().cpu().numpy() for t in ids])
        return ClauseEvidence.from_tokens(group,sha256(text.encode()).hexdigest(),v,
                                          ((0,1),(len(ids)-2,len(ids)-1)),slot)
    anchor_forms=(('forwarded a paper to',0),('accepted a gift from',1),('was greeted by',1))
    cal_forms=(('gave a notice to',0),('obtained a parcel from',1),('was observed by',1))
    anchors=[clause(f'producer-anchor:{i}',*anchor_forms[i%3]) for i in range(12)]
    known=[clause(f'producer-known-cal:{i}',*cal_forms[i%3]) for i in range(24)]
    distinct=('and','worked with','stood near','walked beside')
    same=('hid the news from','talked to','waited by')
    unknown_transfer=[clause(f'producer-transfer-unknown:{i}',distinct[i%4],None) for i in range(12)]
    unknown_open=[clause(f'producer-open-unknown:{i}',same[i%3],None) for i in range(12)]
    ap=sha256(json.dumps([asdict(r) for r in anchors],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    votes=[]
    for i,r in enumerate(anchors):
        raw,distance=_score(pair,r.view)
        implied=r.agent_slot if raw>0 else 1-r.agent_slot
        votes.append({'group':r.group,'form':anchor_forms[i%3][0],
                      'observed_actor_slot':r.agent_slot,'signed_score':raw,
                      'context_distance':distance,'implied_positive_slot':implied if abs(raw)>1e-10 else None})
    stats={'pair_fit_rows':len(pair_rows),'pair_fit_groups':len(groups),
           'anchors':len(anchors),'known_calibration_groups':len(known),
           'unknown_calibration_groups_per_arm':len(unknown_transfer),
           'excluded_native_lexical_ids':len(seen),'pair_pin':pair.digest(),
           'anchor_receipt':ap,'anchor_votes':votes}
    models={}
    for key,unknown in (('restricted_transfer_scope',unknown_transfer),
                        ('open_same_marker_unknown_cal',unknown_open)):
        try:models[key]=(anchor_and_calibrate(pair,anchors,known+unknown),None)
        except ValueError as exc:
            # Inconsistent external absolute sign is a substantive refusal,
            # not a reason to cherry-pick or substitute a gold orientation.
            receipt=sha256(json.dumps({'pair':pair.digest(),'anchor':ap,'scope':key,
                             'reason':str(exc)},sort_keys=True).encode()).hexdigest()
            models[key]=(None,{'reason':str(exc),'rejection_receipt':receipt,'anchor_pin':ap})
    return models,seen,stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    hashes={f:sha256((a.root/f).read_bytes()).hexdigest() for f in SOURCE_FILES}
    pref='experiments/knowledge_core_unification/hmce/vsa2_projector/'
    producer_hashes={pref+f:sha256((a.root/(pref+f)).read_bytes()).hexdigest() for f in ('role_orientation_interface.py','role_orientation_curriculum.py','role_orientation.py')}
    report={'scope':'actual Flat source-only orientation candidate to semantic role operator; authored span and predicate scope, no physical learning',
            'seeds':a.seeds,'torch':torch.__version__,'numpy':np.__version__,'assets':ASSETS,
            'source_sha256':hashes,'producer_source_sha256':producer_hashes,'rows':[]}
    for seed in a.seeds:
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation='coincidence',collect_telemetry=False)
        try:
            models,excluded,stats=model_scopes(core)
            print(seed,'producer',stats,flush=True)
            out={'seed':seed,'producer_fit':stats,'arms':{}}
            for key,(model,refusal) in models.items():
                if model is not None:
                    print(seed,key,'coverage',model.calibration_coverage,'margin',model.margin,'radius',model.radius,flush=True)
                    result=run_joint(core,model.predict,model.digest(),model.anchor_pin,excluded)
                    out['arms'][key]={'anchor_consistent':True,
                                      'gate_enabled':model.radius is not None,
                                      'calibration_coverage':model.calibration_coverage,
                                      'margin':model.margin,'radius':model.radius,'joint':result}
                else:
                    print(seed,key,'producer refused',refusal['reason'],flush=True)
                    def reject(x,spans):
                        return {'status':'unknown','model_pin':refusal['rejection_receipt'],
                                'anchor_pin':refusal['anchor_pin'],'authority':'none'}
                    result=run_joint(core,reject,refusal['rejection_receipt'],refusal['anchor_pin'],excluded)
                    out['arms'][key]={'anchor_consistent':False,'gate_enabled':False,
                                      'calibration_coverage':0.,'margin':None,'radius':None,
                                      'producer_refusal':refusal,'joint':result}
            report['rows'].append(out)
        finally:core.close()
    print('RESULT_JSON_BEGIN')
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
