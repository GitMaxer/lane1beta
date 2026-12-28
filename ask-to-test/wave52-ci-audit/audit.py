"""Read-only aggregation of Wave52 native CI artifact; not a new experiment."""
import collections, hashlib, json, sys, zipfile
from pathlib import Path
src=Path(sys.argv[1]); payload=src.read_bytes()
z=zipfile.ZipFile(src); r=json.loads(z.read('adaptive_theta_credit.json'))
out={'artifact_sha256':hashlib.sha256(payload).hexdigest(),'status':r['status'],'source_restored':r['source_restored'],'eval_executed_ticks_including_before':r['eval_executed_ticks'],'arms':{}}
for name,a in r['arms'].items():
    cnt=collections.Counter(); recalls=[]
    for p in a['presentations']:
        for row in p['receipts']:
            credit=row['wave52_credit']
            cnt['positions']+=1
            cnt['verified_episode_positions']+=bool(credit['verified_episode_ids'])
            cnt['verified_next_positions']+=credit['verified_next_id'] is not None
            cnt['requested_positions']+=credit['requested_fraction']>0
            cnt['status_'+credit['status']]+=1
    for case,x in a['recall'].items():
        rp=x['role_preparation']; tc=rp['query']['theta_control']
        recalls.append({'case':case,'split':x['split'],'expected_ids':x['expected_ids'],'decoder_ids':x['decoder_ids'],'status':x['status'],'diagnostic':x['diagnostic']['classification'],'executed_ticks':x['executed_ticks'],'prep_ticks':rp['prep_hippo_ticks'],'prep_direct_recall_ticks':rp['prep_direct_recall_ticks'],'prep_consumed_windows':rp['prep_consumed_windows'],'theta_control':tc,'allowed':[{k:h[k] for k in ('tick','retrieval_consumed','direct_ids')} for h in rp['hippo_rows'] if not h['gate_blocked']]})
    out['arms'][name]={'train_ticks':a['physical_training_ticks'],'weights_sha256':a['final_weights_sha256'],'credit_counts':dict(cnt),'reported_applied_positions':a['episodic_credit']['applied_positions'],'credit_delta_sum':a['episodic_credit']['actual_projector_delta_norm_sum'],'discrimination':a['discrimination'],'recalls':recalls}
print(json.dumps(out,indent=2,allow_nan=False))
