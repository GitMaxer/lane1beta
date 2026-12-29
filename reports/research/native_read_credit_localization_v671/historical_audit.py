"""Compare reconstruction of V670's actual source and cap1 natural outputs."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
new=json.loads((base/'seed-6701.json').read_text());old=json.loads((base.parent/'native_content_role_contrast_v670'/'seed-6701.json').read_text())
r={'captures':{},'behavior':{},'pair_receipts_exact':new['arms']['contrast_cone']['pair_receipts']==old['arms']['contrast_cone']['pair_receipts'],'local_receipts_exact':new['arms']['contrast_cone']['local_receipts']==old['arms']['contrast_cone']['local_receipts'],'replay_ticks_equal':new['arms']['contrast_cone']['replay_ticks']==old['arms']['contrast_cone']['replay_ticks'],'actual_updates_equal':new['arms']['contrast_cone']['actual_updates']==old['arms']['contrast_cone']['actual_updates']}
for key in ('fit','pre','contrast_cone'):
    a=new['capture'][key];b=old['capture'][key];r['captures'][key]=dict(whole_owner_exact=a['pins']['owner']==b['pins']['owner'],weights_exact=a['pins']['weights']==b['pins']['weights'],source_exact=a['pins']['source']==b['pins']['source'],archive_features_exact=a['archive']['feature_matrix_sha256']==b['archive']['feature_matrix_sha256'],labels_exact=a['archive']['labels_sha256']==b['archive']['labels_sha256'],gaps_exact=all(a[k]==b[k] for k in ('keys','content','role')),raw_except_prefill_exact=[{k:v for k,v in x.items() if k!='prefill_sha256'} for x in a['receipts']]==[{k:v for k,v in x.items() if k!='prefill_sha256'} for x in b['receipts']])
for key in ('pre','contrast_cone'):
    r['behavior'][key]={g:new['behavior'][key]['reports'][g]['rows']==old['behavior'][key]['reports'][g]['rows'] for g in ('K','B','R','T','U')}
print(json.dumps(r,indent=2))
