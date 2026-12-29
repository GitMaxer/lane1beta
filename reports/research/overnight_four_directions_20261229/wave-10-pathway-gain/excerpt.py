"""Small transparent selected evidence; full physical arrays remain local."""
import json
from pathlib import Path
p=Path(__file__).parent
def read(n):return json.loads((p/n).read_text())
out={}
rows=read('receipt.json')['rows']
out['physical_pathway']=[dict(seed=r['seed'],source=r['source'],state=r['state'],noise=r['noise'],arm=r['arm'],input_sha=r['input_sha'],relay_sha=r['relay']['sha'],cue_sha=r['recurrence']['cue_sha'],physical=r['sha'],metrics=r['recurrence']['metrics'],mismatch=r['mismatch'],novelty=r['novelty_da'],chem=r['chem']) for r in rows if r['seed']==117 and r['source']==0 and r['noise']==0 and r['state']=='high']
if (p/'coordinate_receipt.json').is_file():
 r=read('coordinate_receipt.json')['rows']
 out['internal_coordinate']=[dict(seed=x['seed'],source=x['source'],state=x['state'],noise=x['noise'],arm=x['arm'],input_sha=x['input_sha'],ec_sha=x['ec_sha'],dg_sha=x['dg_sha'],cue_sha=x['trace']['cue_sha'],ca3_sha=x['ca3_sha'],gain=x['trace']['gain'],mismatch=x['mismatch']) for x in r if x['seed']==117 and x['source']==0 and x['state']=='high' and x['noise']==0]
 out['cortex_consumer']=[dict(seed=x['seed'],source=x['source'],arm=x['arm'],state=x['state'],noise=x['noise'],input_sha=x['input_sha'],actual_burst=x['actual_burst'],bundle=x['bundle'],actual_cortical_da=x['actual_cortical_da'],physical=x['rec'],context_sha=x['context_sha']) for x in read('consume_receipt.json')['rows'] if x['source'] in (0,8) and x['state']=='high' and x['noise']==0]
(p/'evidence_excerpt.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print({k:len(v) for k,v in out.items()})
