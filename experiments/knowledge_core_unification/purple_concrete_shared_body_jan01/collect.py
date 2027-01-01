import json
from pathlib import Path
p=Path(__file__).parent
files=lambda glob:[json.loads(f.read_text())for f in sorted(p.glob(glob))]
def summarize(x):
    out={}
    for m in ('flat','integer'):
        rs=[z['rows'][m]for z in x['phases']];up=[z['changes'][m]for z in x['phases']if m in z['changes']]
        out[m]=dict(initial=x['initial'][m],final=rs[-1],exact=sum(z['exact']for z in rs),negative=sum(z['negative']for z in rs),checkpoints=len(rs),receipts=sum(len(z['receipts'])for z in rs),save_ms=sum(z['save_ms']for z in rs),load_ms=sum(z['load_ms']for z in rs),produce_ms=sum(z['produce_ms']for z in rs),receive_and_replay_ms=sum(z['receive_and_replay_ms']for z in rs),replay_ms=sum(z['replay_ms']for z in rs),source_update_ms=sum(z['ms']for z in up),first_checkpoint=rs[0]['checkpoint_bytes'],last_checkpoint=rs[-1]['checkpoint_bytes'],receiver_checkpoints=sum('receiver_checkpoint_bytes'in z for z in rs),certificate_source_reads=sum(z['certificate'].get('source_fact_reads',0)for z in up),certificate_reused_pages=sum(z['certificate'].get('reused_pages',0)for z in up))
    return dict(seed=x['seed'],n=x['n'],regime=x['regime'],context_size=x['context_size'],cap=x['cap'],rss_kib=x['rss_kib'],arms=out)
out=dict(held=[summarize(x)for x in files('held_*.json')],pending=files('pending_*.json'),anchor=files('anchor_*.json'),memory=files('heap_*.json'))
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
