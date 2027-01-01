"""Detached observed prefix and source-positive episode alignment audit."""
import json,sys,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from position_edit_alignment import conservative
def run(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual native source fork')
    panel={q.source_id:q for q in rp.source_panel()};ids={};target={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];eid=w['episode_id'];q=panel[l['sid']];ids[eid]=q.key+(q.context.literal,q.operation)
        z=l['native_status']['token_credit_receipts'];require([r['target_position']for r in z]==list(range(len(z))) and all(r['prefix_ids']==[t['target_token_id']for t in z[:i]]for i,r in enumerate(z)),'actual ordered historical teacher receipts')
        target[eid]=tuple(r['target_token_id']for r in z)
    rows=[]
    for arm in ('cue_token_raw','cue_token_bound'):
        xarm=x['arms'][arm];position_shadow=x['arms'].get('cue_token_position_shadow',{}).get('position_trace',[])
        for r in xarm['actual_vote_trace']:
            sid=r['source'];q=panel[sid];k=q.key+(q.context.literal,q.operation);prefix=tuple(r['prefix']);positive=[c for c in r['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])if c['status']=='positive']
            val=dict(arm=arm,source=sid,prefix=list(prefix),positive=len(positive),inside=bool(positive)and all(ids[c['dht_episode_id']]==k for c in positive))
            if val['inside']:
                hist=[(c['dht_episode_id'],target[c['dht_episode_id']],c['strength'])for c in positive];native={};offset0={}
                for eid,seq,strength in hist:
                    for offset,tok in enumerate(seq[len(prefix):len(prefix)+16]):
                        v=strength*.85**offset;native[tok]=max(native.get(tok,0.),v)
                        if offset==0:offset0[tok]=max(offset0.get(tok,0.),v)
                require(len(native)==r['vote_count'],'actual native count matches reconstruction')
                if arm=='cue_token_bound' and position_shadow:
                    z=[z for z in position_shadow if z['source']==sid and z['physical_tick']==r['physical_tick'] and tuple(z['prefix'])==prefix]
                    require(len(z)==1 and {int(t):v for t,v in z[0]['native_votes'].items()}==native,'independent actual raw vote score exact')
                    val['actual_vote_score_exact']=True
                g=conservative(prefix,hist,native);val.update(naive_position=offset0,alignment=g)
            rows.append(val)
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],rows=rows,no_native_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
