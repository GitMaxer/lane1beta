"""Detached native-function geometry from actual historical strengths/positions."""
import json,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual source fork')
    panel={q.source_id:q for q in rp.source_panel()};ids={};target={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];eid=w['episode_id'];q=panel[l['sid']];ids[eid]=q.key+(q.context.literal,q.operation)
        z=l['native_status']['token_credit_receipts'];require([r['target_position']for r in z]==list(range(len(z))) and all(r['prefix_ids']==[t['target_token_id']for t in z[:i]]for i,r in enumerate(z)),'actual ordered historical teacher receipts')
        target[eid]=tuple(r['target_token_id']for r in z)
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=x['seed'])
    owner=SimpleNamespace(get_vec64=enc.project_token_to_cortex)
    def unit(t):return F.normalize(enc.project_token_to_cortex(t).float().flatten(),p=2,dim=0)
    out={}
    for name in ('cue_token_stock','cue_token_raw','cue_token_bound'):
        arm=x['arms'][name];rows=[]
        for r in arm['actual_vote_trace']:
            if r['prefix']:continue
            q=panel[r['source']];k=q.key+(q.context.literal,q.operation);positive=[c for c in r['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])if c['status']=='positive']
            inside=bool(positive) and all(ids[c['dht_episode_id']]==k for c in positive);seq={target[c['dht_episode_id']]for c in positive}
            val=dict(source=r['source'],positive=len(positive),all_positive_same_slot=inside,unique_historical_sequences=len(seq),actual_vote_count=r['vote_count'])
            if inside and len(seq)==1:
                tokens=next(iter(seq))
                if len(tokens)==2 and tokens[1]==50256 and tokens[0]!=tokens[1]:
                    gain=r['vote_meta']['novelty_da_multiplier'];history={};now={}
                    for c in positive:
                        s=c['strength']
                        for offset,tok in enumerate(tokens):
                            history[tok]=max(history.get(tok,0.),s*.85**offset)
                            if offset==0:now[tok]=max(now.get(tok,0.),s)
                    history={t:s*gain for t,s in history.items()};now={t:s*gain for t,s in now.items()};require(len(history)==r['vote_count'],'actual native count consistent with reconstruction')
                    old=Flat._language_score_context(owner,[],history,torch.zeros(64));new=Flat._language_score_context(owner,[],now,torch.zeros(64));v0=unit(tokens[0]);ve=unit(tokens[1]);first=arm['evaluations'][r['source']]['rows'][0]
                    w=torch.softmax(torch.tensor([history[t]for t in tokens],dtype=torch.float32),dim=0)
                    val.update(raw_content_strength=history[tokens[0]],raw_future_eos_strength=history[50256],raw_eos_content_ratio=history[50256]/history[tokens[0]],raw_content_weight=float(w[0]),raw_future_eos_weight=float(w[1]),fresh_encoder_code_cosine=float(v0@ve),mixture_content_cosine=float(old@v0),mixture_eos_cosine=float(old@ve),position_content_cosine=float(new@v0),position_eos_cosine=float(new@ve),actual_first_winner=first['winner'],actual_first_target_margin=first.get('target_margin'),actual_correct=arm['evaluations'][r['source']]['correct'])
            rows.append(val)
        out[name]=rows
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],arms=out,detached_strength_reconstruction=True,no_live_encoder_identity=True,no_counterfactual_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2)+'\n')
