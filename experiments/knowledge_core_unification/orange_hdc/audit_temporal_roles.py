import json,sys,hashlib,random
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from temporal_role_cue import bind,cue
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual source fork')
    p={q.source_id:q for q in rp.source_panel()};ids={};target={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];eid=w['episode_id'];q=p[l['sid']];ids[eid]=q.key+(q.context.literal,q.operation)
        z=l['native_status']['token_credit_receipts'];require([r['target_position']for r in z]==list(range(len(z))) and all(r['prefix_ids']==[t['target_token_id']for t in z[:i]]for i,r in enumerate(z)),'actual ordered native teacher')
        target[eid]=tuple(r['target_token_id']for r in z)
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=x['seed'])
    owner=SimpleNamespace(get_vec64=enc.project_token_to_cortex)
    def unit(t):return F.normalize(enc.project_token_to_cortex(t).float().flatten(),p=2,dim=0)
    out=[];sample=random.Random(17211).sample(list(range(50257)),256);geometry=[]
    for seed in(17201,17203):
        for t in sample:
            v=unit(t);w=bind(v,1,seed);require(torch.equal(bind(w,1,seed).view(torch.int32),v.view(torch.int32)),'actual encoder role inverse bit exact')
            geometry.append(dict(seed=seed,token=t,self_cross=float(v@w)))
        for r in x['arms']['cue_token_bound']['actual_vote_trace']:
            if r['prefix']:continue
            q=p[r['source']];k=q.key+(q.context.literal,q.operation);pos=[c for c in r['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])if c['status']=='positive']
            if not pos or not all(ids[c['dht_episode_id']]==k for c in pos):continue
            seq={target[c['dht_episode_id']]for c in pos}
            if len(seq)!=1:continue
            t=next(iter(seq))
            if len(t)!=2 or t[-1]!=50256:continue
            native={};relative={};gain=r['vote_meta']['novelty_da_multiplier']
            for c in pos:
                for i,tok in enumerate(t):
                    v=c['strength']*.85**i*gain;native[tok]=max(native.get(tok,0.),v);relative[i,tok]=max(relative.get((i,tok),0.),v)
            require(len(native)==r['vote_count'],'actual native positive count')
            rawcue=Flat._language_score_context(owner,[],native,torch.zeros(64));tagged=cue(tuple((i,tok,v)for (i,tok),v in relative.items()),enc.project_token_to_cortex,seed)
            now=unit(t[0]);eos=unit(50256);future=bind(eos,1,seed)
            out.append(dict(mask_seed=seed,source=r['source'],raw_current_cos=float(rawcue@now),raw_eos_cos=float(rawcue@eos),tag_current_cos=float(tagged@now),tag_raw_eos_cos=float(tagged@eos),tag_future_role_cos=float(tagged@future),role_cross_cos=float(now@future),raw_token_cross_cos=float(now@eos),current_only_eos_cos=float(now@eos)))
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),actual_strength_role_rows=out,actual_fresh_encoder_sample=geometry,no_live_encoder_or_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2)+'\n')
