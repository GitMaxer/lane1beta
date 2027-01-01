import json,sys,hashlib,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require
from ziwago.core.sdr import CompositionalVSABPEEncoder
from fast_compact_tdr import fast_pin
from temporal_role_cue import mask
from balanced_temporal_role import choose
def stats(v,m):
    z=abs(v@m);return dict(mean=float(z.mean()),max=float(z.max()),q95=float(np.quantile(z,.95)),gt03=int(sum(z>.3)),n=len(z))
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual source fork')
    panel={q.source_id:q for q in rp.source_panel()};ids={};target={}
    for l in x['lessons']:
        w=l['actual_source_write_witnesses'][0];eid=w['episode_id'];q=panel[l['sid']];ids[eid]=q.key+(q.context.literal,q.operation)
        z=l['native_status']['token_credit_receipts'];require([r['target_position']for r in z]==list(range(len(z))), 'actual teacher order')
        target[eid]=tuple(r['target_token_id']for r in z)
    excluded=sorted({t for z in target.values()for t in z});assert 50256 in excluded
    e=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=x['seed'])
    candidates=[t for t in range(50257)if t not in excluded];draw=random.Random(17311).sample(candidates,1536);train=draw[:1024];held=draw[1024:];require(not(set(train)&set(held))and not(set(draw)&set(excluded)),'fixed disjoint unlabeled encoder samples')
    def unit(t):return F.normalize(e.project_token_to_cortex(t).float().flatten(),p=2,dim=0)
    def energy(tokens):
        v=torch.stack([unit(t)for t in tokens]).numpy().astype(np.float64);return v*v
    A=energy(train);B=energy(held);C=energy(excluded);start,s,path0=choose(A,17301);masks={'fixed17201':mask(1,64,17201).numpy(),'fixed17203':mask(1,64,17203).numpy(),'train_best':start,'train_refined':s};res={}
    for name,m in masks.items():
        rows=[]
        for r in x['arms']['cue_token_bound']['actual_vote_trace']:
            if r['prefix']:continue
            q=panel[r['source']];k=q.key+(q.context.literal,q.operation);pos=[c for c in r['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])if c['status']=='positive']
            if not pos or not all(ids[c['dht_episode_id']]==k for c in pos):continue
            seq={target[c['dht_episode_id']]for c in pos}
            if len(seq)!=1:continue
            tok=next(iter(seq))
            if len(tok)!=2 or tok[-1]!=50256:continue
            strength=max(c['strength']for c in pos)*r['vote_meta']['novelty_da_multiplier'];w=torch.softmax(torch.tensor([strength,.85*strength],dtype=torch.float32),dim=0)
            a=unit(tok[0]);eos=unit(50256);tag=eos*torch.from_numpy(m);require(torch.equal((tag*torch.from_numpy(m)).view(torch.int32),eos.view(torch.int32)),'actual native task role inverse')
            z=F.normalize(a*w[0]+tag*w[1],p=2,dim=0);rows.append(dict(source=r['source'],current_cos=float(z@a),future_tag_cos=float(z@tag),raw_eos_cos=float(z@eos),cross=float(a@tag)))
        res[name]=dict(mask=[int(z)for z in m],train=stats(A,m),held=stats(B,m),excluded_task=stats(C,m),actual_detached_role_cues=rows)
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),encoder_source_sha=fast_pin(e),train_ids_sha=hashlib.sha256(repr(train).encode()).hexdigest(),held_ids_sha=hashlib.sha256(repr(held).encode()).hexdigest(),excluded_task_tokens=excluded,accepted_train_swaps=path0,methods=res,no_native_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2)+'\n')
