"""Existing local projector on actual verified unambiguous head-channel observations."""
import torch
from types import SimpleNamespace
from ziwago.cognition.language.local_projector import LocalProjector
from control import WORDS,PROMPTS
from control_fit import free,vals
from context_live import ref_code
from literal_ledger import row_fingerprint
from scoped import ScopedLedger
from probe import sha
def calibrate_head(o,c,h,hf,seed,ctrl,base,query):
    assert base['accepted']
    owners={}
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source=next(x['source'] for x in ctrl['owners'] if x['eid']==eid)
        assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    ledger=ScopedLedger(h,c._id_to_token_raw,owners)
    words=[c.encode_text(w)[0] for w in WORDS[seed]];ids=[*words,c.eos_token_id]
    histories=[[],['quiet training context'],['quiet training context','background pattern'],['independent neutral probe'],['unrelated start marker','plain observation','neutral signal'],['ordinary scene','ambient light']]
    teacher=[]
    for i in (0,1):
        for hist in histories:
            r=query(o,c,h,hf,ledger,PROMPTS[seed][i],hist,'head','unconditional_control',words[i],words[1-i],teacher=True,unconditional=True)
            assert len(r['distributions'])==2;r['expected']=[words[i],c.eos_token_id];teacher.append(r)
    original=[x for q in base['train'] for x in q['rows'] if x['fresh']]
    rows=[(x['feature'],x['target']) for x in original];valid=[]
    for r in teacher:
        for i,d in enumerate(r['distributions']):
            target=r['expected'][i]
            positive=any(str(target) in e['head'] or target in e['head'] for e in d['evidence'])
            valid.append(dict(source=r['source'],pos=i,target=target,positive=positive,fresh=d['fresh'],feature_sha=__import__('hashlib').sha256(torch.tensor(d['features']).numpy().tobytes()).hexdigest()))
            if positive and d['fresh']:rows.append((d['features'],target))
    cols=[c.spiking_language_loop.token_to_col[t] for t in ids];loop=c.spiking_language_loop
    old=loop.w_projector.detach().clone();before=sha(old)
    feat=torch.tensor([x for x,_ in rows]);labels=torch.tensor([y for _,y in rows]);fresh=torch.ones(len(rows),dtype=torch.bool)
    acc=LocalProjector(loop.d_features,ids,ridge=.1);n=acc.observe_batch(feat,labels,fresh)
    supported=all(any(x['positive'] and x['fresh'] and x['target']==word for x in valid) for word in words) and bool((acc.counts>0).all())
    post=[];accepted=False
    if supported:
        mini=SimpleNamespace(token_ids=list(ids),d_features=loop.d_features,w_projector=old[:,cols].clone());acc.commit(mini)
        loop.w_projector[:,cols]=mini.w_projector
        mask=torch.ones(loop.w_projector.shape[1],dtype=torch.bool);mask[cols]=False;assert torch.equal(loop.w_projector[:,mask],old[:,mask])
        probes=[[],['outside weather'],['unrelated note','ambient silence','quiet background']]
        post=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],h) for h in probes for i in (0,1)]
        accepted=all(x['correct'] for x in post)
        if not accepted:loop.w_projector.copy_(old)
    print('head calibration',seed,'eligible',sum(x['positive'] and x['fresh'] for x in valid),'accepted',accepted,[x['decision'] for x in post],flush=True)
    return dict(accepted=accepted,supported=supported,initial_hash=before,final_hash=sha(loop.w_projector),physical_ticks=sum(r['ticks'] for r in teacher+post),public_calls=len(post),teacher_calls=len(teacher),
                projection_commits=int(supported),support=acc.counts.tolist(),obs_count=n,valid=valid,teacher=teacher,post=post)
