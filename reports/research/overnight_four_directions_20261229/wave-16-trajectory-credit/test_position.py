import copy,hashlib
import torch
from test_lease import bank,raw
from position import score_position,consumer_diagnostics
def fixtures():
    d,h,q,rec,l=bank();l['score']=.7
    targets=h.episodes[0][5]['target_ids'];rows=[]
    for i,t in enumerate(targets):
        v=q if i==0 else -q
        rows.append(dict(prefix=targets[:i],target=t,certified=True,prediction=v.tolist(),prediction_sha=hashlib.sha256(v.numpy().tobytes()).hexdigest(),
                         receipt=dict(target_position=i,target_token_id=t,prefix_ids=targets[:i])))
    return d,h,q,rec,l,{17:rows}
def test_actual_native_presence_and_position_specific_match():
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[7])
    v,head,meta=score_position(h,l,pos,[7],q,-q,diag)
    assert meta['status']=='positive_position_reference' and meta['kind']=='native_recalled_position'
    assert meta['onset_cos']<-.99 and meta['position_cos']>.99 and set(head)=={3}
def test_explicit_lease_not_native_recall():
    d,h,q,rec,l,pos=fixtures();rec.recalled_episode_ids=[];rec.recall_scores=[]
    _,_,diag=raw(d,q,rec,[7])
    assert score_position(h,l,pos,[7],q,-q,diag,False)[0]=={}
    v,head,m=score_position(h,l,pos,[7],q,-q,diag,True)
    assert m['kind']=='bounded_prior_source_lease' and not m['native_recall_present'] and abs(m['weight']-.595)<1e-6
    c=consumer_diagnostics(diag,m,v,head);assert c['recalled_episode_ids']==[] and c['episode_comparisons'][0]['status']=='experimental_position_positive'
def test_wrong_prefix_no_vote():
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[3])
    assert score_position(h,l,pos,[3],q,-q,diag,True)[0]=={}
def test_missing_or_unlicensed_position():
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[7]);pos[17][1]['certified']=False
    assert score_position(h,l,pos,[7],q,-q,diag,True)[0]=={}
def test_corrupt_prediction_or_receipt():
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[7])
    pos[17][1]['prediction'][0]=99.;assert score_position(h,l,pos,[7],q,-q,diag,True)[2]['status']=='corrupt_position_prediction'
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[7]);pos[17][1]['receipt']['target_token_id']=987
    assert score_position(h,l,pos,[7],q,-q,diag,True)[2]['status']=='invalid_position_receipt'
def test_zero_prediction_no_vote():
    d,h,q,rec,l,pos=fixtures();_,_,diag=raw(d,q,rec,[7])
    assert score_position(h,l,pos,[7],q,torch.zeros_like(q),diag,True)[0]=={}
