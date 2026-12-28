import pytest,torch
from tools.probes.deep_research_v_successor_map import fixture
from ziwago.research.successor_map import fit_successor_map,predict_successor,verify_successor
from ziwago.research.native_revision import owner_sha256


def test_model_calibration_disjoint_actual_recall_and_budget():
    owner,journal,tr,train=fixture(397,'permutation',train=4,test=1);before=owner_sha256(owner)
    model=fit_successor_map(owner,journal,train_lineages=train,valid_at=0,known_at=1);sha=model.sha256()
    assert len(model.edges)==4
    t=tr[-1];rec=owner.verify(t['ecs'][0],dg=t['dgs'][0],ca3=t['qs'][0][None])['recalled_episode_ids']
    args=dict(expected_model_sha256=sha,source_key=t['keys'][0],source_recalled=rec,arm='ridge')
    p=predict_successor(owner,journal,model,**args);assert p['status']=='feature_proposal'
    assert predict_successor(owner,journal,model,**(args|{'source_recalled':[]}))['feature'] is None
    assert verify_successor(owner,journal,model,**args,proposal=p,target_recalled=[],remaining_checks=0)['status']=='budget_exhausted'
    assert verify_successor(owner,journal,model,**args,proposal=p,target_recalled=[],remaining_checks=1)['selected_episode_id'] is None
    with pytest.raises(ValueError,match='altered'):verify_successor(owner,journal,model,**args,proposal=p|{'feature':-p['feature']},target_recalled=[],remaining_checks=1)
    with pytest.raises(ValueError,match='stale'):predict_successor(owner,journal,model,**(args|{'expected_model_sha256':'0'*64}))
    l=tr[0];lr=owner.verify(l['ecs'][0],dg=l['dgs'][0],ca3=l['qs'][0][None])['recalled_episode_ids']
    with pytest.raises(ValueError,match='leaked'):predict_successor(owner,journal,model,**(args|{'source_key':l['keys'][0],'source_recalled':lr}))
    with pytest.raises(ValueError,match='no eligible'):fit_successor_map(owner,journal,train_lineages=((('a'*64),'missing'),),valid_at=0,known_at=1)
    assert owner_sha256(owner)==before
