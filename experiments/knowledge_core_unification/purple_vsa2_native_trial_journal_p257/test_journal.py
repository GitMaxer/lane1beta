import json,pytest
from experiments.knowledge_core_unification.purple_vsa2_native_trial_journal_p257.journal import Journal

def test_resume_and_identity(tmp_path):
    p=tmp_path/'arms.json';meta={'runtime':'r','pin':'p','rng':'g','script':'s','seed':1};j=Journal(p,meta,['stock','candidate'])
    j.save('stock',{'training_ticks':5,'result':[1,2]});j=Journal(p,meta,['stock','candidate']);assert j.has('stock') and j.get('stock')['training_ticks']==5 and not j.has('candidate')
    with pytest.raises(ValueError):Journal(p,{**meta,'rng':'wrong'},['stock','candidate'])
    with pytest.raises(ValueError):j.save('stock',{})
    j.save('candidate',{'training_ticks':7});assert sum(v['training_ticks'] for v in Journal(p,meta,['stock','candidate']).results.values())==12
    raw=json.loads(p.read_text());raw['body']['arms']['stock']['training_ticks']=100;p.write_text(json.dumps(raw))
    with pytest.raises(ValueError):Journal(p,meta,['stock','candidate'])
def test_order(tmp_path):
    j=Journal(tmp_path/'a.json',{'pin':'a'},['a','b'])
    with pytest.raises(ValueError):j.save('b',{})
