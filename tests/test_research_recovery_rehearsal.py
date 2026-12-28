import torch,pytest
from ziwago.research.recovery_rehearsal import recovery_labels
def test_recovery_labels_observation_after_wrong_prefix():
    rows=[dict(position=0,prefix=(),eventful=True,feature=torch.ones(3),winner=4),dict(position=1,prefix=(4,),eventful=True,feature=torch.ones(3),winner=2),dict(position=2,prefix=(4,2),eventful=True,feature=torch.ones(3),winner=9)]
    assert recovery_labels(rows,2,9,3)==([0,1,2],[2,2,9],[1,2])
    rows[1]["prefix"]=(2,)
    with pytest.raises(ValueError):recovery_labels(rows,2,9)
