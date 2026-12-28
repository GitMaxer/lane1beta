import torch
import pytest
import hashlib
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.teacher_refresh_policy import TeacherRefreshPolicy

def test_independent_observed_source_drift_and_label_inventory():
    def c(key,features,y,coord="a"*64):
        x=torch.tensor(features,dtype=torch.float32)
        return TrainingCapture(key,"family","old_train",hashlib.sha256(key.encode()).hexdigest(),(0,1,2),coord,x,torch.tensor(y),len(x),len(x),0)
    a=c("a",[[1,0],[0,1]],[1,2]);b=c("b",[[1.01,0],[0,1]],[1,2]);d=c("d",[[1,1],[0,1]],[1,2])
    p=TeacherRefreshPolicy(.25)
    assert not p.assess(a,b)["refresh"]
    assert p.assess(a,d)["refresh"]
    assert p.assess(a,c("e",[[1,0]],[1]),expected_targets=(1,2))["refresh"]
    with pytest.raises(ValueError):p.assess(a,c("e",[[1,0]],[1]))
    with pytest.raises(ValueError):p.assess(a,c("g",[[1,0],[0,1]],[2,1]),expected_targets=(1,2))
    with pytest.raises(ValueError):p.assess(a,a)
    with pytest.raises(ValueError):p.assess(a,c("f",[[1,0],[0,1]],[1,2],"b"*64))

def test_fixed_budget_selects_actual_drift_without_label_score():
    from ziwago.research.teacher_refresh_policy import select_budget
    rows={"b":{"refresh":True,"relative":.6},"a":{"refresh":True,"relative":.6},"c":{"refresh":False,"relative":.1}}
    assert select_budget(rows,1)==("a",)
    assert select_budget(rows,2)==("a","b")
    assert select_budget(rows,0)==()
