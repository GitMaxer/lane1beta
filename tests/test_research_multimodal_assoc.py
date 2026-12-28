import torch,pytest
from ziwago.research.multimodal_assoc import AssociativeBank,key
def test_conflicting_binary_key_and_distinct_multimodal():
    binary=torch.tensor([1.,-1.]);a=torch.tensor([1.,0.]);b=torch.tensor([0.,1.])
    x=torch.stack([key(binary,a,a,a,a,"multimodal"),key(binary,b,b,b,b,"multimodal")]);y=torch.tensor([[1.,-1.],[-1.,1.]])
    bank=AssociativeBank(x,y)
    for i in range(2):
        for method in ("nearest","ridge","soft20"):
            r=bank.predict(x[i],method);assert r["identity"]==i and torch.equal(r["pred"],y[i]>0) and r["accepted"]
    with pytest.raises(ValueError):bank.predict(torch.ones(3),"ridge")
