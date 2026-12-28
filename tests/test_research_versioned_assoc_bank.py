import torch,pytest
from ziwago.research.versioned_assoc_bank import VersionedBank
def test_bound_replace_not_append():
    b=VersionedBank();k=torch.tensor([1.,0.]);v=torch.tensor([1.,-1.]);w=-v
    h=b.write(0,k,v,source_receipt="1"*64);before=b.sha256()
    with pytest.raises(ValueError):b.write(0,k,w,source_receipt="2"*64,expected_original="bad")
    assert b.sha256()==before
    b.write(0,k,w,source_receipt="2"*64,expected_original=h)
    assert len(b.records)==1 and torch.equal(b.fit().predict(k,"nearest")["pred"],w>0)
    with pytest.raises(ValueError):b.write(0,k,v,source_receipt="1"*64,expected_original=h)
