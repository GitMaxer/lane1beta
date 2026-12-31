from .journal import WaveJournal
import pytest
import torch
def test_exact_local_generations(tmp_path):
 p=tmp_path/'journal';j=WaveJournal(p,dict(seed=1));assert j.load(torch) is None;j.save(1,dict(v=torch.arange(3)),torch);n,val=j.load(torch);assert n==1 and torch.equal(val['v'],torch.arange(3));old=p.parent/j.manifest()['filename'];assert old.exists()
 with pytest.raises(ValueError):j.save(3,{},torch)
 with pytest.raises(ValueError):WaveJournal(p,dict(seed=2)).load(torch)
 assert old.exists();j.save(2,dict(v=torch.arange(4)),torch);assert not old.exists();n,val=j.load(torch);assert n==2 and val['v'].numel()==4
 f=p.parent/j.manifest()['filename'];f.write_bytes(f.read_bytes()+b'x')
 with pytest.raises(ValueError):j.load(torch)
 assert f.exists()
