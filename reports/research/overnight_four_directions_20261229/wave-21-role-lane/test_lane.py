import pytest,torch
from source_lane import bind_slots,combine,unit,Lane

def vs():
 g=torch.Generator().manual_seed(307);return [torch.randn(64,generator=g) for _ in range(3)]

def test_nested_role_binding_direction_and_bag_control():
 r,a,p=vs();x=bind_slots([r,a,p]);y=bind_slots([r,p,a]);assert torch.equal(x,bind_slots([r,a,p])) and not torch.equal(x,y)
 assert torch.equal(y,bind_slots([r,a,p],'factor_reverse'))
 assert torch.allclose(bind_slots([r,a,p],'bag'),bind_slots([r,p,a],'bag'),atol=1e-7)
 assert abs(float(x.norm())-1)<1e-6

@pytest.mark.parametrize('bad',[torch.zeros(64),torch.zeros(32),torch.full((64,),float('nan'))])
def test_invalid_cue_fail_closed(bad):
 with pytest.raises(ValueError):unit(bad)

@pytest.mark.parametrize('gain',[0,.25,.5,1.])
def test_explicit_mixture_and_exact_off(gain):
 r,a,p=vs();native=torch.nn.functional.normalize(r+a,dim=0);assert torch.equal(combine(r,a,None,gain),native)
 assert torch.equal(combine(r,a,p,0),native)
 actual=combine(r,a,p,gain);expected=torch.nn.functional.normalize(r+a+gain*unit(p),p=2,dim=0) if gain else native
 assert torch.equal(actual,expected)

@pytest.mark.parametrize('gain',[-.1,1.1,float('nan')])
def test_bad_gain(gain):
 r,a,p=vs()
 with pytest.raises(ValueError):combine(r,a,p,gain)

class NoWitness:
 def key(self,*args):return None
 def resolve_frame(self,*args):raise AssertionError('no source frame without independent observation')

def test_gap_and_unconditional_stop_lane():
 l=Lane(None,'factor');l.observe(NoWitness(),'arbitrary',[],1);assert l.ready and l.cue is None and l.reason=='missing_or_gap'
 l.observe(NoWitness(),'arbitrary',[],1,True);assert l.cue is None and l.reason=='unconditional'
 l.reset();assert not l.ready and l.cue is None
