import json,torch,pytest
from functional_drift import margin_basis,project,summary
def test_actual_pairwise_visible_geometry():
 x=torch.Generator().manual_seed(765);W=torch.randn(11,7,generator=x);B,_=margin_basis(W,[1,2,3],3);d=torch.randn(11,generator=x).double();o=d-project(d,B)
 assert abs(float(o@(W[:,1]-W[:,3]).double()))<1e-8
 assert abs(float(o@(W[:,2]-W[:,3]).double()))<1e-8
 assert abs(float(project(d,B)@o))<1e-8
@pytest.fixture(params=json.load(open('audit.json')))
def a(request):return request.param
def test_actual_receipts(a):
 assert a['contrast_rank']==3
 r=a['rows'];assert len(r)>0
 for x in r:
  assert x['old_competitor']
  assert x['contrast_orthogonal_max']<1e-7
  assert abs(x['margin_delta']-sum(x['block_margin_delta']))<1e-8
  assert abs(x['margin_delta']-x['visible_margin_delta']-x['orthogonal_margin_delta'])<1e-8
  assert len(x['failed_logit_sha'])==len(x['other_logit_sha'])==64
  assert x['owner'] is not None
 if a['seed']==194:
  assert summary(a)['corrected']==8 and summary(a)['regressed']==0
  assert all(r['pos']==1 and r['competitor']==50256 for r in a['rows'] if r['failed_argmax']!=r['target'] and r['other_argmax']==r['target'])
 else:assert summary(a)['corrected']==summary(a)['regressed']==0
def test_totals():
 a=json.load(open('audit.json'));assert sum(len(x['rows']) for x in a)==79
 assert json.loads(json.dumps([summary(x) for x in a]))==json.load(open('summary.json'))
