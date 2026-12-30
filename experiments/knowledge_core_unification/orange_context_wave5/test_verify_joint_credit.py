import base64,zlib,struct,copy,unittest,math
from verify_joint_credit import verify_joint,sha32,min_norm
def encode(rows):
    return base64.b64encode(zlib.compress(b''.join(struct.pack('<%df'%len(r),*r)for r in rows))).decode()
def score_sha(row):return sha32(struct.pack('<%df'%len(row),*row),len(row))
def fixture():
    # Exactly representable score data; target 0, two physical rows, one rival.
    pre=[[0.,.25],[0.,.5]];post=[[.125,.125],[.0625,.4375]]
    h=.125;budget=math.sqrt(2)*h
    c=dict(joint_content=True,joint_support=[1.,.5],effective_norm=1.,balanced_live_support=.5,
        joint_live_score_sha=score_sha(pre[1]),joint_witness_score_sha=score_sha(pre[1]),
        joint_live_post_sha=score_sha(post[1]),pre_margins=[-.25,-.5],predicted_margins=[0.,-.375],
        joint_live_pre_margin=-.5,joint_live_post_margin=-.375,stock_budget=budget,requested_norm=budget,
        margin_lower=-.375,margin_upper=-.375,rounded_rejected=False)
    local=dict(certificate=c,joint_raw=dict(shape=[2,2],dtype='float32-le-zlib-base64',pre=encode(pre),post=encode(post),coefficients=[[0,h],[1,-h]]),
        pre_score_sha=score_sha(pre[0]),post_score_sha=score_sha(post[0]),pre_margin=-.25,post_margin=0.,target_col=0,applied_norm=budget)
    return local,{'score_sha':score_sha(pre[1])}
class TestIndependentJoint(unittest.TestCase):
 def test_valid(self):
    x,w=fixture();r=verify_joint(x,w,vocab=2);self.assertEqual(r['live_post'],-.375);self.assertEqual(r['max_rounding_error'],0.)
 def test_wrong_score(self):
    x,w=fixture();w['score_sha']='foreign'
    with self.assertRaisesRegex(ValueError,'score digest mismatch'):verify_joint(x,w,vocab=2)
 def test_malformed_extent(self):
    x,w=fixture();x['joint_raw']['pre']=encode([[0.,.25,1.],[0.,.5,1.]])
    with self.assertRaisesRegex(ValueError,'byte extent'):verify_joint(x,w,vocab=2)
 def test_duplicate_coeff(self):
    x,w=fixture();x['joint_raw']['coefficients'].append([0,.125])
    with self.assertRaisesRegex(ValueError,'invalid sparse coefficient'):verify_joint(x,w,vocab=2)
 def test_wrong_margin(self):
    x,w=fixture();x['certificate']['predicted_margins'][0]=.01
    with self.assertRaisesRegex(ValueError,'predicted margin'):verify_joint(x,w,vocab=2)
 def test_exclusion(self):
    r=verify_joint({'certificate':{'joint_content':True,'excluded':True,'joint_refusal':'unavailable'},'applied_norm':0.},None,vocab=2)
    self.assertFalse(r['admitted'])
 def test_min_norm(self):
    self.assertAlmostEqual(min_norm([[math.inf,-.25],[math.inf,-.5]],[1.,.5],-.375,0),math.sqrt(2)*.125)
if __name__=='__main__':unittest.main()
