import copy,unittest
from chronology import check,compare
SHA='a'*64
def fixture(mode='assignment_swap'):
    a=[dict(key=f'train-{i}',split='train',prompt_ids=[1,2,3])for i in range(32)]
    b=[dict(key=f'held-{i}',split='heldout',prompt_ids=[1,2,3])for i in range(16)]
    n=[dict(key=f'negative-{i}',split='negative',prompt_ids=[1,2,3])for i in range(3)]
    def g(c,phase):
        asg='swapped' if phase=='train' and mode=='assignment_swap' else 'true';phase=phase if mode=='assignment_swap' else 'fixed'
        return dict(stage='scoped_cleanup',source=c['key'],actual_q_sha=SHA,geometry=dict(assignment=asg,phase=phase,binding='event_geometry' if mode=='assignment_swap' else mode,mixed_q=SHA,context_ids=[2,3],source_ids=[1,2,3]))
    yield dict(stage='start',mode=mode,seed=3191,cases=a+b+n)
    for c in b:yield dict(stage='panel',tag='stock-initial',key=c['key'],scoped=[])
    yield dict(stage='initial_anchor')
    for w in range(1,4):
        yield dict(stage='wave_begin',wave=w)
        for c in a:yield g(c,'train')
        yield dict(stage='training',wave=w,lessons=[c['key']for c in a],physical_ticks=320)
    for c in a+b:yield dict(stage='panel',tag='post-A',key=c['key'],scoped=[g(c,'eval')])
    for c in n:yield dict(stage='panel',tag='negative',key=c['key'],scoped=[])
    yield dict(stage='panel',tag='context-revoked',key=b[0]['key'],scoped=[])
    yield dict(stage='terminal',status='COMPLETE',mode=mode,seed=3191,clock=960)
class Test(unittest.TestCase):
    def test_clean_all(self):
        for m in ('scope_only','event_geometry','assignment_swap'):self.assertTrue(check(fixture(m),m)['all_known_post_geometry'])
    def test_wrong_phase_train(self):
        r=list(fixture());x=next(x for x in r if x['stage']=='scoped_cleanup');x['geometry'].update(phase='eval',assignment='true')
        with self.assertRaisesRegex(ValueError,'match independently'):check(r,'assignment_swap')
    def test_wrong_phase_post(self):
        r=list(fixture());x=next(x for x in r if x['stage']=='panel' and x['tag']=='post-A');x['scoped'][0]['geometry'].update(phase='train',assignment='swapped')
        with self.assertRaisesRegex(ValueError,'match independently'):check(r,'assignment_swap')
    def test_cross_source(self):
        r=list(fixture());x=next(x for x in r if x['stage']=='panel' and x['tag']=='post-A');x['scoped'][0]['source']='train-1'
        with self.assertRaises(ValueError):check(r,'assignment_swap')
    def test_drop_source(self):
        r=list(fixture());i=next(i for i,x in enumerate(r)if x['stage']=='scoped_cleanup');r.pop(i)
        with self.assertRaisesRegex(ValueError,'every completed teaching'):check(r,'assignment_swap')
    def test_unqualified_and_span(self):
        r=list(fixture());x=next(x for x in r if x['stage']=='scoped_cleanup');x['geometry']['context_ids']=[1,3]
        with self.assertRaisesRegex(ValueError,'ordered actual'):check(r,'assignment_swap')
        r=list(fixture());x=next(x for x in r if x['stage']=='panel' and x['tag']=='context-revoked');g=copy.deepcopy(next(x for x in r if x['stage']=='panel' and x['tag']=='post-A')['scoped'][0]);g['source']=x['key'];x['scoped']=[g]
        with self.assertRaisesRegex(ValueError,'revoked'):check(r,'assignment_swap')
    def test_compare_science(self):
        ss=('scope_only','event_geometry','assignment_swap')
        ch={m:check(fixture(m),m)for m in ss}
        a={m:dict(status='COMPLETE',anchor=SHA,train_ticks=960,teacher_positions=192,scored_updates=190,eval_ticks=500,results={s:dict(count=n,first_eventful=n,authority=n,unique_trace=n,joint_location_pairs=(7 if m=='event_geometry' else 0))for s,n in [('train',32),('heldout',16)]})for m in ss}
        self.assertEqual(compare(a,ch)['status'],'PANEL_SIGNAL')
        a['assignment_swap']['results']['heldout']['authority']=15;self.assertEqual(compare(a,ch)['status'],'NOT_QUALIFIED')
        a['assignment_swap']['results']['heldout']['authority']=16;a['assignment_swap']['results']['heldout']['joint_location_pairs']=7;self.assertEqual(compare(a,ch)['status'],'NOT_QUALIFIED')
