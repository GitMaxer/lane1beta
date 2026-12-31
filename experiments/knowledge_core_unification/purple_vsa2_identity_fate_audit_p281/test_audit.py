from .audit import fate,summarize

def r(ids,target,eos,finish,correct,source):return dict(free_ids=ids,target=target,free_eos=eos,finish=finish,free_correct=correct,source=source,teacher=dict(event=True,target_rank=2))
def test_output_collapse_and_fates():
 rows=[r([], [1],False,'no_mesh_event',False,'a'),r([], [1],True,'learned_eos',False,'b'),r([1],[1],True,'learned_eos',True,'c'),r([1],[2],True,'learned_eos',False,'d'),r([2],[2],False,'max_tokens',False,'e')]
 s=summarize(rows);assert s['fates']=={'correct_content_no_eos':1,'eventless_onset':1,'exact_naturally_terminated':1,'premature_eos':1,'wrong_identity':1};assert s['distinct_correct']==1 and abs(s['dominance']-2/3)<1e-12 and s['teacher_eventful']==5
