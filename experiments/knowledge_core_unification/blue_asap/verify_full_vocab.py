"""Verify native paired receipts and summarize; no additional physical execution."""
import argparse,json,statistics
from pathlib import Path

def verify(data):
    arms=data['arms'];names=('stop','reread','ca3_second_wave','matched_sham')
    assert tuple(arms)==names and data['registered_vocab']==50257
    grouped={}; result={}; physical=0
    for name in names:
        a=arms[name];e=a['eval'];rows=e['rows'];w=a['native_windows']; assert a['rollback'] and e['observed_rollout_receipts_verified'] and e['registered_vocab_count']==50257
        assert sum(r['physical_ticks'] for r in rows)==e['physical_ticks'];physical+=e['physical_ticks']
        at=0;g={}
        for r in rows:
            count=r['decision_count'];seg=w[at:at+count];at+=count
            assert len(seg)==count>0
            for f in seg:
                assert f['vocab_count']==50257 and len(f['full_score_sha'])==64
                first=f['first_ticks']; assert first==list(range(first[0],first[-1]+1))
                if name!='stop':
                    second=f['second_ticks'];assert second==list(range(first[-1]+1,second[-1]+1)) and len(first)==len(second)==4
            g[r['case_id']]=seg
        assert at==len(w);grouped[name]=g
        summary=dict(n=len(rows),exact=e['completed_correct'],eos=e['learned_eos'],empty=e['empty'],ticks=e['physical_ticks'],windows=len(w),first_event=sum(f['first_event'] for f in w),known_exact=sum(r['completed_correct'] for r in rows if r['family_id']=='known_combo_new_form'),novel_exact=sum(r['completed_correct'] for r in rows if r['family_id']=='new_combo'),first_ns_median=statistics.median(f['first_ns'] for f in w),first_spikes=sum(f['first_spikes'] for f in w))
        if name!='stop':summary.update(second_ns_median=statistics.median(f['second_ns'] for f in w),second_spikes=sum(f['second_spikes'] for f in w),mean_second_atp_delta=statistics.mean(f['second_chem']['atp_mean']-f['first_chem']['atp_mean'] for f in w))
        result[name]=summary
    assert data['physical_ticks']==data['train_ticks']+physical
    matches=0;distinct=0;sham_matches=0
    for case in grouped['stop']:
        a=[grouped[n][case][0] for n in names]
        for row in a[1:]:
            for k in ('first_input','first_frames','first_ticks','first_chem','before_chem','first_spikes','candidate'):
                assert row[k]==a[0][k],(case,k)
        matches+=1;distinct+=len({x['full_score_sha'] for x in a})==4
        x,y=a[2:];assert abs(x['second_norm']-y['second_norm'])<=1e-5 and abs(x['second_cosine']-y['second_cosine'])<=1e-5
        sham_matches+=1
    return dict(seed=data['seed'],registered_vocab=50257,train_ticks=data['train_ticks'],physical_ticks=data['physical_ticks'],paired_first_windows=matches,matched_sham=sham_matches,all_four_score_hashes_distinct=distinct,arms=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args();print(json.dumps([verify(json.loads(x.read_text())) for x in a.paths],indent=2))
