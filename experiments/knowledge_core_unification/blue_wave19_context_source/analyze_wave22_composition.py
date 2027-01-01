"""Actual two-token free generation: factor1, factor2, continuation and EOS.
Newjoint is withheld joint classes, not merely new wording. No padding or
teacher-forced continuation counted as free expression."""
import argparse,json
from pathlib import Path
def summarize(path):
    x=json.loads(path.read_text());c={r['key']:r for r in x['cases']};out=dict(file=path.name,seed=x['seed'],mode=x['mode'],status=x['status'],ticks=x.get('total_actual_ticks'),baseline_qualified=x.get('baseline_qualified'),training_joint_counts=x['source']['training_joint_counts'],unseen_joint_classes=x['source'].get('unseen_joint_classes'),arms={})
    for arm,a in x['arms'].items():
        i=int(arm[1]);p=a['post'];rows=p['rows'];d={}
        for s in sorted({r['family_id']for r in rows}):
            rr=[r for r in rows if r['family_id']==s];first=second=second_given=0
            for r in rr:
                got=r['observed_output'].strip().split();expected=c[r['case_id']]['expected'][i].split()
                one=bool(got and got[0]==expected[0]);two=bool(len(got)>1 and got[1]==expected[1]);first+=one;second+=two;second_given+=one and two
            d[s]=dict(n=len(rr),first=first,second=second,both=second_given,content_exact=sum(r['content_exact']for r in rr),complete=sum(r['completed_correct']for r in rr),eos=sum(r['learned_eos']for r in rr))
        out['arms'][arm]=dict(exact=p['completed_correct'],eos=p['learned_eos'],n=len(rows),by_split=d)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[summarize(p)for p in a.paths];a.out.write_text(json.dumps(rows,indent=2));print([(x['seed'],x['mode'],x['status'],x['ticks'])for x in rows])
