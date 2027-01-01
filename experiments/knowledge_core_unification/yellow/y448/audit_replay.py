"""Independent actual partial replay audit; no inferred original host ticks."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
if __package__:
 from .audit import check_frame
else:
 from audit import check_frame

def main():
 p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();orig=json.loads(a.original.read_text());x=json.loads(a.replay.read_text());r=x['result']
 if (x['baseline'],x['baseline_rng'],x['pool'])!=(orig['baseline'],orig['baseline_rng'],orig['current_pool']) or x['warmup_ticks']!=32 or x['anchor_ticks']!=8:raise ValueError('replay checkpoint mismatch')
 arm=next(z for z in next(p for p in orig['pairs'] if p['source_index']==x['source_index'])['runs'] if z['mode']=='sham')
 if arm['status']!=r['status'] or arm['reason']!=r['reason'] or len(arm['adjustments'])!=len(r['adjustments']):raise ValueError('failed arm did not reproduce')
 f=r['adjustments'][-1];delta=unpack(f['requested_delta']);current=unpack(f['actual_input']);_,v=allocate(current,delta)
 if v['status']!=f['status'] or v['status']!='unmatched':raise ValueError('independent exact ULP refusal mismatch')
 frames=r['partial_frames'];ticks=[f['tick'] for f in frames]
 if ticks!=list(range(33,33+len(frames))) or len(frames)!=r['completed_physical_ticks'] or f['clock']!=[33+len(frames),33+len(frames)]:raise ValueError('actual partial clock gap')
 responses=[check_frame(f)[:2] for f in frames]
 a.out.write_text(json.dumps(dict(seed=x['seed'],source_index=x['source_index'],raw_sha=sha256(a.replay.read_bytes()).hexdigest(),original_sha=sha256(a.original.read_bytes()).hexdigest(),baseline=x['baseline'],same_checkpoint=True,independent_solver_status=v['status'],completed_frame_ticks=ticks,refusal_clock=f['clock'],actual_responses=responses,separate_verified_ticks=40+len(frames),scope='separate repeated checkpoint; original missing partial ticks remain unobserved'),indent=2)+'\n')
if __name__=='__main__':main()
