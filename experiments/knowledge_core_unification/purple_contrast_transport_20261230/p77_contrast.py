"""Read-only full-vocabulary opponent-contrast diagnostic for the 8 exact P77 pairs.
Targets are evaluator labels in archived observations, never a free-route input.
"""
import argparse, base64, gzip, hashlib, itertools, json
from pathlib import Path
import numpy as np
RAW='db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f'
def require(ok, msg):
    if not ok: raise ValueError(msg)

def obs(x):
    r=x['ranks'][0]
    b=base64.b64decode(r['score_f32_b64'],validate=True)
    require(hashlib.sha256(b).hexdigest()==r['score_f32_sha256'],'exact full score hash')
    s=np.frombuffer(b,dtype='<f4').astype(np.float64)
    require(s.size==50257 and np.isfinite(s).all() and int(s.argmax())==r['winner'] and r['eventful'],'actual eventful full-vocab winner')
    return s

def run(raw, p77):
    d=hashlib.sha256(); rows={}
    with gzip.open(raw,'rb') as f:
        for line in f:
            d.update(line); x=json.loads(line)
            if x.get('stage')=='panel' and x.get('tag')=='ordinary':
                require(x['key'] not in rows,'duplicate panel');rows[x['key']]=x
    require(d.hexdigest()==RAW and len(rows)==22,'exact archive, 22 ordinary panels')
    source=json.loads(Path(p77).read_text());require(source['raw_sha']==RAW and len(source['pairs'])==8,'P77 exact archive and pair denominator'); content=source['training_content_ids'];require(len(content)==4 and len(set(content))==4,'four historical training content IDs')
    output=[]
    for p in source['pairs']:
        a,b=(rows[k] for k in p['keys']);s,t=obs(a),obs(b); A,B=a['expected'][0],b['expected'][0]
        require(A!=B and int(s.argmax())==int(t.argmax()) and p['same_row'] and p['same_selected_sha'] and p['read_distinct'] and p['score_distinct'],'actual P77 pair conditions')
        m1=float(s[A]-s[B]);m2=float(t[A]-t[B]); pairdelta=m1-m2
        v=s-t;centered=v-v.mean(); n=float(np.linalg.norm(centered)); contrast=abs(pairdelta)/np.sqrt(2)
        require(n>0,'nonzero centered full score delta');share=contrast**2/(n**2)
        sa=s.copy();ta=t.copy();sa[A]=-np.inf;ta[B]=-np.inf
        require(A in content and B in content,'both evaluator content IDs in historical source-only training inventory')
        pair_rank=1+sum(abs(float(v[i]-v[j]))>abs(pairdelta) for i,j in itertools.combinations(content,2))
        midpoint=(m1+m2)/2;halfmod=pairdelta/2;cross_slack=halfmod-abs(midpoint)
        require(abs(cross_slack-min(m1,-m2))<1e-12,'two-rival crossing identity')
        output.append({'keys':p['keys'],'target_A':A,'target_B':B,'winner':int(s.argmax()),'pair_margin_A':m1,'pair_margin_B':m2,'proper_target_crossing':m1>0 and m2<0,'margin_change_in_desired_direction':pairdelta>0,'delta_pair_margin':pairdelta,'pair_midpoint_bias':midpoint,'pair_half_modulation':halfmod,'crossing_slack_min_signed_margin':cross_slack,'absolute_pair_contrast_rank_among_six_historical_content_pairs':pair_rank,'centered_full_score_delta_l2':n,'pair_contrast_share_of_centered_delta_energy':float(share),'actual_global_margin_A':float(s[A]-sa.max()),'actual_global_margin_B':float(t[B]-ta.max()),'global_correct_both':bool(int(s.argmax())==A and int(t.argmax())==B),'first_score_hashes':[a['ranks'][0]['score_f32_sha256'],b['ranks'][0]['score_f32_sha256']]})
    return {'scope':'Read-only contrast audit of 8 actual P77 matched context pairs (ordinary P60 final archive), fixed evaluator targets. Not W-space inference, no live grant/semantic learning/candidate. Centered score energy not physical read energy. Full-vocab scores independently SHA validated. Pair sign and global winner both required for exact acquisition. Same owner/group repeated, no independent samples.','raw_sha':d.hexdigest(),'rows':output,'proper_pair_crossings':sum(x['proper_target_crossing']for x in output),'positive_pair_margin_change':sum(x['margin_change_in_desired_direction']for x in output),'median_pair_contrast_share_of_centered_delta_energy':float(np.median([x['pair_contrast_share_of_centered_delta_energy']for x in output])),'uniform_random_coordinate_pair_expected_energy_share':1/50256,'matched_content_pair_ranks':[x['absolute_pair_contrast_rank_among_six_historical_content_pairs']for x in output],'note':'Small absolute energy share across 50,257 outputs can still be enriched vs random coordinate pairs; no genuine W nullspace measured. Crossing slack = half modulation - absolute midpoint bias = min(mA,-mB).'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('p77',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.raw,a.p77),indent=2)+'\n')
