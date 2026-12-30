"""Independent receipt-only full-vocabulary joint-credit arithmetic audit."""
from __future__ import annotations
import base64,zlib,hashlib,struct,math

def need(ok,msg):
    if not ok:raise ValueError(msg)

def rows(raw,field,n):
    need(raw['shape']==[2,n] and raw['dtype']=='float32-le-zlib-base64','raw joint shape/dtype')
    c=base64.b64decode(raw[field],validate=True)
    stream=zlib.decompressobj()
    data=stream.decompress(c,8*n+1)
    need(len(data)==8*n and stream.eof and not stream.unused_data and not stream.unconsumed_tail,'joint raw byte extent')
    return [data[:4*n],data[4*n:]]

def sha32(raw,n):
    need(len(raw)==4*n,'raw score extent')
    d=hashlib.sha256(raw).digest();p=str(('torch.float32',(n,))).encode()+b'\0'+d
    return hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(p))+p).hexdigest()

def min_norm(gaps,support,M,target):
    # Independent reference, direct Python full-vocabulary constraints.
    b=[max(0.,(M-a)/support[0],(M-c)/support[1])if j!=target else 0.
       for j,(a,c) in enumerate(zip(*gaps))]
    u=sorted((q for q in b if q>0),reverse=True)
    z=0.;running=0.
    for k,q in enumerate(u,1):
        next_sum=running+q;candidate=next_sum/(k+1)
        if q<=candidate:break
        running=next_sum;z=candidate
    return math.sqrt(z*z+math.fsum(max(0.,q-z)**2 for q in b))

def verify_joint(local,witness,*,vocab=50257):
    c=local['certificate'];need(c['joint_content'],'joint content certificate missing')
    if c.get('excluded'):
        need('joint_raw'not in local and local['applied_norm']==0. and c.get('joint_refusal'),'unexplained excluded joint write')
        return dict(admitted=False,reason=c['joint_refusal'])
    raw=local['joint_raw'];pre_raw=rows(raw,'pre',vocab);post_raw=rows(raw,'post',vocab)
    need(sha32(pre_raw[0],vocab)==local['pre_score_sha'] and sha32(post_raw[0],vocab)==local['post_score_sha'],'actual teacher score digest mismatch')
    need(sha32(pre_raw[1],vocab)==witness['score_sha']==c['joint_live_score_sha']==c['joint_witness_score_sha'] and sha32(post_raw[1],vocab)==c['joint_live_post_sha'],'current same-context score digest mismatch')
    pre=[struct.unpack('<%df'%vocab,b)for b in pre_raw];post=[struct.unpack('<%df'%vocab,b)for b in post_raw]
    need(all(math.isfinite(a)for row in pre+post for a in row),'nonfinite raw score')
    y=local['target_col'];need(type(y)is int and 0<=y<vocab,'target column')
    gaps=[[s[y]-v if j!=y else math.inf for j,v in enumerate(s)]for s in pre]
    before=[min(row)for row in gaps]
    after=[min(s[y]-v for j,v in enumerate(s)if j!=y)for s in post]
    p=c['joint_support'];need(len(p)==2 and p[0]==c['effective_norm']and p[1]==c['balanced_live_support']and min(p)>0,'joint positive support')
    for actual,recorded in zip(before,c['pre_margins']):need(abs(actual-recorded)<=1e-10,'joint pre-margin mismatch')
    need(abs(before[0]-local['pre_margin'])<=1e-10 and abs(before[1]-c['joint_live_pre_margin'])<=1e-10,'joint native pre margin')
    need(abs(after[0]-local['post_margin'])<=1e-10 and abs(after[1]-c['joint_live_post_margin'])<=1e-10,'joint native post margin')
    h=[0.]*vocab;seen=set()
    for j,z in raw['coefficients']:
        need(type(j)is int and 0<=j<vocab and j not in seen and math.isfinite(z) and z!=0.,'invalid sparse coefficient')
        need((j==y and z>0)or(j!=y and z<0),'coefficient sign')
        h[j]=z;seen.add(j)
    budget=c['stock_budget'];hn=math.sqrt(math.fsum(z*z for z in h));need(hn<=budget+1e-10 and local['applied_norm']<=budget+2e-6,'joint norm budget')
    need(abs(hn-c['requested_norm'])<=1e-10,'joint requested norm')
    lo,hi=c['margin_lower'],c['margin_upper'];need(lo<=hi<=.1+1e-12,'joint feasible interval')
    need(min_norm(gaps,p,lo,y)<=budget+1e-9,'independent lower bound infeasible')
    if hi>lo and budget>0:need(min_norm(gaps,p,hi,y)>=budget-1e-8,'independent upper bound not saturated')
    predicted=[min(s[y]+p[k]*h[y]-v-p[k]*h[j]for j,v in enumerate(s)if j!=y)for k,s in enumerate(pre)]
    need(all(abs(a-b)<=1e-9 for a,b in zip(predicted,c['predicted_margins'])),'joint predicted margin mismatch')
    if c.get('rounded_rejected'):
        need(pre_raw==post_raw and local['applied_norm']==0.,'joint rejected update changed scores')
        err=0.
    else:
        err=max(abs(post[k][j]-(pre[k][j]+p[k]*h[j]))for k in range(2)for j in range(vocab))
        need(err<=4e-6 and all(a>=b-4e-6 for a,b in zip(after,before)),'actual rounded joint score discrepancy')
    return dict(admitted=True,teacher_pre=before[0],live_pre=before[1],teacher_post=after[0],live_post=after[1],max_rounding_error=err,margin_lower=lo,margin_upper=hi,budget=budget,applied_norm=local['applied_norm'])
