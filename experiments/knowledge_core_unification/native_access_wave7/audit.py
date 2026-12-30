"""Independent aggregate of our actual native access pilot event/score receipts."""
import argparse,json,hashlib,collections
from pathlib import Path
MODES=('stock','always4','early4'); QUALIFIED=('QUALIFIED','OBSERVED')
def require(v,m):
    if not v:raise ValueError(m)
def first(v):return next((i+1 for i,z in enumerate(v)if z['active_spikes']>0),None)
def first_final(v):return next((i+1 for i,z in enumerate(v)if z['final_zonal']>0),None)
def key(x):return x['key']
def compare(x,y):return all(x[k]==y[k]for k in ('key','actual','ranks','scoped','clock','owner','exact'))
def gate(ledger,policy):
    require(len(ledger)==4 and [x['tick']for x in ledger]==list(range(ledger[0]['before']+1,ledger[0]['before']+5)),'complete actual fixed physical ticks')
    revoked=False;prior=0
    for z in ledger:
        require(type(z['before'])is int and z['tick']==z['before']+1 and type(z['active_spikes'])is int and z['active_spikes']>=0 and type(z['final_zonal'])is int and z['final_zonal']>=0,'typed actual frame')
        if (z['fact'],z['edge'])!=QUALIFIED:revoked=True
        expected=4 if policy!='stock'and not revoked and(policy=='always4'or prior==0)else 20
        require(z['cap']==expected,'actual cap decision not exact source/current/first-spike law');prior+=z['active_spikes']
    return dict(first_cortical=first(ledger),first_final=first_final(ledger),cap4=sum(z['cap']==4 for z in ledger),spikes=sum(z['active_spikes']for z in ledger),final=sum(z['final_zonal']for z in ledger),qualified_first=(ledger[0]['fact'],ledger[0]['edge'])==QUALIFIED)
def panel(record):
    p=record['policy'];rows=record['rows'];ls=record['ledger'];require(len(rows)==len(ls)and len({key(x)for x in rows})==len(rows),'unique panel cases')
    out={};agg=collections.Counter();agg['cases']=len(rows)
    for r,l in zip(rows,ls):
        require(len(l)==len(r['ranks'])and r['owner']==record['owner'],'same owner/position ledger')
        windows=[]
        for rank,window in zip(r['ranks'],l):
            require(rank['full_vocabulary_count']==50257 and len(rank['score_f32_sha256'])==64,'actual full vocabulary score receipt')
            z=gate(window['ticks'],p);windows.append(z);agg['positions']+=1;agg['eventful_positions']+=int(rank['eventful']);agg['cap4']+=z['cap4'];agg['spikes']+=z['spikes'];agg['final_zonal']+=z['final'];agg['qualified_positions']+=int(z['qualified_first'])
        agg['first_eventful']+=int(bool(r['ranks'])and r['ranks'][0]['eventful']);agg['exact']+=int(r['exact']is True);agg['learned_eos']+=int(r['actual']['learned_eos']);agg['whole_ticks']+=r['clock'];agg['unsupported']+=int(r['split']=='negative');agg['unsupported_nonempty']+=int(r['split']=='negative'and bool(r['actual']['observed_output']));out[key(r)]=(r,windows)
    return out,dict(agg)
def audit(path):
    raw=Path(path).read_bytes();rows=[json.loads(s)for s in raw.splitlines()if s.strip()];stages=collections.Counter(x['stage']for x in rows)
    result=dict(source_sha256=hashlib.sha256(raw).hexdigest(),stages=dict(stages),terminal=next((x for x in rows if x['stage']in ('terminal','abort')),None))
    if stages['terminal']!=1:return result
    prs={x['policy']:x for x in rows if x['stage']=='panel'};require(set(prs)==set(MODES),'full matched three-arm panel');panels={};summ={}
    for m in MODES:panels[m],summ[m]=panel(prs[m])
    require(all(set(panels[m])==set(panels['stock'])for m in MODES),'exact fixed matched panel inventory')
    a=panels['always4'];e=panels['early4'];s=panels['stock'];pairs=[];pair_counts=collections.Counter()
    for k in s:
        xx,xw=a[k];yy,yw=e[k];zz,zw=s[k];require(xx['owner']==yy['owner']==zz['owner'],'same read-only owner')
        p=dict(key=k,split=xx['split'],always_exact=xx['exact'],early_exact=yy['exact'],stock_exact=zz['exact'],always_ids=xx['actual']['decision_ids'],early_ids=yy['actual']['decision_ids'],stock_ids=zz['actual']['decision_ids'],always_first=xw[0]if xw else None,early_first=yw[0]if yw else None,stock_first=zw[0]if zw else None)
        pair_counts['same_native_decisions']+=int(p['always_ids']==p['early_ids']);pair_counts['same_exact']+=int(xx['exact']==yy['exact']);pair_counts['early_vs_always_exact_gain']+=int(yy['exact']is True and xx['exact']is not True);pair_counts['early_vs_always_exact_loss']+=int(xx['exact']is True and yy['exact']is not True)
        if xw and yw:
            pair_counts['same_initial_cortical_event_tick']+=int(xw[0]['first_cortical']==yw[0]['first_cortical']);pair_counts['same_initial_final_event_tick']+=int(xw[0]['first_final']==yw[0]['first_final'])
            if xw[0]['qualified_first'] and yw[0]['qualified_first']:
                pair_counts['qualified_first_pair']+=1;pair_counts['qualified_same_first_cortical']+=int(xw[0]['first_cortical']==yw[0]['first_cortical']);pair_counts['qualified_same_first_final']+=int(xw[0]['first_final']==yw[0]['first_final']);pair_counts['qualified_first_score_equal']+=int(xx['ranks'][0]['score_f32_sha256']==yy['ranks'][0]['score_f32_sha256'])
        if xx['split']=='negative':require(compare(zz,xx)and compare(zz,yy)and all(z['cap4']==0 for z in xw+yw),'all unsupported complete native receipt parity')
        pairs.append(p)
    for stage in ('revoked_input','revoked_fact'):
        q=next(x for x in rows if x['stage']==stage)['panels'];s0=q['stock'][0][0]
        for m in MODES:
            d,l=q[m];require(len(d)==len(l)==1 and compare(s0,d[0]),'exact revoked stock receipt')
            for win in l[0]:require(gate(win['ticks'],m)['cap4']==0,'revoked cap strictly off')
    tm=result['terminal'];require(tm['status']=='MECHANICAL_COMPLETE_AUDIT_PENDING'and tm['release']is False,'terminal experimental status');result.update(panels=summ,paired=dict(pair_counts),cases=pairs,status='MECHANICAL_AUDIT_PASS_NO_RELEASE')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.raw),indent=2,allow_nan=False))
