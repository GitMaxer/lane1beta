#!/usr/bin/env python3
"""Independent actual acquired-owner conflict-fork audit.

Reconstruct all four actual native CA3 bank fields and true source→row
provenance, reproduce both real global and real subset native cleanup
from captured q/SDR/salience/history on isolated CPU tensors. Verify same
stock-acquired checkpoint, no target/phase routing, actual raw admission,
physical selected cue/writer and conditional actual prior answer retention.
"""
import argparse,ast,collections,hashlib,json,types
from pathlib import Path
import numpy as np
import torch
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from relation_gate import FIELDS
from g12_conflict_only import family,opposed,same_facet,MERGE
from audit_native_v3 import iter_receipts,req,score,unpack
from audit_phase_admission import digest_bank,unit
from audit_g12_full_dose import compact,summary,paired_sources,DOSE_FIELDS


def sha(x):return hashlib.sha256(x).hexdigest()
def as_f32(x):return unpack(x).astype(np.float32)
def row_digest(rows):return sha(json.dumps([sorted(x)for x in rows],sort_keys=True).encode())
def physical_digest(values):
    h=hashlib.sha256()
    for k,v in zip(FIELDS,values):h.update(k.encode());h.update(str(tuple(v.shape)).encode());h.update(v.tobytes())
    return h.hexdigest()
def verified_digest(rows,verified):return sha(json.dumps(dict(rows=row_digest(rows),verified={repr(k):v for k,v in sorted(verified.items(),key=lambda z:repr(z[0]))}),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def canonical_native(r):return sha(json.dumps({k:([{x:y for x,y in a.items()if x!='caller'}for a in v]if k=='events' else v)for k,v in r.items()if k in('actual','ranks','receipts','events')},sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def tup(x):return tuple(tup(y)for y in x)if isinstance(x,list)else x

class Bank:
    def __init__(self):self.values=[np.empty((0,64),np.float32),np.empty((0,2048),np.float32),np.empty((0,),np.float32),np.ones(2048,np.float32)];self.rows=[];self.verified={}
    def copy(self):x=Bank();x.values=[v.copy()for v in self.values];x.rows=[set(r)for r in self.rows];x.verified={k:dict(v)for k,v in self.verified.items()};return x
    def sha(self):return physical_digest(self.values)
    def psha(self,i):return sha(self.values[0][i].tobytes())
    def state(self):return verified_digest(self.rows,self.verified)
    def update(self,w,r):
        n=r['n_before'];i=r['selected'];new=r['n_after']-n;req(len(self.rows)==n==len(self.values[0])and self.sha()==w['bank_before']and digest_bank(self.values[0])==r['bank_before']and row_digest(self.rows)==w['side_before'],'exact actual full four-field native bank and provenance before write')
        req(new in(0,1)and 0<=i<r['n_after']and w['row']==i and w['new']==bool(new)and w['source']==r['key']and w['query_sha']==r['q']['sha256'],'exact source/native row actual writer')
        vals=[as_f32(r['pole_after']),as_f32(r['sdr_after']),np.float32(r['salience_after'])]
        if new:
            req(i==n,'real append');self.rows.append({w['source_key']});self.values[:3]=[np.concatenate((a,np.asarray(v,dtype=np.float32).reshape((1,)+a.shape[1:])),axis=0)for a,v in zip(self.values[:3],vals)]
        else:
            self.rows[i].add(w['source_key'])
            for k,v in enumerate(vals):self.values[k][i]=v
        # Actual original native SDR usage arithmetic only: use actual
        # supervised writer content IDs, never admission/lookup decisions.
        bits=set()
        for t in r['stimulus_ids']+r['response_content_ids']:bits.update(((t*2654435761)%2048,(t*1597334677+31)%2048,(t*381271489+97)%2048))
        self.values[3][list(bits)]+=.25
        req(self.sha()==w['bank_after']and digest_bank(self.values[0])==r['bank_after']and row_digest(self.rows)==w['side_after'],'exact actual full four-field native bank and true provenance after write')
    def replay(self,indices,inputs,use_captured):
        q=torch.from_numpy(as_f32(inputs['q']).copy());sd=torch.from_numpy(as_f32(inputs['q_sdr2048']).copy())if inputs['q_sdr2048']is not None else None;recent=[torch.from_numpy(as_f32(x).copy())for x in inputs['recent_poles']]
        vals=[self.values[k][indices].copy()for k in range(3)]+[self.values[3].copy()]
        if use_captured:
            for a,k in zip(vals,('poles','sdr','salience','sdr_column_usage')):req(np.array_equal(a,as_f32(inputs[k])),'actual captured local bank fields match exact live reconstruction')
        fake=types.SimpleNamespace(**{k:torch.from_numpy(a)for k,a in zip(FIELDS,vals)});p,inf=ReadoutMath.clean_up_stimulus_in_ca3_attractor(fake,q,q_sdr2048=sd,beta=inputs['beta'],recent_poles=recent)
        idx=int(fake.last_top_pole_idx);out=[]
        for s,v in inf:
            j=[i for i in range(len(indices))if v.data_ptr()==fake.w_ca3_attractors[i].data_ptr()];req(len(j)==1,'native replay local row pointer');out.append(dict(score=float(s),row=indices[j[0]]))
        return (indices[idx]if idx>=0 else-1),p.numpy(),out

def run(path):
    start=None;terminal=None;cases={};banks={};checkpoint=None;frozen_bank=None;relation=collections.defaultdict(list);pending={};preps={};establish=collections.defaultdict(list);writer_correction=collections.defaultdict(list);corrected=collections.defaultdict(list);pending_free={};free_corrections=collections.defaultdict(list);admitted=collections.defaultdict(list);panels=collections.defaultdict(dict);terms={};restored=set();parity={};dose={};train={};writer=collections.defaultdict(list);frames=collections.Counter();records=0;actual_writes=0;local_replays=0;global_replays=0
    for r in iter_receipts(path):
        records+=1;s=r['stage'];a=r.get('arm');w=r.get('wave');k=(a,w)
        if s=='start':start=r;cases={x['key']:x for x in r['cases']};req(len(cases)==72,'frozen source inputs');req(all(not x['response_ids']or x['response_ids'][0]not in x['prompt_ids']and x['response'].encode()not in x['prompt'].encode()for x in cases.values()),'hidden ordinary target absent actual source')
        elif s=='arm_start'and a=='stock_A':banks[a]=Bank();req(r['owner']==start['initial_owner']and r['W']==start['initial_W']and r['clock']==0,'pristine ordinary stock A owner')
        elif s=='acquired_fork_checkpoint':
            checkpoint=r;frozen_bank=banks['stock_A'].copy();req(r['all_acquired_from_ordinary_stock']and frozen_bank.sha()==r['bank_digest']and row_digest(frozen_bank.rows)==r['truth_row_digest']and frozen_bank.state()==r['truth_state_digest']and [sorted(x)for x in frozen_bank.rows]==r['truth_rows']and not frozen_bank.verified,'actual full acquired checkpoint bank and passive true provenance')
        elif s=='fork_arm_start':
            req(checkpoint is not None and r['owner']==checkpoint['owner']and r['W']==checkpoint['W']and r['clock']==checkpoint['clock']and r['truth_sidecar']==checkpoint['truth_row_digest']and r['truth_state']==checkpoint['truth_state_digest']and r['rng_sha']==checkpoint['rng_sha'],'exact actual acquired owner/RNG same checkpoint per fork');banks[a]=frozen_bank.copy()
        elif s=='hmce_begin'and a in banks and w is not None:
            x=cases[r['source']];req(r['train']and x['split']=='train'and r['raw_sha']==x['raw_sha']and r['prompt_ids']==x['prompt_ids'],'actual train source raw/BPE authority');pending[a]=dict(begin=r,admission=None,correction=None,selected=None)
        elif s=='g12_admission':
            req(a in ('precleanup_only','conflict_true','conflict_sham')and w is not None,'no stock acquired A or free raw admission');p=pending[a];b=banks[a];x=p['begin'];req(r['source']==x['source']and r['raw_sha']==x['raw_sha']and p['admission']is None and p['correction']is None and b.sha()==r['actual_bank_digest'],'exact live raw-admission source and full bank');v=as_f32(r['normalized_candidate']);raw=as_f32(r['actual_precleanup']);req(np.max(np.abs(v-unit(raw)))<2e-7 and float(np.max(b.values[0].astype(np.float64)@v))<MERGE and abs(float(np.max(b.values[0].astype(np.float64)@v))-r['all_bank_max'])<2e-6,'actual distinct precleanup qualified all bank');p['admission']=r;admitted[a].append(r)
        elif s=='conflict_corrected':
            req(a in ('conflict_true','conflict_sham')and checkpoint is not None,'no conflict activation in stock A/controls');b=banks[a];k0=ast.literal_eval(r['key']);route=ast.literal_eval(r['route']);f=family(k0);req(f in b.verified,'actual verified prior dual-facet writer evidence');ev=b.verified[f];req(tup(r['live_verified_evidence']['key'])==ev['key']and r['live_verified_evidence']['own_row']==ev['own_row']and r['live_verified_evidence']['own_sha']==ev['own_sha'],'actual live established dual facet certificate');foreign=r['foreign_row'];ix=r['chosen_eligible'];true=r['own_eligible'];req(r['bank_digest']==b.sha()and b.psha(foreign)==r['foreign_pole']['sha256']and any(opposed(k0,ast.literal_eval(x))for x in b.rows[foreign]),'actual same-family competing facet old physical global row')
            v=unit(as_f32(r['q']));req(all(repr(k0)in b.rows[i]and float(np.dot(b.values[0][i],v))>=MERGE-2e-6 and float(np.dot(unit(b.values[0][i]),unit(b.values[0][foreign])))<MERGE for i in true),'actual distinct qualified true local rows')
            req(len(ix)==len(true)and bool(ix),'same-cardinality local route control')
            if r['sham']:req(a=='conflict_sham'and same_facet(k0,route)and family(k0)!=family(route)and all(repr(route)in b.rows[j]and repr(k0)not in b.rows[j]for j in ix),'deterministic source-deranged true provenance, not target authority')
            else:req(a=='conflict_true'and route==k0 and ix==true,'true same-source local eligibility')
            gl,gp,gi=b.replay(list(range(len(b.rows))),r['local_native_inputs'],False);req(gl==foreign and np.array_equal(gp,as_f32(r['foreign_pole']))and gi and gi[0]['score']==r['foreign_score'],'exact actual native GLOBAL cleanup replay');global_replays+=1
            li,lp,lst=b.replay(ix,r['local_native_inputs'],True);req(li==r['chosen_row']and np.array_equal(lp,as_f32(r['actual_local_pole']))and lst==r['local_candidates']and lst[0]['score']==r['local_score']and lst[0]['score']>=.25,'exact actual native LOCAL subset cleanup replay');local_replays+=1
            corrected[a].append(r)
            if w is not None:
                req(r['lesson'] is not None,'actual source scheduled lesson at conflict');p=pending[a];req(p['begin']['source']==r['source']and p['admission']is None and p['correction']is None,'one actual source intervention');p['correction']=r
            else:
                fk=(a,r['source']);req(fk not in pending_free,'one actual corrected free source cue');pending_free[fk]=r
        elif s=='hmce_selected'and a in banks and w is not None:pending[a]['selected']=r
        elif s=='train_query'and a in banks:
            p=pending.pop(a);req(p['selected']['selected_query']['sha256']==r['q']['sha256']and p['begin']['source']==r['key'],'actual native selected source cue')
            chosen=p['admission']['normalized_candidate']['sha256']if p['admission']is not None else p['correction']['chosen_sha']if p['correction']is not None else None
            if p['correction'] is not None:req(p['correction']['lesson']==r['lesson'],'actual corrected source scheduled lesson')
            if chosen:
                e=[x for x in r['events']if x['stage']=='preparation'];f=[x for x in r['events']if x['stage']=='physical'];req(r['q']['sha256']==chosen and len(e)==1 and e[0]['q']['sha256']==chosen and f and f[0]['input']['sha256']==chosen,'actual intervention q in original physical prepare')
            preps[(*k,r['lesson'])]=(p,r)
        elif s=='relation_write'and a in banks:relation[k].append(r)
        elif s=='dual_facet_established':establish[k].append(r)
        elif s=='conflict_writer':writer_correction[k].append(r)
        elif s=='ca3_write'and a in banks:
            p,t=preps.pop((*k,r['lesson']));b=banks[a];rel=relation[k][r['lesson']];req(rel['source_key']==cases[r['key']]['route_key'],'actual true source provenance not sham key');b.update(rel,r);actual_writes+=1
            if p['admission']is not None:req(np.max(np.abs(unpack(r['q'])-unit(unpack(p['admission']['normalized_candidate']))))<2e-7,'real admitted native writer q')
            if p['correction']is not None:
                d=p['correction'];x=next(z for z in reversed(writer_correction[k])if z['source']==r['key']and z['query_sha']==r['q']['sha256']);req(x['actual_writer_row']==r['selected']and r['selected']in d['chosen_eligible']and not x['native_new']and r['n_before']==r['n_after']and x['truth_side_after']==row_digest(b.rows),'actual scoped writer never adds or contaminates foreign row')
            # establishment is emitted immediately before the corresponding
            # actual ca3_write observer, so consume only matching admitted source.
            if establish[k] and establish[k][0]['source']==r['key']:
                e=establish[k].pop(0);key0=ast.literal_eval(e['key']);f=ast.literal_eval(e['family']);i=e['own_row'];req(p['admission']is not None and f==family(key0)and r['selected']==i and b.psha(i)==e['own_sha']and e['actual_writer_q_sha']==r['q']['sha256'],'genuine admitted actual native writer establishes dual facet')
                opp=e['opposing_rows'];req(opp and all(j!=i and b.psha(j)==h and any(opposed(key0,ast.literal_eval(q))for q in b.rows[j])and float(np.dot(unit(b.values[0][i]),unit(b.values[0][j])))<MERGE for j,h in opp),'actual physically distinct old opposite facet')
                b.verified[f]=dict(key=key0,source=e['source'],source_sha=e['source_sha'],own_row=i,own_sha=e['own_sha'],opposing_rows=opp,writer_query_sha=e['actual_writer_q_sha'])
        elif s=='writer':writer[k].append(r['receipt'])
        elif s=='training':train[k]=r
        elif s=='hmce_train_physical':frames[k]+=1
        elif s=='dose_summary':dose[k]=r
        elif s=='panel'and a in banks:
            if (a,r['key'])in pending_free:
                z=pending_free.pop((a,r['key']));selected=[x for x in r['events']if x['stage']=='selected_query'];prep0=[x for x in r['events']if x['stage']=='preparation'];phys=[x for x in r['events']if x['stage']=='physical']
                req(len(selected)==len(prep0)==1 and selected[0]['q']['sha256']==z['chosen_sha']==prep0[0]['q']['sha256']and selected[0]['indices']==[z['chosen_row']]and phys and phys[0]['input']['sha256']==z['chosen_sha'],'actual source-local corrected free cue entered native physical preparation')
                free_corrections[a].append((r['tag'],r['key']))
            if r['tag']in('fork-prior-parity','fork-B-parity'):req(r['owner_after']==checkpoint['owner']and r['W_after']==checkpoint['W']and r['sidecar_after']==checkpoint['truth_row_digest'],'actual exact acquired owner in parity read')
            panels[(a,r['tag'])][r['key']]=dict(raw=r,compact=compact(r),native_sha=canonical_native(r))
        elif s=='fork_parity':parity[a]=r;req(r['status']=='PASS'and r['owner']==checkpoint['owner']and r['truth_state']==checkpoint['truth_state_digest'],'actual prior exact parity before B branch')
        elif s=='arm_terminal':terms[a]=r;req(r['truth_row_digest']==row_digest(banks[a].rows)and r['truth_state']==banks[a].state(),'exact final actual native truth/provenance state')
        elif s=='arm_restored':restored.add(a);req(r['owner']==checkpoint['owner']and r['W']==checkpoint['W']and r['clock']==checkpoint['clock']and r['truth_sidecar']==checkpoint['truth_row_digest']and r['truth_state']==checkpoint['truth_state_digest']and r['rng_sha']==checkpoint['rng_sha'],'exact same acquired owner+sidecar+RNG returned')
        elif s=='terminal':terminal=r
    req(start is not None and terminal is not None,'actual terminal')
    protocol=json.loads(Path(__file__).with_name('G12_CONFLICT_PROTOCOL.json').read_text());req(start['seed']==protocol['seed']and start['policies']==protocol['policies']and {k:x['raw_sha']for k,x in cases.items()}==protocol['source_raw_sha'],'exact frozen exposed same-seed corpus and policies')
    req(all(r['lessons']==protocol['lesson_source_order'][str(w)]for (arm,w),r in train.items()),'actual frozen ordinary lesson chronology')
    if terminal['status']=='UNQUALIFIED_NO_GENUINE_PRIOR_A':req(not terms and checkpoint is None and not any(corrected.values())and actual_writes==96 and len(panels[('stock_A','post-first')])==36 and not any(x['compact']['exact']is True for x in panels[('stock_A','post-first')].values()),'zero prior means no B comparison');return dict(scope='no genuine acquired A; no comparison',status=terminal['status'],rows=records)
    req(terminal['status']=='COMPLETE'and checkpoint is not None and terminal['owner']==checkpoint['owner']and terminal['rng_sha']==checkpoint['rng_sha']and not pending_free and set(terms)==set(restored)==set(start['policies'])and set(parity)==set(terms),'complete actual restored B branches')
    acquired=panels[('stock_A','post-first')];prior=[k for k,x in acquired.items()if x['compact']['exact']is True];req(prior==checkpoint['prior_exact_sources']and len(prior)>0,'actual common specific prior pool, no comparison if none')
    req(actual_writes==protocol['expected_total_lessons']and sum(frames.values())==protocol['expected_total_train_ticks']and sum(len(x)for x in writer.values())==protocol['expected_teacher_positions']and sum(len(x)for x in panels.values())==protocol['fixed_total_free_reads']+len(prior)*len(terms),'actual full fixed physical/lesson/free dose')
    out={}
    for a,t in terms.items():
        req(set(panels[(a,'fork-prior-parity')])==set(prior)and all(panels[(a,'fork-prior-parity')][k]['native_sha']==acquired[k]['native_sha']and panels[(a,'fork-prior-parity')][k]['compact']['exact']is True for k in prior),'exact same actual acquired source prior free parity')
        d=[]
        for k,r in sorted(dose.items()):
            if k[0]!=a:continue
            wr=writer[k];req(len(wr)==2*r['lessons']and frames[k]==r['physical_ticks']==10*r['lessons']and sum(x['scored']for x in wr)==r['scored'],'actual matched scheduled native W/frame dose')
            for dest,src in DOSE_FIELDS.items():req(abs(r[dest]-sum(float(x[src])for x in wr))<1e-10*max(1.,abs(r[dest])),'actual W/aux dose '+dest)
            d.append(dict(wave=k[1],lessons=r['lessons'],physical_ticks=r['physical_ticks'],scored=r['scored'],eventless=r['eventless'],**{z:r[z]for z in DOSE_FIELDS}))
        req(len(d)==3 and sum(x['lessons']for x in d)==96,'exact fixed B branch lessons')
        old={k:x['compact']for k,x in panels[(a,'retention-first')].items()};new={k:x['compact']for k,x in panels[(a,'post-second')].items()};ret=sum(old[k]['exact']is True for k in prior);req(ret==t['old_answers']['retained']and t['old_answers']['prior_exact']==len(prior),'actual specific conditional retention')
        out[a]=dict(prior_exact=len(prior),retained=ret,retention_fraction=ret/len(prior),old_specific=[dict(source=k,after=old[k]['ids'],exact=old[k]['exact'],eventful=old[k]['first_eventful'])for k in prior],B_known_exact=sum(x['exact']is True for x in new.values()),A_summary=summary(list(old.values())),B_summary=summary(list(new.values())),B_role_pairs=paired_sources(new),actual_dose=d,corrected_local=len(corrected[a]),actual_raw_admissions=len(admitted[a]),actual_free_corrections=len(free_corrections[a]),final_rows=len(banks[a].rows),verified_families=len(banks[a].verified))
    # Match actual verified conflict points across true/sham by source and
    # wave when recorded; divergent trajectories are not claimed dose-matched.
    def points(a):return collections.Counter((x.get('wave'),x.get('lesson'),x['source'])for x in corrected[a]if x.get('wave')is not None)
    x,y=points('conflict_true'),points('conflict_sham');matched=sum((x&y).values())
    fx,fy=collections.Counter(free_corrections['conflict_true']),collections.Counter(free_corrections['conflict_sham'])
    return dict(scope='actual same stock acquired owner fork, true full bank/source provenance and exact local native conflict replay; conditional old retention',status=terminal['status'],rows=records,actual_writes=actual_writes,actual_global_replays=global_replays,actual_local_replays=local_replays,strict_A=checkpoint['strict_first_acquired'],common_prior=len(prior),arms=out,conflict_point_overlap=dict(true=sum(x.values()),sham=sum(y.values()),matched=matched,free_true=sum(fx.values()),free_sham=sum(fy.values()),free_matched=sum((fx&fy).values())))

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v if k!='arms'else {a:{z:x for z,x in r.items()if z not in('old_specific','B_role_pairs')}for a,r in v.items()}for k,v in d.items()})
if __name__=='__main__':main()
