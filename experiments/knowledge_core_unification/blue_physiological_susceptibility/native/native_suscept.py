"""Native conserved gate, same frozen owner, complete full-vocab readouts."""
from native_equal_dose import *
from suscept_gate import MODES,native_gate
from contextlib import nullcontext

def stats(a):
    a=np.asarray(a,dtype=np.float64)
    if not len(a):return dict(n=0,min=None,median=None,max=None)
    return dict(n=int(a.size),min=float(a.min()),median=float(np.median(a)),max=float(a.max()),mean=float(a.mean()))

def rowphys(r):
    m=array(r.actual_margin).astype(np.float64).ravel();refr=array(r.refr).ravel();down=array(r.down).ravel();finite=array(r.finite).ravel();supra=array(r.supra).ravel();energy=array(r.energy).ravel();open_=finite&(refr<=0)&~down
    return dict(m=m,refr=refr,down=down,finite=finite,supra=supra,energy=energy,open=open_,err=array(r.error).ravel(),plateau=array(r.plateau),branch=array(r.branch))

def aggregate_physiology(rows):
    from collections import Counter
    q=Counter();neg=[];pos=[];ener=[];errs=[];raw=[];vds=[];role={}
    for r in rows:
        x=rowphys(r);m=x['m'];open_=x['open'];supra=x['supra'];rval=array(r.raw).ravel();raw.extend(rval);vds.extend(array(r.vd).ravel());q['raw_gt7_5']+=int((rval>7.5).sum());q['raw_near8']+=int((rval>=7.99).sum());q['centered_slots']+=int(r.centered);q['slots']+=1;q['cells']+=len(m);q['open']+=int(open_.sum());q['refr_blocked']+=int((x['refr']>0).sum());q['down']+=int(x['down'].sum());q['supra']+=int(supra.sum());q['supra_refr']+=int((supra&(x['refr']>0)).sum());q['supra_down']+=int((supra&x['down']).sum());q['plateau_active']+=int(np.count_nonzero(x['plateau']));q['branch_active']+=int(np.count_nonzero(x['branch']));q['branch_count']+=x['branch'].size
        q['qualified_slots']+=r.eligible;q['qualified_plateau_active']+=int(np.count_nonzero(x['plateau'])) if r.eligible else 0
        z=role.setdefault(r.role or 'none',dict(slots=0,plateau=0,branch_active=0,branch_count=0));z['slots']+=1;z['plateau']+=int(np.count_nonzero(x['plateau']));z['branch_active']+=int(np.count_nonzero(x['branch']));z['branch_count']+=x['branch'].size
        neg.extend(-m[open_&(m<=0)]);pos.extend(m[open_&(m>0)]);ener.extend(x['energy']);errs.extend(abs(x['err']))
        for th in (.01,.05,.1,.25,.5,1.):q[f'open_negative_within_{th}']+=int((open_&(m<=0)&(m>=-th)).sum());q[f'open_positive_within_{th}']+=int((open_&(m>0)&(m<=th)).sum())
    return dict(counts=dict(q),negative_headroom=stats(neg),positive_headroom=stats(pos),energy=stats(ener),absolute_error=stats(errs),raw_g_tree=stats(raw),basal_vd=stats(vds),per_role=role)

def phys_pair(x,y):
    a,b=rowphys(x),rowphys(y);delta=a['m']-b['m'];drive=array(x.drive).ravel()-array(x.raw).ravel();common_open=a['open']&b['open'];recv=drive>0;don=drive<0
    threshold_delta=array(x.threshold).ravel()-array(y.threshold).ravel()
    q=dict(cells=int(delta.size),both_open=int(common_open.sum()),raw_supra_mask_changed=int(np.count_nonzero(a['supra']!=b['supra'])),refr_mask_changed=int(np.count_nonzero((a['refr']>0)!=(b['refr']>0))),down_mask_changed=int(np.count_nonzero(a['down']!=b['down'])),max_abs_threshold_delta=float(np.max(abs(threshold_delta))),max_abs_margin_delta=float(np.max(abs(delta))),error_l2=float(np.linalg.norm(a['err']-b['err'])),post_latch_changed=int(np.count_nonzero(array(x.post_latch)!=array(y.post_latch))),energy_max_delta=float(np.max(abs(a['energy']-b['energy']))))
    for label,select in (('receiver',recv),('donor',don)):
        m=b['m'];sel=select&common_open;negative=sel&(m<=0);positive=sel&(m>0)
        q[label]=dict(n=int(select.sum()),open=int(sel.sum()),base_refr=int((select&(b['refr']>0)).sum()),base_down=int((select&b['down']).sum()),negative=int(negative.sum()),positive=int(positive.sum()),negative_headroom=stats(-m[negative]),positive_headroom=stats(m[positive]),margin_change=stats(delta[sel]),max_abs_margin_delta=float(np.max(abs(delta[select]))) if select.any() else 0.,crossed_up=int((negative&(a['m']>0)).sum()),crossed_down=int((positive&(a['m']<=0)).sum()),toward_threshold=int((sel&(abs(a['m'])<abs(m))).sum()),insufficient_toward=int((sel&(abs(a['m'])<abs(m))&(abs(delta)<abs(m))).sum()))
    return q

def gate_summary(rows,boundary):
    post=[r for r in rows if r.tick>boundary];pre=[r for r in rows if r.tick<=boundary]
    if len({(r.tick,r.zone,r.position) for r in rows})!=len(rows):raise RuntimeError('duplicate local gate record')
    if any(r.total!=r.after_total for r in rows):raise RuntimeError('dose conservation')
    return dict(pre=len(pre),post=len(post),qualified=sum(r.eligible for r in post),proposed=sum(r.proposed_mass>0 for r in post),applied=sum(r.applied_mass>0 for r in post),mass_exact=sum(r.total==r.after_total for r in post),mass_transferred=sum(r.applied_mass for r in post),proposed_pairs=sum(r.proposed_pairs for r in post),applied_pairs=sum(r.applied_pairs for r in post),raw_mass_sum=sum(r.total for r in post),supra=sum(dict(r.comparator).get('supra_count',0) for r in post),spikes=sum(int(np.count_nonzero(array(r.spikes))) for r in post),phys_pre=aggregate_physiology(pre),phys_post=aggregate_physiology(post))

def compare_gate(a,b,boundary):
    aa={(r.tick,r.zone,r.position):r for r in a if r.tick>boundary};bb={(r.tick,r.zone,r.position):r for r in b if r.tick>boundary}
    common=sorted(set(aa)&set(bb));timeline=[]
    for key in common:
        x,y=aa[key],bb[key]
        dc,ec=dict(x.comparator),dict(y.comparator)
        z=dict(tick=x.tick,zone=x.zone,role_a=x.role,role_b=y.role,raw_mass_a=x.total,raw_mass_b=y.total,
            transfer_a=x.applied_mass,transfer_b=y.applied_mass,pairs_a=x.applied_pairs,pairs_b=y.applied_pairs,proposal_a=x.proposed_mass,proposal_b=y.proposed_mass,
            same_raw=x.raw==y.raw,same_drive=x.drive==y.drive,same_basal=x.basal==y.basal,same_apical=x.apical==y.apical,
            margin_l2=float(np.linalg.norm(array(x.margin).astype(np.float64)-array(y.margin).astype(np.float64))),
            supra_a=dc.get('supra_count'),supra_b=ec.get('supra_count'),
            emitted_a=dc.get('emitted_supra_count'),emitted_b=ec.get('emitted_supra_count'),
            changed_spikes=int(np.count_nonzero(array(x.spikes)!=array(y.spikes))),
            exact_total_a=x.total==x.after_total,exact_total_b=y.total==y.after_total,
            same_total=x.after_total==y.after_total, same_transfer=x.applied_mass==y.applied_mass and x.applied_pairs==y.applied_pairs and x.applied_vector==y.applied_vector,phys=phys_pair(x,y))
        timeline.append(z)
    return dict(assigned_slots=len(set(aa)|set(bb)),common_slots=len(common),unmatched_slots=len(set(aa)^set(bb)),
        raw_exact=sum(q['same_raw'] for q in timeline),cross_mass_exact=sum(q['same_total'] for q in timeline),
        same_transfer=sum(q['same_transfer'] for q in timeline),equal_positive_transfer=sum(q['same_transfer'] and q['transfer_a']>0 for q in timeline),
        both_mass_exact=sum(q['exact_total_a'] and q['exact_total_b'] for q in timeline),
        basal_changed=sum(not q['same_basal'] for q in timeline),apical_changed=sum(not q['same_apical'] for q in timeline),
        drive_changed=sum(not q['same_drive'] for q in timeline),margin_changed=sum(q['margin_l2']>0 for q in timeline),
        supra_count_changed=sum(q['supra_a']!=q['supra_b'] for q in timeline),changed_spikes=sum(q['changed_spikes'] for q in timeline),
        first_altered_comparator=next((q for q in timeline if q['supra_a']!=q['supra_b']),None),
        first_altered_spike=next((q for q in timeline if q['changed_spikes']),None),timeline=timeline)
def run(root,seed):
    for n,h in ASSETS.items():
        if hashlib.sha256((root/'data/gpt2'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=Flat(root,workers=1,cpu_threads=1,seed=seed,
           integration_config=IntegrationConfig(language_full_window=True,ticks_per_token=4),
           cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        loop=q.spiking_language_loop
        loop.ensure_tokens(list(range(50257)))
        if loop.token_ids!=list(range(50257)):raise RuntimeError('full vocabulary missing')
        q.configure_online_learning(enabled=False)
        bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed)
        hs=[]
        for parts in SOURCES:
            off=0;fields=[]
            for literal,n in zip(parts,bank.layout.roles,strict=True):
                v=torch.stack([q.get_vec64(t) for t in q.encode_text(literal)]).mean(0).detach().cpu().numpy()
                fields.append(v[off:off+n]);off+=n
            hs.append(HarmonicCode.from_fields(bank.layout,fields))
        for prompt,label in zip(PROMPTS,LABELS,strict=True):
            if set(q.encode_text(prompt))&set(q.encode_text(label)):raise RuntimeError('teacher token leak')
            for tok in q.encode_text(prompt)+q.encode_text(label):q.get_vec64(tok)
        train_start=int(q.chemistry.tick);acq=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            pair=TokenizedDialogPair('blue-role-equal-dose',q.encode_text(prompt),q.encode_text(label))
            with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
                stats=q.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,
                        training_modules=('spiking','hippocampus','dendritic','onset'))
            acq.append(s.learn_observed(f'page-{i}') if stats.get('spiking_token_updates',0)>0 else 'native_no_update')
        training=int(q.chemistry.tick)-train_start
        q.life.cfg.ticks_per_token=8
        q.moe_cortex.capture_zone_afferents=True
        bank_sha=bank.fingerprint();cases=[]
        if len(bank.pages)<2:
            return dict(seed=seed,physical_ticks=training,train_ticks=training,acquisition=acq,page_count=len(bank.pages),
                cases=[],qualification='two pages not acquired; no paired continuation')
        view=CoordinateView(q,bank);p,j=bank.pages
        same=view.compose(*(view.address(p.key,r) for r in ROLES))
        mixed=view.compose(view.address(p.key,'object'),view.address(j.key,'relation'),view.address(p.key,'context'))
        for i,(name,lease) in enumerate((('same',same),('mixed',mixed))):
            pair=GenerationCase(f'role-causal-{i}','source_transport',PROMPTS[0],(LABELS[0],))
            pre=capture_native_checkpoint(q);arms={}
            for arm in MODES:
                predictions=[];orig=loop.predict
                def predict(out,token_ids,*a,**kw):
                    frames=tuple(map(physical_frame,out.zone_event_frames))
                    logits=orig(out,token_ids,*a,**kw)
                    if list(token_ids)!=list(range(50257)) or logits.numel()!=50257:raise RuntimeError('vocab truncated')
                    predictions.append(dict(frames=frames,score=logits.detach().cpu().numpy().copy(),
                        features=loop.last_features.detach().cpu().numpy().copy(),event=bool(loop.last_spike_nonzero)))
                    return logits
                from role_prefix_bridge import observe as observer
                gate_rows=[]
                with causal_session(q,bank,view,lease,lease.h,arm='observe',prefix_observer=observer) as data:
                    with (nullcontext() if arm=='clock' else native_gate(q,gate_rows,mode=arm)), local_method(loop,'predict',predict):
                        result=run_native_generation_probe(q,[pair],max_tokens=2,max_physical_ticks=1000,max_seconds=180.,
                                                            mesh_recovery_extra_windows=0,release_adaptation=False)
                if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=bank_sha:raise RuntimeError('rollback leak')
                if len(data['windows'])!=len(predictions):raise RuntimeError('multiple finish/decode')
                audits=[]
                for k,(w,pred) in enumerate(zip(data['windows'],predictions,strict=True)):
                    rec=data['records'][k] if data['records'] else None
                    audits.append(audit_window(w,pred,data['inputs'],rec))
                arms[arm]=dict(data=data,result=result,predictions=predictions,audits=audits,gate_rows=gate_rows)
            a,b=arms['clock'],arms['observe']
            if a['data']['windows']!=b['data']['windows'] or a['data']['inputs']!=b['data']['inputs']:
                raise RuntimeError('no-op changed actual tissue states')
            for x,y in zip(a['predictions'],b['predictions'],strict=True):
                if x['frames']!=y['frames'] or not np.array_equal(x['score'],y['score']) or not np.array_equal(x['features'],y['features']):
                    raise RuntimeError('no-op changed exact MESH/score')
            prefix=b['data']['records'][0].prefix
            base_gate=arms['observe']['gate_rows'];base_pre=tuple(r for r in base_gate if r.tick<=prefix.boundary)
            if not base_pre:raise RuntimeError('missing gate pre-action state')
            for arm in MODES[2:]:
                x=arms[arm]
                if x['data']['records'][0].prefix!=prefix or tuple(r for r in x['gate_rows'] if r.tick<=prefix.boundary)!=base_pre:raise RuntimeError('pre-action wave differs')
            comparisons={}
            for x,y in [('static','observe'),('temporal','observe'),('permuted','observe'),('temporal','static'),('temporal','permuted'),('susceptibility','observe'),('susceptibility','static'),('susceptibility','temporal'),('susceptibility','permuted')]:
                u,v=arms[x],arms[y];ii,jj=u['audits'][0],v['audits'][0]
                du=dose_match(ii,jj,prefix.boundary)
                comparisons[x+' vs '+y]=dict(hkb_dose=du,local=local_delta(ii,jj,prefix.boundary),
                    gate=compare_gate(u['gate_rows'],v['gate_rows'],prefix.boundary),
                    mesh=mesh_delta(u['predictions'][0],v['predictions'][0],prefix.boundary),
                    decoder=score_delta(u['predictions'][0],v['predictions'][0]))
            cases.append(dict(lease=name,exact_noop=True,exact_first_prefix=True,comparisons=comparisons,
                 arms={k:dict(**public_arm(v),gate=gate_summary(v['gate_rows'],prefix.boundary)) for k,v in arms.items()}))
        return dict(seed=seed,train_ticks=training,acquisition=acq,page_count=len(bank.pages),
            physical_ticks=training+sum(a['physical_ticks'] for c in cases for a in c['arms'].values()),cases=cases,
            registered_vocab=50257,architecture=loop.architecture_id,torch=torch.__version__,cuda=torch.cuda.is_available(),
            baseline='aa05ed1a466d3bafdaa805b7366ef921a59d864a',qualification='actual full-vocab native exact conserved local conductance contrast, unqualified receiver')
    finally:q.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.seed),indent=2,allow_nan=False))
