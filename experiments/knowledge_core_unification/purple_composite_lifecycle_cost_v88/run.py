"""P88 actual archived source + role component parity and fixed lifecycle cost."""
from __future__ import annotations
import argparse,collections,dataclasses,gzip,hashlib,importlib.util,json,statistics,struct,time,tracemalloc
from pathlib import Path
import torch,numpy as np
import sidecar,compact,lifecycle
from sidecar import Codec,Sidecar,sha
from lifecycle import RoleFrame,Kernel,ROLES,native
from composite import *
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer as nt
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

PINS={'archive':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
      'p63':'1dc0e4fdc8ebc350e79d322dfd5c264da67417e82c38259c74beec22a5a4b575',
      'p73':'c577045d24c2c69dd841897fbbdb89be112f56c9e1061bce85b8e0af279a18b6',
      'compact':'995185872058880504b38566aba93f1fa5d39f207d3f7bb904f221472f73400f'}
ACT=(5679,11864,17555);PASS=(3940,8672,17455)


def p63_runner():
    p=Path(lifecycle.__file__).with_name('run.py');spec=importlib.util.spec_from_file_location('p63_source_runner_for_p88',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def sites(ids,f):
    body=ids[1:-1]
    if ACT[f]in body:
        i=body.index(ACT[f]);return tuple(range(1,1+i)),tuple(range(i+3,len(ids)-1))
    i=body.index(318);return tuple(range(i+5,len(ids)-1)),tuple(range(1,1+i))


def load(archive,assets):
    p63=p63_runner();files={'archive':archive,'p63':Path(lifecycle.__file__),'p73':Path(sidecar.__file__),'compact':Path(compact.__file__)}
    for k,p in files.items():require(sha(p.read_bytes())==PINS[k],k+' hash')
    enc,_,_=p63.load(archive,assets) # actual native encoder/role/assets pins from P63
    codec=Codec(assets/'vocab.json',assets/'merges.txt');nt._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
    cases=[]
    with gzip.open(archive)as f:
        for i,x in enumerate(json.load(f)['results']):
            if x['kind']!='replacement':continue
            rows=x['raw_guard']['rows'];r=[]
            for z in rows:
                ids=z['ids'];raw=z['text'].encode();require(Flat.encode_text(None,z['text'])==ids,'actual source BPE parity')
                frame=p63.parse(ids,x['family']);ag,rec=sites(ids,x['family'])
                r.append((ids,raw,z['q_sha'],frame,ag,rec))
            cases.append((f'{x["seed"]}/{i}',x['seed'],*r))
    require(len(cases)==60,'fixed actual cases')
    return codec,enc,cases,p63


def make_side(codec,name,data,validate=True):
    ids,raw,witness,frame,ag,rec=data
    s=Sidecar(codec,ids,raw,'flat_prefix',name,'native_q',witness)
    a=phrase_support(s,frame['AGENT'],ag);r=phrase_support(s,frame['RECIPIENT'],rec)
    return s,(a,r)


def stats(x):return dict(min=min(x),median=statistics.median(x),max=max(x),total=sum(x))


def read_all(p63,role,name,epoch):
    return tuple(p63.read_bytes(role.read(name,epoch,r))for r in ROLES)


def state_sizes(packet,ticket,a,b,role):
    return {'envelope':len(packet),'lexical':a,'role_packet':b,'role_tensor_payload':role.tensor_payload_bytes(),
            'role_metadata':b-role.tensor_payload_bytes(),'outer_metadata':len(packet)-a-b,'external_ticket_metadata':ticket_bytes(ticket),
            'with_external_ticket':len(packet)+ticket_bytes(ticket)}


def cycle(codec,encoder,kernel,mode,case,p63,qual=False):
    name,seed,old,new=case;old_ids,_,_,f0,_,_=old;new_ids,_,_,f1,_,_=new
    fmt='delta'if mode=='canonical_dense'else 'packed'
    side0,a0=make_side(codec,name,old)
    role=RoleFrame(encoder,kernel,fmt,name,old_ids,f0);initial=role.data()
    packet0,ticket0,l0,r0=build(side0,role,mode);size0=state_sizes(packet0,ticket0,l0,r0,role)
    side1,a1=make_side(codec,name,new)
    role.edit(role.edit_ticket_fixture('RECIPIENT',new_ids,f1),new_ids,f1)
    reads1=read_all(p63,role,name,1)
    packet1,ticket1,l1,r1=build(side1,role,mode);size1=state_sizes(packet1,ticket1,l1,r1,role)
    restored_side,restored=restore(codec,encoder,kernel,packet1,ticket1)
    require(restored_side.packet()==side1.packet()and restored.data()==role.data(),'exact observed source & storage restore')
    reads_restore=read_all(p63,restored,name,1)
    require(reads_restore==reads1,'exact restored native reads')
    side2,_=make_side(codec,name,old)
    restored.edit(restored.edit_ticket_fixture('RECIPIENT',old_ids,f0),old_ids,f0)
    reads2=read_all(p63,restored,name,2)
    require(restored.data()==initial and side2.packet()==side0.packet(),'exact inverse role payload and original lexical source')
    packet2,ticket2,l2,r2=build(side2,restored,mode);size2=state_sizes(packet2,ticket2,l2,r2,restored)
    if qual:
        ref0,rr0=p63.actual_reference(encoder,f0);ref1,rr1=p63.actual_reference(encoder,f1)
        require(p63.tensor_bytes(role.bundle())==ref1 and p63.tensor_bytes(restored.bundle())==ref0,'actual native aggregate full-rebuild parity')
        require(reads1==tuple(rr1[r]for r in ROLES)and reads2==tuple(rr0[r]for r in ROLES),'actual native role reference parity')
        return {'size':[size0,size1,size2],'lexical_pins':[side0.packet_pin,side1.packet_pin,side2.packet_pin],
                'stream_sha':[side0.token_stream_sha,side1.token_stream_sha,side2.token_stream_sha],
                'reads':[reads1,reads_restore,reads2],'support_alignment':[a0,a1],
                'packet1':packet1,'ticket1':ticket1,'initial_role_pin':ticket0.role.pin,'inverse_role_pin':ticket2.role.pin}
    # all reads executed, full tuple parity fixed in qualification; avoid
    # timing independent native reference run or serialization of report data.
    return sum(x[2]for x in reads1)+sum(x[2]for x in reads2)


def refused(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('unsafe paired packet accepted')


def split(packet):
    p=len(MAGIC);na,nb=struct.unpack('>II',packet[p+1:p+9]);p+=9
    return packet[p:p+na],packet[p+na:p+na+nb]


def envelope(mode,a,b):
    body=MAGIC+bytes([MODES.index(mode)])+struct.pack('>II',len(a),len(b))+a+b
    return body+hashlib.sha256(body).digest()


def verify(codec,enc,cases,p63):
    c=collections.Counter();cost={m:collections.defaultdict(list)for m in MODES};details=[];kernels={'canonical_dense':DenseKernelPin(),'compact_packed':Kernel()}
    for case in cases:
        name,seed,old,new=case;e=enc[seed];out={m:cycle(codec,e,kernels[m],m,case,p63,True)for m in MODES}
        x,y=[out[m]for m in MODES];require(x['lexical_pins']==y['lexical_pins'] and x['stream_sha']==y['stream_sha'] and x['reads']==y['reads'] and x['support_alignment']==y['support_alignment'],'cross-format exact source/read parity')
        c['complete_composite_cycles_exact']+=1;c['native_read_tuples_per_arm_exact']+=12;c['lexical_source_pins_per_arm_exact']+=3
        c['actor_recipient_support_checks']+=4;c['partial_literal_support_no_retokenize']+=sum(not a for z in x['support_alignment']for a in z)
        for m,v in out.items():
            for stage,z in zip(('initial','edited','inverse'),v['size']):
                for key,n in z.items():cost[m][stage+'_'+key].append(n)
            packet=v['packet1'];t=v['ticket1'];a,b=split(packet)
            bad=bytearray(packet);bad[-33]^=1;refused(lambda:restore(codec,e,kernels[m],bytes(bad),t));c['corrupt_outer_refused']+=1
            refused(lambda:restore(codec,e,kernels[m],packet,dataclasses.replace(t,envelope_pin='0'*64)));c['stale_outer_refused']+=1
            refused(lambda:restore(codec,e,kernels[m],packet,dataclasses.replace(t,role=dataclasses.replace(t.role,epoch=0))));c['stale_nested_epoch_refused']+=1
            # Both independent nested packets valid and externally repinned,
            # but lexical source from the OLD actual frame; role current NEW.
            stale,_=make_side(codec,name,old);other=stale.packet()if m=='canonical_dense'else compact.pack(stale)
            forged=envelope(m,other,b);ft=dataclasses.replace(t,envelope_pin=forged[-32:].hex(),source=stale.ticket_fixture())
            refused(lambda:restore(codec,e,kernels[m],forged,ft));c['mismatched_valid_nested_source_refused']+=1
        details.append({'case':name,'seed':seed,'edited_envelope_bytes':{m:out[m]['size'][1]['envelope']for m in MODES},
                        'edited_source_pin':x['lexical_pins'][1],'actor_recipient_literal_aligned':x['support_alignment']})
    costs={m:{k:stats(v)for k,v in z.items()}for m,z in cost.items()}
    mapbytes=kernels['compact_packed'].nbytes
    total={}
    for m in MODES:
        p=costs[m]['edited_envelope'];proof=costs[m]['edited_with_external_ticket'];overhead=mapbytes if m=='compact_packed'else 0
        total[m]={'shared_operator_map_payload_bytes':overhead,'single_frame_median_with_map':p['median']+overhead,
                  'single_frame_median_with_map_and_external_ticket':proof['median']+overhead,
                  '60_frame_total_envelopes_plus_map':p['total']+overhead,'60_frame_total_with_map_and_external_ticket':proof['total']+overhead}
    shared={s:{'native_encoder_report':e.memory_footprint_report()}for s,e in enc.items()}
    return {'scope':'source-only combined exact transport and native-role component lifecycle, no authority or native SLL/physical ticks','pins':PINS,'counts':dict(c),'nested_costs':costs,'combined_costs':total,
            'shared_codec_raw_token_payload_bytes':codec.shared_token_byte_payload,'shared_encoder_tensor_reports':shared,'cases':details}


def warm_bench(codec,enc,cases,p63):
    kernels={'canonical_dense':DenseKernelPin(),'compact_packed':Kernel()};times={m:[]for m in MODES};per={m:[]for m in MODES};ch={m:[]for m in MODES}
    for i in range(10):
        order=MODES if i%2==0 else MODES[::-1]
        for m in order:
            start=time.perf_counter_ns();total=0;lat=[]
            for case in cases:
                t=time.perf_counter_ns();total+=cycle(codec,enc[case[1]],kernels[m],m,case,p63);lat.append((time.perf_counter_ns()-t)/1e9)
            elapsed=(time.perf_counter_ns()-start)/1e9;ch[m].append(total)
            if i>=3:times[m].append(elapsed);per[m].extend(lat)
    require(len({x for v in ch.values()for x in v})==1,'timed read checksum parity')
    return {'scope':'warm sequential B1 role/source lifecycle; fixed shared codec/encoder per seed, packed shared coordinate maps; no native runtime','warmups':3,'repetitions':7,'cases_per_rep':60,'checksum':ch[MODES[0]][0],
            'seconds_per_60':{m:dict(stats(times[m]),all=times[m])for m in MODES},'seconds_per_B1':{m:stats(per[m])for m in MODES}}


def cold_bench(assets,cases,p63):
    # Setup fresh component-local assets/tensors/maps per B1. Does not flush
    # OS/CPU caches or start a separate process, no whole-runtime cold start.
    sample=[next(c for c in cases if c[1]==s)for s in (71,72)]
    times={m:[]for m in MODES};checks={m:[]for m in MODES}
    for i in range(3):
        for case in sample:
            for m in (MODES if i%2==0 else MODES[::-1]):
                t=time.perf_counter_ns();codec=Codec(assets/'vocab.json',assets/'merges.txt');e=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=case[1]);k=DenseKernelPin()if m=='canonical_dense'else Kernel()
                checks[m].append(cycle(codec,e,k,m,case,p63));times[m].append((time.perf_counter_ns()-t)/1e9)
    require(checks[MODES[0]]==checks[MODES[1]],'cold outcome parity')
    return {'scope':'fresh codec+encoder+operator component setup from local assets plus B1 cycle; OS caches not flushed; no native runtime cold-start inference','repetitions_per_seed':3,'seeds':[71,72],'seconds':{m:dict(stats(v),all=v)for m,v in times.items()}}


def memory(codec,enc,cases,p63):
    sample=[cases[0],max(cases,key=lambda z:len(z[2][1])+len(z[3][1]))];out=[]
    for case in sample:
        for m in MODES:
            k=DenseKernelPin()if m=='canonical_dense'else Kernel()
            tracemalloc.start();cycle(codec,enc[case[1]],k,m,case,p63);cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            out.append({'case':case[0],'mode':m,'python_tracemalloc_peak_bytes':peak,'python_tracemalloc_current_bytes':cur})
    return {'scope':'Python tracked transient allocation over a B1 lifecycle with resident shared codec/encoder/maps; Torch/native allocator and whole process RSS unmeasured','cases':out}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path)
    a=p.parse_args();codec,enc,cases,p63=load(a.archive,a.assets);r=verify(codec,enc,cases,p63);a.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    if a.bench:a.bench.write_text(json.dumps({'warm':warm_bench(codec,enc,cases,p63),'cold':cold_bench(a.assets,cases,p63),'memory':memory(codec,enc,cases,p63)},sort_keys=True,indent=2)+'\n')
