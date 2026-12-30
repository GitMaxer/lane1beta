"""P82 source-to-pending registration parity on isolated actual native Bank."""
from __future__ import annotations
import argparse,collections,dataclasses,gzip,json,hashlib
from pathlib import Path
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer as nt
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from sidecar import Codec,Sidecar,sha
from registration import Session,Tokenizer,Packet,Bank,req,tsha,row_sha
from pending import Registrar
from pilot_scope import LiteralOccurrence,Registry
from bridge import Bridge
import sidecar,registration,pending,pilot_scope,reader,writer,ziwago.core.sdr as sdr

PINS={'ca3':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a','history':'63351c1e7fab92a661f7e0241fd1d3bd66f64dbeda828a30bf0d7d84db00c213',
      'sidecar':'c577045d24c2c69dd841897fbbdb89be112f56c9e1061bce85b8e0af279a18b6','registration':'8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41',
      'pending':'95d30efd1dda1a683ca0b8ce9907a825fac1ba6db904ea590684f33eeea6ecf0','pilot_scope':'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
      'reader':'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40','writer':'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
      'native_tokenizer':'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137','encoder':'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b'}


def native_exact(text):
    v,m,c=nt._worker_bpe_state();return [i for p in nt._GPT2_PAT.findall(text)for i in nt._bpe_encode_piece(p,v,m,c)]


def literal(case,text,span,nth=0,scope=None,source_id=None):
    raw=text.encode();token=span.encode();starts=[];i=0
    while True:
        j=raw.find(token,i)
        if j<0:break
        starts.append(j);i=j+len(token)
    a=starts[nth]
    return LiteralOccurrence(scope or 'p82:'+case,source_id or case,0,'occ:'+case,raw,a,a+len(token),'AGENT','lexical-span',span)


def init_bank():
    b=Bank();b.sdr_column_usage.fill_(1.0);b.apical_min_resonance=.25;return b


def refuse(call,session,expected=None):
    before=session.snapshot()
    try:call()
    except (ValueError,UnicodeError)as e:
        req(session.snapshot()==before,'refusal changed committed source bank')
        if expected is not None:req(expected in str(e),'unexpected refusal: '+str(e))
        return str(e)
    raise AssertionError('unsafe scope or write accepted')


def load(ca3,history,assets):
    files={'ca3':ca3,'history':history,'sidecar':Path(sidecar.__file__),'registration':Path(registration.__file__),'pending':Path(pending.__file__),
           'pilot_scope':Path(pilot_scope.__file__),'reader':Path(reader.__file__),'writer':Path(writer.__file__),'native_tokenizer':Path(nt.__file__),'encoder':Path(sdr.__file__)}
    for k,p in files.items():req(sha(p.read_bytes())==PINS[k],k+' source pin')
    codec=Codec(assets/'vocab.json',assets/'merges.txt');nt._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*nt._worker_bpe_state())
    actual={}
    for x in json.load(gzip.open(ca3))['results']:
        for z in x['raw_guard']['rows']:actual.setdefault(z['text'],(tuple(z['ids']),'native_q',z['q_sha']))
    for rows in json.load(open(history)).values():
        for row in rows:
            for h in row['history']:actual.setdefault(h['text'],(tuple(h['ids']),'history_seal',h['seal']))
    return codec,tok,actual


def fixtures(codec,actual):
    # Fixed raw source, exact literal spans. No role/fact inferred from text;
    # fixture supplies a role-class label and independent event scope.
    accepted=[('archived-phrase','The young architect follows the old engineer.','young architect',0,True),
              ('archived-other','The young architect follows the old engineer.','old engineer',0,True),
              ('archived-pilot','The doctor follows the pilot.','pilot',0,True),
              ('archived-history-cyr','patient=Петър','Петър',0,True),
              ('archived-history-mira','agent=Mira','Mira',0,True),
              ('archived-history-atlas','the atlas is open','atlas',0,True),
              ('held-cyr-ira','Ира follows Лев','Ира',0,False),
              ('held-cyr-lev','Ира follows Лев','Лев',0,False),
              ('held-combining','cafe\u0301 follows Mira','cafe\u0301',0,False),
              ('held-repeat-first','Mira Мira Mira','Mira',0,False),
              ('held-repeat-last','Mira Мira Mira','Mira',1,False),
              ('held-mixed','Mira Мira Mira','Мira',0,False),
              ('held-han','日本語 follows नमस्ते','日本語',0,False),
              ('held-devanagari','日本語 follows नमस्ते','नमस्ते',0,False)]
    invalid=[('split-grapheme','cafe\u0301 follows Mira','cafe',0,'flat_prefix','split grapheme'),
             ('partial-word','The young architect follows the old engineer.','arch',0,'flat_prefix','partial or unsupported lexical phrase'),
             ('unrelated-punctuation-overlap',"John's book",'s',0,'flat_prefix','selected support crosses unrelated non-whitespace bytes'),
             ('unsupported-hyphen','Jean-Luc follows Mira','Jean-Luc',0,'flat_prefix','partial or unsupported lexical phrase'),
             ('unsupported-symbol','agent=👩🏽\u200d💻','👩🏽\u200d💻',0,'flat_prefix','partial or unsupported lexical phrase'),
             ('trim-native-source','  Mira  ','Mira',0,'flat_prefix','incompatible native source transform'),
             ('raw-exact-mode','Mira','Mira',0,'exact','incompatible native source transform'),
             ('no-original','Mira','Mira',0,'presented_only','exact original raw source witness required')]
    entries=[];bad=[];reg=Registry()
    for name,text,span,nth,historical in accepted:
        r=literal(name,text,span,nth)
        ids,kind,wit=actual[text] if historical else (tuple(Flat.encode_text(None,text)),'none',None)
        req(tuple(Flat.encode_text(None,text))==ids,'actual observed complete BPE')
        z=Sidecar(codec,ids,r.raw,'flat_prefix',r.scope,kind,wit);reg.add(r);entries.append((name,r,z,historical))
    for name,text,span,nth,mode,reason in invalid:
        r=literal(name,text,span,nth)
        ids=tuple(native_exact(text)if mode=='exact'else Flat.encode_text(None,text));z=Sidecar(codec,ids,None if mode=='presented_only'else r.raw,mode,r.scope)
        reg.add(r);bad.append((name,r,z,reason))
    # P73 can represent the same raw bytes with alternative exact token list;
    # that does not make it the current P58 canonical source tokenizer proof.
    r=literal('alternate-tokenization','Mira','Mira');v={b:i for i,b in enumerate(codec._bytes)if len(b)==1};ids=tuple(v[bytes([x])]for x in b' Mira')
    z=Sidecar(codec,ids,r.raw,'flat_prefix',r.scope);reg.add(r);bad.append(('alternate-tokenization',r,z,'exact native tokenization'))
    # Two distinct lexical positions with same source scope. Distinct scopes
    # in accepted repeat cases are explicit independent fixture enrollment.
    for kind,text,target,other,nth in [('ambiguous-repeated','Mira Mira','Mira','Mira',1),('ambiguous-different','Mira Oleg','Mira','Oleg',0)]:
        scope='p82:'+kind;r=literal(kind+'-first',text,target,0,scope,kind);r2=literal(kind+'-second',text,other,nth,scope,kind)
        reg.add(r);reg.add(r2);z=Sidecar(codec,Flat.encode_text(None,text),r.raw,'flat_prefix',scope)
        bad.append((kind,r,z,'ambiguous multiple current literal occurrences'))
    # Scope/identical byte receipts never authorize an unregistered event.
    r=literal('unenrolled','Mira','Mira');z=Sidecar(codec,Flat.encode_text(None,'Mira'),r.raw,'flat_prefix',r.scope)
    bad.append(('unenrolled',r,z,'independent current literal occurrence required'))
    stale=literal('stale-pending','Rina follows Oleg','Rina');z=Sidecar(codec,Flat.encode_text(None,stale.raw.decode()),stale.raw,'flat_prefix',stale.scope);reg.add(stale)
    return reg,entries,bad,(stale,z)


def run(ca3,history,assets):
    codec,tok,actual=load(ca3,history,assets);torch.set_num_threads(1)
    out=collections.Counter();details=[];faults=[]
    for seed in (71,72):
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        reg,accepted,bad,stale=fixtures(codec,actual)
        owner=init_bank();control=init_bank();s=Session(owner,reg,tok,enc);r=Session(control,reg,tok,enc);bridge=Bridge(s);refreg=Registrar(r)
        before=s.snapshot()
        for name,receipt,side,reason in bad:
            # Independently inspect exact current P58 proof against *observed*
            # recorded BPE: no fabricated source re-encoding into a candidate.
            p58=None
            try:p58=tok.prove(receipt,side.ids)
            except (ValueError,UnicodeError):pass
            actual_reason=refuse(lambda:bridge.prepare(owner,receipt,side,side.ticket_fixture()),s,reason)
            out['preflight_refused']+=1;out['preflight_refused_p58_token_proof_accepts']+=int(p58 is not None)
            faults.append({'seed':seed,'case':name,'p58_token_proof_accepts':p58 is not None,'reason':actual_reason})
        # LiteralOccurrence rejects a partial UTF8 scalar before even registry
        # enrollment, not counted as native transaction attempt.
        try:LiteralOccurrence('x','x',0,'x','Ира'.encode(),0,1,'AGENT','lexical-span','И')
        except (ValueError,UnicodeError):out['literal_constructor_split_scalar_refused']+=1
        else:raise AssertionError('split scalar occurrence created')
        req(s.snapshot()==before,'preflight faults touched bank')
        committed=[]
        for i,(name,receipt,side,historical) in enumerate(accepted):
            ticket=side.ticket_fixture();b=bridge.prepare(owner,receipt,side,ticket);p=r.packet(receipt)
            req(b.packet==p and torch.equal(s.anchor(b.packet),r.anchor(p)),'P58 packet and native projected source anchor parity')
            req(b.selected_sites==p.sites and tuple(b.packet.selected_ids)==p.selected_ids,'ordered selected support sites and IDs exact')
            out['p58_packet_anchor_exact']+=1;out['actual_archived_representable']+=int(historical);out['held_representable']+=int(not historical)
            out['literal_token_aligned']+=int(b.exact_literal_token_slice is not None)
            out['literal_partial_token_no_export']+=int(b.exact_literal_token_slice is None)
            out['support_whitespace_overlap']+=int(bool(b.support_left+b.support_right))
            if b.exact_literal_token_slice is None:
                before=s.snapshot();refuse(lambda:side.by_range(*b.interval,'token',ticket),s,'partial token');req(s.snapshot()==before,'partial token export mutated scope')
            # Same source raw/ids but foreign sidecar scope and stale ticket.
            if i==0:
                wrong=Sidecar(codec,side.ids,side.original,side.mode,'foreign-source',side.witness_kind,side.witness_sha)
                for fn in (lambda:bridge.prepare(owner,receipt,wrong,wrong.ticket_fixture()),
                           lambda:bridge.prepare(owner,receipt,side,dataclasses.replace(ticket,packet_pin='0'*64)),
                           lambda:bridge.begin(owner,dataclasses.replace(b,selected_sites=b.selected_sites[::-1]),side,ticket),
                           lambda:bridge.begin(owner,dataclasses.replace(b,interval=(0,b.interval[1])),side,ticket),
                           lambda:bridge.begin(owner,dataclasses.replace(b,packet=dataclasses.replace(b.packet,sites=b.packet.sites[::-1])),side,ticket),
                           lambda:bridge.prepare(control,receipt,side,ticket)):
                    refuse(fn,s);out['tampered_scope_site_owner_refused']+=1
                req(bridge._binding is None and bridge.registrar._pending is None,'invalid proof left stage')
            before=s.snapshot();before_ref=r.snapshot();pnd=bridge.begin(owner,b,side,ticket);rp=refreg.begin(control,p)
            req(s.snapshot()==before and r.snapshot()==before_ref,'pending changed committed bank')
            req(pnd.pending.stage.result_digest==rp.stage.result_digest and tsha(pnd.pending.delta)==tsha(rp.delta),'pending native stage/delta parity')
            out['pending_stage_digest_delta_exact']+=1;out['pending_no_write']+=1
            if i==0:
                # Explicit commit authorization and exact pending object; reject
                # alternate scope even after valid stage, then test rollback.
                refuse(lambda:bridge.commit(owner,pnd,side,ticket,authorize=False),s);out['unauthorized_commit_refused']+=1
                refuse(lambda:bridge.commit(owner,pnd,side,dataclasses.replace(ticket,scope='foreign'),authorize=True),s);out['stale_pending_ticket_refused']+=1
                refuse(lambda:bridge.commit(owner,pnd,side,ticket,authorize=True,inject_failure=True),s,'injected failure');out['injected_rollback_exact']+=1
                req(bridge._binding is None and bridge.registrar._pending is None,'rollback pending not cleared')
                pnd=bridge.begin(owner,b,side,ticket);req(pnd.pending.stage.result_digest==rp.stage.result_digest,'restaged exact digest')
            if i==1:
                bridge.cancel(owner,pnd,side,ticket);refreg.cancel(control,rp)
                req(s.snapshot()==before and r.snapshot()==before_ref,'cancellation changed committed bank');out['cancel_no_write']+=1
                pnd=bridge.begin(owner,b,side,ticket);rp=refreg.begin(control,p)
            e=bridge.commit(owner,pnd,side,ticket,authorize=True);er=refreg.commit(control,rp,authorize=True)
            req(owner.digest()==control.digest()and e.row==er.row and e.row_sha==er.row_sha and e.vector_sha==er.vector_sha,'exact committed bank anchor/row parity')
            req(e.row==i,'new event row order');out['committed_bank_anchor_row_exact']+=1
            current=s.scoped_read(owner,b.packet);reference=r.scoped_read(control,p)
            req(current==reference,'scoped native candidate row/vector/score parity');out['new_scoped_read_exact']+=1
            for old,pr,oldsha,oldread in committed:
                req(row_sha(owner,oldrow:=s._entries[old.scope_key].row)==oldsha and row_sha(control,oldrow)==oldsha,'old physical row overwritten')
                now=s.scoped_read(owner,old);then=r.scoped_read(control,pr)
                req(now==then and now[:2]==oldread[:2],'old scoped row/vector parity')
                out['old_row_scoped_read_pair_exact']+=1;out['old_scoped_score_equal_to_initial']+=int(now[2]==oldread[2])
            committed.append((b.packet,p,e.row_sha,current))
            details.append({'seed':seed,'case':name,'historical_source':historical,'opaque_witness_kind':side.witness_kind,'opaque_witness_sha':side.witness_sha,
                            'sidecar_pin':side.packet_pin,'selected_sites':b.selected_sites,'selected_ids':p.selected_ids,
                            'literal_token_aligned':b.exact_literal_token_slice is not None,'support_left_hex':b.support_left.hex(),'support_right_hex':b.support_right.hex(),
                            'exact_literal_piece_count':len(b.token_slices),'anchor_sha':e.vector_sha,'row_sha':e.row_sha,'row':e.row})
        # Exact same repeated textual span in same full source, independently
        # enrolled distinct event scopes. Same anchor allowed, distinct rows.
        names={x['case']:x for x in details if x['seed']==seed}
        x,y=names['held-repeat-first'],names['held-repeat-last']
        req(x['selected_ids']==y['selected_ids'] and x['selected_sites']!=y['selected_sites'] and x['anchor_sha']==y['anchor_sha'] and x['row']!=y['row'],'repeated literal occurrence disambiguation')
        out['same_literal_distinct_event_row_exact']+=1
        # Native current registry epoch changes while a private stage exists;
        # no stale commit or implicit writer fallback. This invalidates old
        # packets, not proof of old physical write.
        rr,z=stale;t=z.ticket_fixture();binding=bridge.prepare(owner,rr,z,t);pnd=bridge.begin(owner,binding,z,t)
        physical=owner.digest();prior=s.snapshot();reg.revoke(rr.occurrence_id)
        req(owner.digest()==physical and s.snapshot()[:-1]==prior[:-1],'registry revoke mutated bank')
        refuse(lambda:bridge.commit(owner,pnd,z,t,authorize=True),s,'current literal occurrence');out['revoked_pending_no_write']+=1
        bridge.discard_stale();req(owner.digest()==physical and bridge._binding is None,'discard mutated bank')
        out['stale_discard_no_write']+=1
        s.scope.close();r.scope.close()
    return {'scope':'actual pinned native Bank+P58/P64 source registration/lattice bridge on disposable CPU component; independent declared fixture scope only; no physical ticks/W/fact authority','pins':PINS,'counts':dict(out),'cases':details,'refusals':faults}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ca3',type=Path);p.add_argument('history',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.ca3,a.history,a.assets),indent=2,sort_keys=True,ensure_ascii=False)+'\n')
