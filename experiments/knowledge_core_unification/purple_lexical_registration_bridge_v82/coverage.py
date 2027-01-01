"""Offline exact source-boundary compatibility; deliberately no registry/Bank."""
import argparse,collections,importlib.util,json
from pathlib import Path
from sidecar import Sidecar,require
import sidecar
from registration import Tokenizer
from pilot_scope import LiteralOccurrence
from ziwago.app.tokenizer import _worker_bpe_state


def p73_runner():
    p=Path(sidecar.__file__).with_name('run.py');spec=importlib.util.spec_from_file_location('p73_source_runner_for_p82',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def coverage(codec,datasets):
    out={};tok=Tokenizer(*_worker_bpe_state())
    for key,rows in datasets.items():
        c=collections.Counter();reason=collections.Counter();details=[]
        for scope,ids,raw,mode,kind,witness in rows:
            side=Sidecar(codec,ids,raw,mode,scope,kind,witness);ticket=side.ticket_fixture();c['source_record_rows']+=1
            is_cyrillic=any('\u0400'<=ch<='\u052f'for ch in raw.decode())
            c['cyrillic_rows']+=int(is_cyrillic)
            status=collections.Counter()
            for i,z in enumerate(side.lexemes):
                c['complete_lexemes']+=1;v=side.resolve(side.ref('lexeme',i,ticket),ticket)
                c['lexeme_token_aligned']+=int(v.token_ids is not None);c['lexeme_not_token_aligned']+=int(v.token_ids is None)
                c['cyrillic_row_lexemes']+=int(is_cyrillic)
                if mode!='flat_prefix' or side.source_left!=0 or side.source_right!=len(raw):
                    reason['p58_source_transform_incompatible']+=1;status['blocked']+=1;continue
                if v.original_range is None:
                    reason['original_range_missing']+=1;status['blocked']+=1;continue
                a,b=v.original_range
                try:
                    # Scope/identity here is hypothetical boundary receipt only;
                    # NEVER enrolled into Registry or used for native writes.
                    r=LiteralOccurrence(scope,scope,0,scope+f'/lexeme/{i}',raw,a,b,'LEXICAL','boundary-probe',v.text)
                    sites,selected=tok.prove(r,side.ids)
                    current=tuple(p.token_ordinal for p in v.token_slices)
                    require(current==sites and tuple(side.ids[j]for j in current)==selected,'P58-P73 ordered support differs')
                    c['p58_exact_boundary_support']+=1;status['represented']+=1
                    c['cyrillic_row_lexemes_represented']+=int(is_cyrillic)
                    if v.token_ids is None:c['representable_literal_partial_token']+=1
                    else:c['representable_literal_token_aligned']+=1
                except (ValueError,UnicodeError)as e:
                    reason[str(e)]+=1;status['blocked']+=1
            details.append({'scope':scope,'mode':mode,'cyrillic':is_cyrillic,'status':dict(status)})
        require(c['p58_exact_boundary_support']+sum(reason.values())==c['complete_lexemes'],'coverage denominator')
        out[key]={'counts':dict(c),'blocked_reasons':dict(reason),'records':details}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ca3',type=Path);p.add_argument('history',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();m=p73_runner();codec,data=m.load(a.ca3,a.history,a.assets)
    a.out.write_text(json.dumps({'scope':'offline P73 lexical boundary representability against P58 token proof; no independently enrolled Registry, owner, fact authority or native write','datasets':coverage(codec,data)},sort_keys=True,indent=2)+'\n')
