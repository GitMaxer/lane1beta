"""Chronology from actual verified serialized source-window observations."""
from byte_window import digest
import json
from ziwago.memory.hippocampus import _validate_episode_chronology

def key(occ):
    required={'corpus_sha','row_cursor','row_sha','window_offset'}
    if set(occ)!=required or type(occ['row_cursor']) is not int or occ['row_cursor']<1 or type(occ['window_offset']) is not int or occ['window_offset']<0:
        raise ValueError('invalid occurrence')
    for s in (occ['corpus_sha'],occ['row_sha']):
        if not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s):raise ValueError('invalid source digest')
    return (occ['corpus_sha'],occ['row_cursor'],occ['row_sha'])
def lineage(run,occ,segment_start):
    return digest(json.dumps([run,*key(occ),segment_start],separators=(',',':'),ensure_ascii=False).encode())
class Ledger:
    def __init__(self,run):
        if not isinstance(run,str) or not run:raise ValueError('missing run namespace')
        self.run=run;self.last={};self.seen=set();self.last_tick=-1
    def plan(self,occ,content_len,final,query_before,terminal_tick):
        k=key(occ);offset=occ['window_offset'];u=(*k,offset)
        if (type(content_len) is not int or content_len<1 or type(final) is not bool or
            type(query_before) is not int or type(terminal_tick) is not int or
            not 0<=query_before<terminal_tick or query_before<self.last_tick):
            raise ValueError('invalid or stale window clock')
        if u in self.seen:return None
        prev=self.last.get(k)
        if prev is not None and not prev['final'] and prev['end']==offset and prev['tick']<=query_before:
            c=dict(source_sha256=k[0],trajectory_id=prev['chronology']['trajectory_id'],step=prev['chronology']['step']+1,tick=terminal_tick,previous_tick=prev['tick'])
        else:
            c=dict(source_sha256=k[0],trajectory_id=lineage(self.run,occ,terminal_tick),step=0,tick=terminal_tick,previous_tick=None)
        return _validate_episode_chronology(c)
    def commit(self,occ,content_len,final,query_before,terminal_tick,chron):
        expect=self.plan(occ,content_len,final,query_before,terminal_tick)
        if expect!=chron:raise ValueError('stale or divergent planned chronology')
        k=key(occ);offset=occ['window_offset'];self.seen.add((*k,offset));self.last_tick=terminal_tick
        if chron is None:self.last.pop(k,None)
        else:self.last[k]=dict(end=offset+content_len,final=final,tick=terminal_tick,chronology=dict(chron))

def before_write(row,targets,terminal):
    """Receipt preflight from actual completed physical frames before store; no future window."""
    q=row['query'];credits=row['credits'];e=row['event']
    if not q or not targets or len(credits)!=len(targets) or q['before']!=row['before'] or q['after']<=q['before']:return False
    previous=q['after'];pid=credits[0]['receipt']['pair_id']
    for i,(credit,t) in enumerate(zip(credits,targets)):
        r=credit['receipt']
        if (r['pair_id']!=pid or r['target_position']!=i or r['target_token_id']!=t or r['prefix_ids']!=targets[:i]
            or r['event_id']!=e['event_id'] or r['window_offset']!=e['window_offset'] or r['event_position']!=e['window_offset']+i
            or credit['before']!=previous or credit['frames']!=list(range(credit['before']+1,credit['after']+1)) or credit['after']<=previous):return False
        previous=credit['after']
    return terminal['tick']==previous and terminal['onset_hashes']==q['hashes'] and terminal['receipt']==credits[-1]['receipt']

def replay_ledger(run,rows):
    l=Ledger(run)
    for r in rows:
        s=r['stores'][0];ch=r['planned_chronology']
        if not r['certified'] or not before_write(r,r['targets'],s):raise ValueError('invalid archived observation')
        l.commit(r['occurrence'],r['content_len'],r['final'],r['query']['before'],s['tick'],ch)
    return l
