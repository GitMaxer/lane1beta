import copy,itertools,pytest
from frame import witness,regex_parse,token_parse,forms,canonical,key
from history_role import role_declaration,participant_inventory,resolve_with_history
from witness import seal
from event_receipt import hash_event
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
_ENC={v:k for k,v in _GPT2_BYTE_DECODER.items()}
def gpt_bytes(b):return "".join(_ENC[x] for x in b)

@pytest.mark.parametrize('frame',[('follow','Ada','Boris'),('greet','Ира','李'),('visit','أمين','Marie-Anne'),('help','花','Nora')])
def test_form_agreement(frame):
    for t in forms(frame):
        x,reason=witness(t);assert reason=='witnessed_structural_frame' and x['frame']==frame
        b=t.encode();assert b[slice(*x['agent_span'])].decode()==frame[1];assert b[slice(*x['patient_span'])].decode()==frame[2];assert regex_parse(t)==token_parse(t)
    t=canonical(frame);assert witness(t)[0]['frame']==frame
    for p in itertools.permutations(t.split('|')):assert witness('|'.join(p))[0]['frame']==frame
    assert key(frame,('H1','H2'))!=key((frame[0],frame[2],frame[1]),('H1','H2'))
    assert key(frame,('H1','H2'))!=key(frame,('H2','H1'))

@pytest.mark.parametrize('text',['Ada does not follow Boris','Ada followed by Boris','Ada follows Ada','Ada  follows Boris',' Ada follows Boris','Ada follows Boris ','Ada likes Boris','Ada follows Boris today','relation=follow|agent=Ada|agent=Boris','agent=Ada|patient=Boris','relation=follow|agent=Ada|patient=Boris|agent=Cora','relation=unknown|agent=Ada|patient=Boris','relation=follow|agent=Ada|patient=Boris\n','relation=follow|agent=Ada|patient=Bo_2','Ada follows Борис2'])
def test_incomplete_or_outside_grammar(text):assert witness(text)[0] is None

def test_parser_independence_limitation():
    t='Ada follows Boris';x=regex_parse(t);y=dict(x,frame=('follow','Boris','Ada'))
    assert witness(t,a=lambda _:x,b=lambda _:y)==(None,'parser_disagreement')
    # Agreement itself is not truth; two identically incorrect external instruments agree.
    assert witness(t,a=lambda _:y,b=lambda _:y)[0]==y

def test_exact_byte_witness():
    t='Ира follows 李';v={1:gpt_bytes(b' '+t.encode()),2:gpt_bytes(b' X')}
    assert witness(t,v,[1])[0]['frame']==('follow','Ира','李')
    assert witness(t,v,[2])==(None,'source_byte_mismatch')

@pytest.mark.parametrize('s',['agent=Ира','patient=李','agent=Marie-Anne'])
def test_declaration(s):
    x=role_declaration(s);assert s.encode()[slice(*x['span'])].decode()==x['filler']

@pytest.mark.parametrize('s',['agent=','agent=Ada=Ada','relation=follow','agent=Ada|patient=Boris','agent=Ada  '])
def test_bad_declaration(s):assert role_declaration(s) is None

@pytest.mark.parametrize('s',['relation=follow|participants=Ира,李','participants=李,Ира|relation=follow'])
def test_inventory(s):
    x=participant_inventory(s);assert set(x['participants'])=={'Ира','李'}
    for n,r in x['spans'].items():assert s.encode()[slice(*r)].decode()==n

@pytest.mark.parametrize('s',['relation=follow|participants=Ada,Ada','relation=follow|participants=Ada','relation=follow|participants=Ada,Boris,Cora','relation=likes|participants=Ada,Boris','relation=follow|agent=Ada'])
def test_bad_inventory(s):assert participant_inventory(s) is None

class Fixture:
    def __init__(self):self.v={};self.n=0
    def ids(self,t):self.n+=1;self.v[self.n]=gpt_bytes(b' '+t.encode());return [self.n]
    def row(self,text,tick,event=False):
        k=self.ids(text)
        if event:
            r=dict(text=text,ids=k,start=tick,end=tick+2,frames=[dict(tick=tick+i,role=role) for i,role in enumerate(('source','motor','decoder'))],source_code=1,decoder_executed=True)
            r['seal']=hash_event(r);return r
        return seal(dict(text=text,ids=k,tick=tick,input_sha='physical-fixture',source_code=1,ec='a',dg='b',ca3='c',context='d',verified=True))
    def history(self,roles,event=False):return [self.row(t,10+(3 if event else 1)*i,event) for i,t in enumerate(roles)]
    def resolve(self,text,rows,event=False,onset=None):return resolve_with_history(text,self.v,self.ids(text),rows, (16 if event else 12) if onset is None else onset,event)

@pytest.mark.parametrize('event',[False,True])
def test_same_literal_independent_opposite_roles(event):
    f=Fixture();t='relation=follow|participants=Ира,李';a=f.history(('agent=Ира','patient=李'),event);b=f.history(('agent=李','patient=Ира'),event)
    x,r=f.resolve(t,a,event);y,s=f.resolve(t,b,event)
    assert r==s=='independently_witnessed_roles';assert x['source_sha']==y['source_sha'];assert x['frame']==('follow','Ира','李') and y['frame']==('follow','李','Ира')
    assert x['independent_prior_witness'][0]['event_text']!=y['independent_prior_witness'][0]['event_text']
    assert f.resolve('李 is followed by Ира',a,event)[0]['frame']==x['frame']
    assert f.resolve('Ира is followed by 李',a,event)==(None,'text_witness_conflict')

@pytest.mark.parametrize('event',[False,True])
@pytest.mark.parametrize('rows,expected',[(('agent=Ada','agent=Boris'),'duplicate_role_witness'),(('agent=Cora','patient=Boris'),'participant_witness_conflict'),(('ordinary weather','patient=Boris'),'missing_role_witness')])
def test_history_negative(event,rows,expected):
    f=Fixture();t='relation=follow|participants=Ada,Boris';assert f.resolve(t,f.history(rows,event),event)==(None,expected)

@pytest.mark.parametrize('event',[False,True])
def test_tamper_gap_and_raw_mismatch(event):
    f=Fixture();t='relation=follow|participants=Ada,Boris';r=f.history(('agent=Ada','patient=Boris'),event)
    assert f.resolve(t,r,event)[0] is not None
    bad=copy.deepcopy(r);bad[0]['text']='agent=Boris';assert f.resolve(t,bad,event)==(None,'missing_or_gap')
    assert f.resolve(t,r,event,onset=17 if event else 13)==(None,'missing_or_gap')
    assert resolve_with_history(t,f.v,f.ids('unrelated'),r,16 if event else 12,event)==(None,'source_byte_mismatch')

def test_malformed_bpe_and_history_fail_closed():
    t='Ada follows Boris';assert witness(t,{},[999])==(None,'source_byte_mismatch')
    f=Fixture();s='relation=follow|participants=Ada,Boris';assert resolve_with_history(s,f.v,[999],[],12)==(None,'source_byte_mismatch')
    assert f.resolve(s,[{},{}])==(None,'missing_or_gap')
