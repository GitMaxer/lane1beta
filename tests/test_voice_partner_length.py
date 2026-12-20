from tools.voice_partner_length import STUDY, TRANSFER, NAMES, evaluation, lessons


def test_new_action_moves_the_counterpart_only_for_the_sender():
    events=list(lessons())
    assert len(set(k for k,_,_ in events))==len(events)==16
    assert {frozenset(x) for x in STUDY}.isdisjoint({frozenset(x) for x in TRANSFER})
    for _,(a,b),batch in events:
        assert batch[0][1].split()==[a,"sent","it","over","to",b+"."]
        assert batch[1][1].split()==[b,"got","it","from",a+"."]
    (_,a),(_,b)=evaluation()
    assert a==b[::-1] and len(set(a))==16
    assert {frozenset((answer.split()[0],answer[:-1].split()[-1])) for _,answer in a}=={
        frozenset((NAMES[x],NAMES[y])) for x,y in TRANSFER}
    taught={p for _,_,batch in events for p,_ in batch}
    assert taught.isdisjoint(p for p,_ in a)
    assert sum(len(answer.split())==6 for _,answer in a)==8
    assert sum(len(answer.split())==5 for _,answer in a)==8
