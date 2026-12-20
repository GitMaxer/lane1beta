from tools.voice_detail_transition import windows


def test_new_word_spreads_only_one_decision_inside_current_response():
    rows=[[4,7,9,1,7],[1,1,7,7,2,3]]
    assert list(windows(rows,{7},False))==[0,1,0,0,1,0,0,1,1,0,0]
    assert list(windows(rows,{7},True))==[0,1,1,0,1,0,0,1,1,1,0]
