import torch,pytest
from ziwago.research.native_acceptance_contracts import explicit_keyword_contract,require_vote_ancestry_contract
def test_vote_ancestry_contract_does_not_assume_kwargs_or_missing_keyword():
    class Old:
        def _episodic_language_votes(self,q,**kwargs):pass
    class New:
        def _episodic_language_votes(self,q,*,capture_vote_ancestry=False):pass
    assert not explicit_keyword_contract(Old._episodic_language_votes,("capture_vote_ancestry",))["explicit_supported"]
    with pytest.raises(ValueError):require_vote_ancestry_contract(Old())
    assert require_vote_ancestry_contract(New())["explicit_supported"]
