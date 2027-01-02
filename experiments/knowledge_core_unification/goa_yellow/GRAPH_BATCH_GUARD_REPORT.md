# Current exact local Fact/Role guard replay

GY40 source commit 46bbcd0080528424c639b582f87d4b6202f0a905.
Extraction SHA c1f9dfee76be1a876189cd731522f0c47958b2a653e54e8d2f4e2c5acebf3713;
binding SHA cff1593733404999dae23c318b7d5c9be0a39b42ad424f4c183d21f804454ade.
HKB core SHA 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

The frozen V3 implementation ALREADY passes canonical local Fact and Role types from
issued HKBReadBinding into both generic extract_view and independent
verify_current_view. No live source change or additional global scan needed.
V3 SHA aede9708cdb2ede55ffc26ce7da299a446ba66e208f508a290a60d6debd7d757.
New test uses actual same-hash malformed source, obj and functional Role
subclasses and exercises both ordinary extraction and injected old valid
view replay. All six refuse with no graph/result. Actual pin stays unchanged.
Canonical baseline passes; all 11 unittest groups pass. Complete historical
192-map / 16,128-row V3 panel rerun on isolated current package, compare raw SHA.
