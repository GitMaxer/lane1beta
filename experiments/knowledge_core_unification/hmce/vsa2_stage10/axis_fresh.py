"""Fresh primary-label probe for every canonical HMCE axis.

As with earlier panels, labels are externally authored primary annotations,
not exhaustive multi-label truth and not native discoveries.
"""
from ..schema import LABELS
TEXT=(
# topology
"The regulating mechanism sits at the center and keeps the device operating.",
"All five ferry lines converge at the interchange.",
"A connector links the two previously isolated circuits.",
"A route runs through the first gate, the courtyard, and the final doorway.",
"Closely spaced points form a dense neighborhood in the map.",
"The terminal branch has a parent but no further children.",
"One abnormal temperature reading breaks the otherwise regular pattern.",
"A missing observation leaves an empty place in the sequence.",
# role
"The tailor stitched the fabric.",
"The parcel was delivered by the driver.",
"The action word relates the two participating entities.",
"The locksmith opened the door with a key.",
"The surface is pale, smooth, and reflective.",
"The assembly took place under the eastern shelter.",
"The motor stopped because its power supply failed.",
"The team installed a pump to keep the workshop dry.",
# mode
"The jar contains clean sand.",
"The argument was a wall between the two friends.",
"The courtroom announced its verdict.",
"Excellent navigation, he remarked after becoming lost.",
"The stack of chores could fill an entire ocean.",
"The olive branch represents reconciliation.",
"If an integer is divisible by four, then it is even.",
"The notice described dismissals as workforce adjustments.",
# epistemic
"The proof begins from a principle accepted without derivation.",
"Repeated measurements confirm the increase in temperature.",
"The panel members unanimously agreed on the conclusion.",
"The proposed explanation remains to be tested.",
"I personally consider the smaller design more elegant.",
"A traveler recounts an incident heard from a neighbor.",
"The traditional legend attributes the lake to a giant.",
"The false story was deliberately distributed to deceive the audience.",
# time
"The definition holds independently of a particular date.",
"The old ledger preserves records from previous decades.",
"The first prototype marked the beginning of the project.",
"The assembly is currently in progress.",
"The measurements show a gradual upward pattern.",
"The same seasonal sequence repeats each year.",
"The model predicts higher demand in the coming months.",
"The outdated procedure is no longer used.",
# origin
"The observer directly heard a sharp sound.",
"The investigator inferred a leak from the falling pressure.",
"She chose the route on a hunch without explicit evidence.",
"The witness described what she saw near the entrance.",
"The official standard provides the accepted specification.",
"The ritual is passed down through successive generations.",
"The controlled experiment changes only the temperature variable.",
"The model starts from a stipulated assumption.",
# scale
"The microscope reveals individual cells.",
"The valve is one part of the larger pump.",
"The complete arrangement coordinates all of its subsystems.",
"The connected routers exchange signals across many nodes.",
"The proposal applies to the whole planet.",
"The document describes a framework for describing other frameworks.",
"The two differently labeled structures preserve identical connections.",
"The observation spans distant clusters of stars.",
# use
"The pillar consists of concrete.",
"Release the latch, slide the cover, and remove the battery.",
"Every visitor is required to obtain permission.",
"The review judges the revised method against the agreed criteria.",
"Keep away from the heated metal plate.",
"As a practical shortcut, inspect the simplest fault first.",
"Invent a different solution for the proposed problem.",
"Good afternoon, it is nice to meet you.",
)
assert len(TEXT)==len(LABELS)==64 and len(set(TEXT))==64
FRESH_UNKNOWN=("A brief entry has no accompanying explanation.","The remaining information was not supplied.","There is an unspecified reference in the note.","The account gives no useful detail.","An unnamed item appeared in the message.","The observation is too incomplete for interpretation.","The context of the remark is missing.","The record contains an unresolved entry.")
