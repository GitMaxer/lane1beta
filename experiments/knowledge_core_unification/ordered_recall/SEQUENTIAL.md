# Sequential exposure · Independent follow-up

[Protocol](RETENTION.md) · [Free responses](sequential_responses.csv) · [Summary](sequential_summary.json) · [Run index](runs.csv)

Midpoint follows twelve waves on the first actor. End follows twelve further waves on the other actor with no old-actor prompts. The response vocabulary and cross-location word sequences are shared. Each type of query has four opportunities per actor and seed. A lost request was exact at the midpoint and no longer exact at the end. Gains never cancel losses.

| Seed | First actor | Set | Request | Mid | End | Retained | Gained | Lost | Lost keys |
|---|---|---|---|---|---|---|---|---|---|
| 3671 | Alice | old | single | 4 | 4 | 4 | 0 | 0 | — |
| 3671 | Alice | old | double | 4 | 4 | 4 | 0 | 0 | — |
| 3671 | Alice | new | single | 1 | 4 | 1 | 3 | 0 | — |
| 3671 | Alice | new | double | 0 | 3 | 0 | 3 | 0 | — |
| 3673 | David | old | single | 4 | 4 | 4 | 0 | 0 | — |
| 3673 | David | old | double | 4 | 4 | 4 | 0 | 0 | — |
| 3673 | David | new | single | 1 | 4 | 1 | 3 | 0 | — |
| 3673 | David | new | double | 0 | 4 | 0 | 4 | 0 | — |
| 3677 | Alice | old | single | 4 | 4 | 4 | 0 | 0 | — |
| 3677 | Alice | old | double | 4 | 4 | 4 | 0 | 0 | — |
| 3677 | Alice | new | single | 0 | 4 | 0 | 4 | 0 | — |
| 3677 | Alice | new | double | 0 | 4 | 0 | 4 | 0 | — |

## Both orders and physical evidence

Each actor has two events. A paired success requires both orders with EOS. Slot reads count unique, qualified CA3 addresses in 24 requested slots per stage. Cold requests remain in the denominator even without a native row. Writes count eventful teacher calls among 480 scheduled decisions.

| Seed | Old mid | Old end | New mid | New end | Silent mid | Silent end | Reads mid | Reads end | Writes | Train ticks | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3671 | 2 | 2 | 0 | 1 | 1 | 1 | 12 | 24 | 370 | 2343 | True |
| 3673 | 2 | 2 | 0 | 2 | 1 | 1 | 12 | 24 | 358 | 2346 | True |
| 3677 | 2 | 2 | 0 | 2 | 1 | 1 | 12 | 24 | 372 | 2371 | True |

**Sequential decision** PASS.

Old and new denote query identities. The same words can be emitted for either actor. This tests short sequential exposure and does not isolate a causal forgetting mechanism.
