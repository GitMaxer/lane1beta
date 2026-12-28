"""Pure supplemental V593/V595 diagnostic guards, never native execution.

Caller must independently establish authentic report/case context. A matching
digest label is not proof of authenticity; these guards only detect internal
inconsistency and mismatching labels in the supplied, already qualified data.
"""
import re

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAX_CASES = 64
_MAX_POSITIONS = 65536


def require_paired_case_identity(control, experimental, *, expected_cases_sha256):
    """Require the existing native full-case digest and typed row inventory."""
    def valid_sha(x):
        return type(x) is str and _SHA256.fullmatch(x) is not None

    if not valid_sha(expected_cases_sha256):
        raise ValueError("Explicit independently pinned case digest required")

    def inventory(report):
        if (type(report) is not dict
                or report.get("observed_rollout_receipts_verified") is not True
                or not valid_sha(report.get("cases_sha256"))
                or report["cases_sha256"] != expected_cases_sha256
                or type(report.get("case_count")) is not int
                or not 1 <= report["case_count"] <= _MAX_CASES
                or type(report.get("rows")) is not list
                or len(report["rows"]) != report["case_count"]):
            raise ValueError("Qualified exact case digest and count required")
        found = []
        seen = set()
        for row in report["rows"]:
            if (type(row) is not dict or type(row.get("case_id")) is not str
                    or not row["case_id"].strip()
                    or type(row.get("family_id")) is not str
                    or not row["family_id"].strip()
                    or row["case_id"] in seen):
                raise ValueError("Unique typed case/family rows required")
            seen.add(row["case_id"])
            found.append((row["case_id"], row["family_id"]))
        return tuple(found)

    # The native digest includes the ordered case list. Changing row order,
    # even with the same label, is not valid evidence for that list.
    if inventory(control) != inventory(experimental):
        raise ValueError("Mismatching ordered case/family inventory")


def require_recovery_event_bound(*, recovered_tokens, eventful_positions,
                                 extra_windows, declared_windows, positions):
    """Reject impossible aggregate counts; these are necessary, not sufficient.

    Current native writer increments recovered_tokens only when extra>0 and
    mesh_winners>0. Hence each recovered token also consumes >=1 window and
    belongs to an eventful position. No per-position recovery is inferred.
    """
    values = (recovered_tokens, eventful_positions, extra_windows,
              declared_windows, positions)
    if (any(type(x) is not int for x in values)
            or not 2 <= positions <= _MAX_POSITIONS
            or not 0 <= declared_windows <= 2
            or not 0 <= eventful_positions <= positions
            or not 0 <= extra_windows <= declared_windows * positions
            or not 0 <= recovered_tokens <= min(eventful_positions, extra_windows)):
        raise ValueError("Impossible native recovery/eventful aggregate")
