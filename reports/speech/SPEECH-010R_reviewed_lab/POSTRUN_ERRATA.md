# SPEECH-010R completion-row serialization erratum

All planned SPEECH-010R experiment records were durably captured: 12 primary seeds, two challenge seeds, A_summary, paired_summary, and the recurrent-only and zero-sensitivity controls. The launcher process then failed while appending the final job COMPLETE row because one NumPy boolean value was passed to json.dumps without conversion to a native bool.

This is a final telemetry serialization defect. It does not invalidate or erase the already saved numerical records, but the launch ledger correctly reports exit code 1 and no COMPLETE record. The raw JSONL includes the error traceback. No retry was made because the single model-job allowance was consumed.

The post-run summary independently parses the append-only JSONL and reports the measured completion. The supplied runner and package sources are preserved unchanged. No model job was run after this error.
