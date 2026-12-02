# Results

Records are immutable and versioned by run ID. The source record copied here retains its original content. Generated run records are emitted to this directory by the experiment CLI.

Verification command output is retained under `results/vv/` with a companion JSON record containing the command, environment, code hashes, and measured test results. Failed setup attempts remain recorded separately from successful verification runs.
