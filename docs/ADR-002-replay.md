# 002 · Preserve what was knowable at issue time

**Decision.** Keep a 46-second moving history and one earlier checkpoint. Match a synthetic reading by gauge and sample tick. Reject contradictory retransmissions before committing a batch. Ignore exact repeats and count stale arrivals.

**Reason.** Applying a late reading at the receipt time would treat an earlier position as current. Restoring the checkpoint before the earliest affected tick allows both gauges at that tick to be processed exactly once. Replaying a batch once also avoids rebuilding the same suffix for every delayed sample.

**Reproducibility.** Order instruments consistently within a tick. Derive the random stream from the experiment seed and tick index. A replay uses the same draws as a fresh chronological pass. Publish a new frame while keeping historical frames unchanged.

**Boundaries.** The active replay state is bounded by the time window. The fixed-size simulator keeps the full input schedule and report for the dashboard. Worst-case replay work scales with the retained ticks times particle count. A packet beyond the horizon never enters the study. The [replay tests](../tests/test_replay.py) compare final particles, weights and Kalman results against a chronological pass over exactly the received samples.
