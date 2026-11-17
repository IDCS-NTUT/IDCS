# d_N3_cap3 offline candidate and qualification

Base: r167 8b6332c5 plus intended laptop integration b44913ee. Installed r167
is untouched. probationAge remains 2; NvDCF maxShadowTrackingAge remains 120.
The global NvDCF probation/shadow-age controls cannot express three observed
detector associations plus an OR of per-track age and last detector confidence.
Raising global probation loses true boxes in saved evidence. A small publication
gate therefore runs after native/shadow deduplication, before selection and OSD.
It consumes detector-match metadata only, never SIM truth. No new tracker.

First published age is 3, consistent with baseline probation 2 and the scorer.
An ID must accumulate three published detector associations before any coast;
while age<15 OR last associated confidence<0.4, allow missed frames 1..3.
Other tracks allow 1..120, inclusive. The candidate corrects the old generic
exclusive boundary only when the new gate is present; legacy callers preserve
their contract. A tracker confidence floor still applies. Hidden coasts update
history. Absent IDs, source/processing changes, and reversed/repeated frame IDs
forget evidence. Association count saturates at 3 and memory is bounded by the
current metadata batch. Cold-start tracks with unknown internal history must
re-establish detector evidence. Sparse saved histories remain conservatively
censored in the scorer and cannot reconstruct that startup behaviour.
ROI-owned snapshots bypass this detector gate; ordinary detector mode uses it.

## Tomorrow, after Pi recovery: SIM qualification only

1. Capture fresh host manifests/source and asset seals, rendered unit/config
   differences, running owners, clock health, rollback artifacts and source hashes.
   Use the intended laptop PC role if it has passed its cold-start prerequisites.
   Prepare a fresh sealed plan with all required hosts. Never reuse candidate6.
2. Run affected deterministic source-reset, publication, detector-loss, selector
   and ROI contracts, then native config/property/load smoke on Jetson. No real
   bus, serial permission, HIL mode or motor service. Preserve the wiring hold.
3. Compare r167 and candidate on identical saved-seed Fast/Swarm SIM scenarios,
   exact frame/source identity joins, same model/config, clocks and return route.
   Capture startup first 15 frames, steady 30 s windows, 30 s Swarm following,
   detector-miss/reassociation and mode/source transitions, plus a 30 min soak.
   Apply the established age gate/thresholds to startup and steady windows;
   report distributions and maxima, missing joins and sample counts, PC and Pi.
4. Score Swarm with truth only after publication: coverage, loss gaps, ID switches,
   selected-target availability/following, extra unmatched boxes and coasts vs
   r167. Also count raw detector extras separately. Saved prediction: 11 fewer
   r165 extras, 1 r167, 2 CUDA Swarm, 1 PVA Swarm; zero true-box/coverage loss,
   Fast unchanged. This is a hypothesis, not live acceptance.
5. Repeat ROI seed/track/loss/reselect and return-to-detector checks: gate must
   leave ROI publication/following and ROI OSD unchanged. Capture no-target and
   stale-source cases: no repeated/stale inference publication, stale video or
   black return frames. Decode retained captures, score black/corrupt frames,
   verify return identity and post-loss IDR resync using existing tools.
6. Follow deployments/handoff/codex-qualification-policy.md: harness failure ->
   fix/repeat only failed check; contained product fix -> affected tests + smoke
   and age gate; real crash/stall/stale/age/safety fault -> rollback. Count known
   isolated extras separately. No hardware acceptance from SIM.

No partial stage is attempted: resident_cutover requires fresh sealed captures
of all required hosts, and the Pi/laptop are unavailable. This candidate is
source-ready for tomorrow, with offline evidence under tonight2-20261117.
