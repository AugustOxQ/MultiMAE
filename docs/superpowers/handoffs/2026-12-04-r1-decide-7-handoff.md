# Handoff: r1 decide 7 queues run 3's night run at 19:00 today, watches it, writes its report and the summary of the three runs, then takes the user's reading and decision B

## Brief
- Done: both follow-up checks of run 1 ran and passed their stop signs; run 1's report holds them (a Codex recomputation agrees).
- State: run 3 never ran: a container restart on 2026-12-02 at 12:39 stopped its 19:00 launcher. It is ready: about 3.5 h, heavy.
- Next: queue run 3 at 19:00 today (Friday) or later; then its report and the half-page summary of the three runs.
- Blocked: the user's reading of runs 1 and 2 (asked, not yet given) and decision B.

> Written 2026-12-04 12:40 by r1 decide 6 (session 9b83001d-f3c1-48d6-851c-0f16a7254e92), cut on the user's word ("cut to new
> chat and continue runs") at about 200k tokens. Loop step: 3 to 4 (a small exploratory loop inside it), decision B open.
> Direction log: `docs/superpowers/direction_log.md` ("Now" is of 2026-10-26 and out of date; its update is this loop's wrap-up job).

## 1. Read in this order

1. The private state note `docs/paper/r1_ideas/notes/2026-12-02_explore_state.md`, its last two sections (updates by r1 decide 5 and 6).
2. The checks build log `docs/paper/r1_ideas/explore/20261202_c2_reader_votes/checks_build_log.md`, from "Controller's review" on.
3. Run 1's report `docs/paper/r1_ideas/reports/2026-12-02_explore_c2_reader_votes.md`: its results brief (our reading is folded away).
4. Run 3's README and night script in `docs/paper/r1_ideas/explore/20261202_c1_reading_masks/`.
5. Before run 3's report and the user-read report: `~/.claude/rules/{report-kinds,report-writing,user-read-reports}.md`,
   `~/.claude/templates/auto_report_template.md`, `results_brief.md`, `~/.claude/references/user-read-report.md`.

Skills: none.

## 2. Decided by the user, not to be reopened

- Everything in section 2 of `2026-12-02-r1-decide-6-handoff.md` (and through it, of the decide 5 handoff).
- 2026-12-04, verbatim: "cut to new chat and continue runs".

## 3. Where things stand

- Run 1, check a (the masked vote model scored per reader): stop sign not hit. Gain over the language-aware Dirichlet update:
  0.031 nats per vote at 8 shown votes, 0.042 at 16 (bar 0.010). Two explorations do not explain it away (build log).
- Run 1, check b (own caption with emotion words deleted): stop sign not hit. Gain 0.208 nats against 0.304 before (bar 0.100).
- Run 1's report: brief rewritten with both checks, claim review by a Codex recomputation (all numbers agree), committed.
- Run 2: report done earlier (decide 5). Run 3: cache and GPU smoke done (decide 5); the night run did not happen.
- The user saw the factual results of check a in chat (not our reading). Asked twice: their reading of run 1 with both checks,
  and when to read runs 1 and 2 in full (our recommendation: now, run 3 after its night run). No answer yet.

## 4. Open points for the next step

- Minor (agent): queue run 3 at 19:00 or later (Friday is a weekday: a heavy run over 1 h does not start before 19:00; it
  ends near 22:30, well before 11:00). Use a background Bash that sleeps until 19:00, then runs
  `res-queue gpu --est 4h --label r1:c1_night -- bash /project/MultiAlign/MultiMAE/docs/paper/r1_ideas/explore/20261202_c1_reading_masks/run_night.sh > /project/MultiAlign/MultiMAE/res/r1_explore/c1_reading_masks/night_run.log 2>&1`.
  Check `nvidia-smi` for foreign GPU processes first. The chat stays open until the run ends.
- Minor (agent): after run 3, the summary (`summarize.py`, last step of the night script), the controller's review of the
  numbers, the report (Codex draft, Claude's claim review; brief the drafter with each stop sign's claim direction), and the
  half-page user-read report for the three runs (in `docs/paper/r1_ideas/reports/`; checks: a haiku cold read and a sonnet
  `high` fidelity check).
- Key: the user's reading of the three runs, briefs first, our reading after; then decision B, answer first.
- Minor: run 1's report is 18.5 KB, above the about 15 KB target; trim when convenient.

## 5. Code and pitfalls

- **This repo is public until decision B.** The ideas, results and code live only in the private `docs/paper/` repo; this
  handoff names none of them. Nothing of them in this repo, in web queries or in briefs.
- A background launcher dies with a container restart. After any gap, check `res-queue status` and the run's
  `night_log.tsv` before you assume a run happened.
- Run 2's stop sign is phrased for that candidate's own claim: "not hit" means the claim survives.
- Codex: 86% of the 5-hour window left at 11:20 on 2026-12-02 (weekly 98%); check `codex-usage --room` before each job.

## 6. State at handoff

- Running: nothing (GPU and CPU idle; the GPU check passed at 12:40).
- Uncommitted here: the seven 2026-11-23 reports and the weekly drafts in `docs/reports/` (not this chat's to add before the
  repo is private). The public copy of `2026-11-23_masking_by_design.md` holds the MaskCLIP fix (the private copy is committed).
  In `docs/paper/`: nothing.
- On disk over 1 GB: run 3's image cache, 14 GB on `/data/SSD2` (disk ledger row of 2026-12-02, deferred). New and small:
  `/data/SSD2/pre_extract/artelingo28_mmae/clip_b32_{noemo,nolabel}/` (171 MB each, kept for the report). Would remove after
  the runs: `res/r1_explore/c2_reader_votes/smoke/` (with `part_b_pv_reference/`), run 3's `gpu_smoke_*` folders.
