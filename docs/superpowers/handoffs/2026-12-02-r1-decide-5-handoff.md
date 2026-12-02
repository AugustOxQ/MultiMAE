# Handoff: r1 decide 5 finishes the three exploratory runs of r1's candidate ideas (the third runs tonight), writes their reports, then takes decision B with the user

## Brief
- Done: two of three exploratory runs; both hit or miss their pre-set stop signs clearly (numbers in the private state note).
- State: the third run is built and smoke-tested on CPU, not yet run; its image cache and GPU smoke come first.
- Next: cache, GPU smoke, night run from 19:00 (done by 11:00); then reports, then decision B.
- Blocked: nothing.

> Written 2026-12-02 09:20 by r1 decide 4 (session 46405f28-64a9-4bad-9c53-96f1d704b553), cut at 200k tokens of context.
> Loop step: 3 to 4 (small exploratory loop inside it), decision B open. Direction log: `docs/superpowers/direction_log.md`
> ("Now" is of 2026-10-26 and out of date; its update is this loop's wrap-up job).

## 1. Read in this order

1. The private state note: `docs/paper/r1_ideas/notes/2026-12-02_explore_state.md` (in the private repo `docs/paper/`,
   gitignored here). It holds the results so far, the review notes and the exact next steps.
2. The private design note beside it: `2026-12-02_explore_design.md` (the three runs, their stop signs).
3. The code folders it names (`docs/paper/r1_ideas/explore/20261202_*`), each with a README; for the third run, its README
   and `run_night.sh` before any launch.
4. For decision B and what stays open in this loop: `docs/superpowers/handoffs/2026-11-23-r1-decide-4-handoff.md`,
   sections 2 and 4, and the private `docs/paper/r1_ideas/notes/synthesis_candidates.md` (its end: the user's answers).
5. Before the reports: `~/.claude/rules/{report-kinds,report-writing,user-read-reports}.md`,
   `~/.claude/templates/auto_report_template.md` and `results_brief.md`.

Skills: none.

## 2. Decided by the user, not to be reopened

- 2026-12-02, after the weekly meeting, three points in this order: a new private survey project (done:
  `/project/PolysemySurvey`); a newest literature search on multimodal masked autoencoders (chat "r1 mae lit", this
  workspace); exploratory runs of some candidates (this chat).
- 2026-12-02, verbatim: "a. yes as 2-3-1 order / b. design now and run local / c. yes for now": the cheapest first test of
  each of the top three candidates, in the order 2, 3, 1; designed in chat and run on the local 3090 (the DAS6 node is
  reserved only after decision B); these runs replace the paper evaluation of the six candidates for now (its brief,
  `.scratch/r1_round2/wave3_brief.md`, stays on hold).
- Earlier decisions of r1: the 2026-11-23 handoff, section 2, and the private notes (MultiMAE goes private right after
  decision B and before the spec; IMP is not test data; the node is reserved only after decision B).

## 3. Where things stand

- The stop signs were pre-set in the design and stay as they are (agent default; the user was asked and did not answer).
- Runs 1 and 2 are done: one stop sign hit, one not hit; the numbers are only in the private note (they name the ideas).
- Run 3 is built (CPU smoke and unit checks passed); no GPU path is tested yet.
- One part of run 1 (CPU) may still be running at the cut; its output goes to its log in `res/r1_explore/`.

## 4. Open points for the next step

- Minor (agent): the run-3 order in the state note: cache, GPU smoke, night run from 19:00 with the estimate from the smoke.
- Key, after the reports: decision B (which idea), answer-first, with the user's reading of the three results first
  (decision C style: show the results briefs without our reading, ask for theirs, then show ours).

## 5. Code and pitfalls

- **This repo is public until decision B.** Results, reports and code of the runs name unpublished ideas: they live only in
  `docs/paper/` (its own private repo; commit and push there). Nothing of them in this repo, in web queries or in briefs.
- The worker scripts were reviewed by the controller, not by a second agent; the state note lists the review notes.
- Weekday rule: a heavy GPU run over 1 hour does not run 10:00 to 19:00; the night run ends by 11:00.
- The seven untracked reports of 2026-11-23 and the weekly drafts in `docs/reports/` are not this chat's to add or index
  before the repo is private.

## 6. State at handoff

- Running: possibly the CPU job `r1:c2_part_c` (check `res-queue status`); nothing else.
- Uncommitted here: the files of section 5's last line (not this chat's). In `docs/paper/`: nothing.
- On disk over 1 GB: nothing new yet; run 3's image cache will add about 15 GB on `/data/SSD2` (disk ledger entry then).
