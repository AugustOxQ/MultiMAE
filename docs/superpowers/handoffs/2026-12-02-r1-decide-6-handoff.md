# Handoff: r1 decide 6 reviews and runs two follow-up checks of run 1, queues run 3's night run at 19:00, then takes the user's reading and decision B

## Brief
- Done: run 3's image cache and GPU smoke; reports of runs 1 and 2; code of two follow-up checks of run 1.
- State: run 3 ready, about 3.5 h, heavy; NOT queued. The two checks are built and CPU-smoked, not reviewed, not run.
- Next: review and run both checks (light, today); queue run 3 at 19:00; reports; then the user's reading and decision B.
- Blocked: the user's reading of runs 1 and 2 waits for the two checks.

> Written 2026-12-02 09:45 by r1 decide 5 (session fd617129-b51d-485e-a9ed-617bc5a6734b), cut at 200k tokens of context.
> Loop step: 3 to 4 (small exploratory loop inside it), decision B open. Direction log: `docs/superpowers/direction_log.md`
> ("Now" is of 2026-10-26 and out of date; its update is this loop's wrap-up job).

## 1. Read in this order

1. The private state note: `docs/paper/r1_ideas/notes/2026-12-02_explore_state.md`, its last section "Update by r1 decide 5".
2. The private design note `2026-12-02_explore_design.md` beside it: the last section (the two checks and their stop signs).
3. The checks' build log `checks_build_log.md` in run 1's code folder (the state note names it), then the diff of the check code:
   `git -C docs/paper show 4525b34 --stat`. The README sections "Check a" and "Check b" there hold the commands.
4. Before the run 3 report and the user-read report: `~/.claude/rules/{report-kinds,report-writing,user-read-reports}.md`,
   `~/.claude/templates/auto_report_template.md`, `results_brief.md`, `~/.claude/references/user-read-report.md`.

Skills: none.

## 2. Decided by the user, not to be reopened

- Everything in section 2 of `2026-12-02-r1-decide-5-handoff.md`.
- 2026-12-02, verbatim: "1. yes, do them now and leave the heavy one till 19:00. 2. keeping them": run the two follow-up checks of
  run 1 now, before the user's reading; run 3 (heavy) from 19:00; keep the stop signs the agent proposed (user, after seeing the
  recommendation). Recorded in the private design note, last section.

## 3. Where things stand

- Run 3: cache `/data/SSD2/pre_extract/coco_train2014_mmae/uint8_224/` (14 GB, five rows per split equal a fresh load). GPU smoke:
  all steps exit 0; 9.3 steps/s for arm a (12,000 steps in about 22 min); whole run about 3.5 h; median 285 W, so heavy.
- Runs 1 and 2: auto reports in `docs/paper/r1_ideas/reports/2026-12-02_explore_*.md`, claim review done (key numbers recomputed from the raw files). The user has seen the briefs without our reading (in chat); their
  reading is not given yet. The user-read report for the three runs is not written yet.
- The two checks: built by Codex (check a) and a Sonnet worker (check b); each CPU smoke passed; the controller did not review
  the code yet.

## 4. Open points for the next step

- Minor (agent): review both check diffs (controller's diff read; verdict code, so read the scoring and the stop sign closely).
  Check b's word list has three groups marked "borderline" (the build log names them): decide, say why in the log, then freeze
  the list (commit) before the full run.
- Minor (agent): run check a (GPU, `--short`, minutes) and check b (encode on GPU `--short`, then part c on CPU, about 55 min each;
  the two part c runs fit two CPU slots in parallel). Commands: the README sections.
- Minor (agent): at 19:00 or later, queue run 3: `res-queue gpu --est 4h --label r1:c1_night -- bash <run 3's folder>/run_night.sh`
  (the folder is in the state note; run in the background; it must end by 11:00; at about 3.5 h it ends near 22:30). Watch it;
  the chat stays open until it ends.
- Then: add the checks to run 1's report, write run 3's report and the half-page user-read report for the three runs.
- Key: the user's reading of the three results (decision C style: the briefs without our reading first), then decision B
  answer-first.

## 5. Code and pitfalls

- **This repo is public until decision B.** The ideas, results and code live only in the private `docs/paper/` repo; this
  handoff names none of them. Nothing of them in this repo, in web queries or in briefs.
- Run 2's stop sign is phrased for that candidate's own claim: "not hit" means the claim survives. The Codex draft read it the
  other way; the report is fixed. Brief report drafters with the claim's direction.
- Codex room for implementer jobs: one at a time (each needs 80% of the 5-hour window; reset 14:11).
- Weekday rule: a heavy GPU run over 1 hour does not run 10:00 to 19:00; the night run ends by 11:00.
- The seven untracked reports of 2026-11-23 and the weekly drafts in `docs/reports/` are not this chat's to add or index before
  the repo is private.

## 6. State at handoff

- Running: nothing (the 19:00 launch that r1 decide 5 had scheduled was stopped; the next chat queues it).
- Uncommitted here: the files of section 5's last line (not this chat's). In `docs/paper/`: nothing.
- On disk over 1 GB: run 3's image cache, 14 GB on `/data/SSD2` (disk ledger row of 2026-12-02, deferred). Small smoke folders
  under `res/r1_explore/*/smoke/` and run 3's `gpu_smoke_*` folders (about 1.2 GB together): would remove after
  the runs.
