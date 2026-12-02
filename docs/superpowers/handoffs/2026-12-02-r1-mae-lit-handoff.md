# Handoff: r1 mae lit settles with the user the scope of a newest literature search on multimodal masked autoencoders, then runs it

## Brief
- Done: nothing yet for this search; earlier notes on masked models exist (latest 2026-11-23).
- State: decision B of r1 open; the user asked for the newest literature on multimodal masked autoencoders.
- Next: settle the search's scope with the user (section 4), then run it from the earlier notes onward.
- Blocked: nothing; the chat needs the user.

> Written 2026-12-02 by r1 decide 4 (session 46405f28-64a9-4bad-9c53-96f1d704b553), a side chat at the user's request; r1 decide 4 stays open. Loop step: 3 (gain knowledge), before decision B.

## 1. Read in this order

1. Section 2: the user's request.
2. `~/.claude/rules/research-loop.md`, step 3 (how a literature check runs: earlier notes first, then the model and depth, said in one line).
3. The earlier notes, to start from them and not repeat their searches: `docs/reports/literature/2026-11-23_masking_by_design.md` (untracked here; a copy is in the private `docs/paper/r1_ideas/reports/`; sections 1 to 6 are the field families, section 9 the search record), `2026-10-26_masking_under_augmentation.md`, `2026-10-26_masked_subspace_pvse.md`, `2026-10-06_masked_decoder_readings_review.md`, `2026-10-03_lever_review.md`.
4. For the context of decision B: `docs/superpowers/handoffs/2026-11-23-r1-decide-4-handoff.md` and the private note `docs/paper/r1_ideas/notes/synthesis_candidates.md`.

Skills: none. The `deep-research` agent does the search.

## 2. Decided by the user, not to be reopened

- 2026-12-02, after the weekly meeting, three points in this order: (1) a survey paper on image polysemy as a new private project (done: `/project/PolysemySurvey`, its own workspace); (2) "A newest literature search about multimodal MAE", whose scope "we settle in a new chat in this workspace" (this chat); (3) an exploratory run of some of the candidates, after this search (r1 decide 4).
- Earlier decisions of r1: `docs/superpowers/handoffs/2026-11-23-r1-decide-4-handoff.md`, section 2.

## 3. Where things stand

- The last search on masked models closed on 2026-11-23. A newer search adds most on work since then, and on what the earlier ones did not cover.
- The search may feed both decision B of r1 and the related-work part of the survey project (`/project/PolysemySurvey`); ask the user whether the report is shared with it.

## 4. Open points for the next step

Key, answer-first (the user answers first, with one line of why, before our recommendation):

- **What "multimodal MAE" covers:** masked image and text modelling in vision-language pre-training and fine-tuning; masked (discrete) diffusion vision-language models; masked modelling inside CLIP-style dual encoders; video, audio or 3D too?
- **Time window and depth:** only 2025 to now, or a full map with the classic anchors; standard depth on Sonnet, or deep on Opus (Fable only if the user names it for this job).
- **The purpose:** a field map, a novelty check of the r1 candidates, related work for a paper, or several of these. A novelty check names unpublished ideas, so its text goes only to the private `docs/paper/`.

## 5. Code and pitfalls

- **This repo is public until decision B.** A report that names r1's candidate ideas goes to `docs/paper/r1_ideas/` (private repo), not `docs/reports/`. A field-only report may go to `docs/reports/literature/` with its index row.
- No project name, user name or unpublished idea in any web query.
- The seven untracked reports of 2026-11-23 and the weekly drafts in `docs/reports/` are not this chat's: do not add, move or index them.

## 6. State at handoff

- Running: nothing.
- Uncommitted: the files of section 5's last line (not this chat's).
- On disk over 1 GB: unchanged since 2026-10-26.
