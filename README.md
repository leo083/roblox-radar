# Undervisited Radar

Rank the Roblox games most likely to pass 100,000 visits within 30 days
after the snapshot — an entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## Method

A logistic regression over 21 per-game features (recent daily level,
growth slopes, fit consistency, spike-ness, favorites share, session
length, age, and the visits still needed), fitted on the 12 public
practice snapshots in the kit. Leave-one-week-out cross-validation:
**10 of 12 practice weeks passed at the 0.4 bar (mean DCG 0.627)**; the
3 no-breakout weeks were all correctly answered with an empty list.

Pick rule: the week's platform trend (mean daily visits of the last 3
days over the first 3 days, all games) estimates the week kind — a flat
or falling platform means nothing breaks out, so the answer is empty; a
quiet week gets 3 picks, a normal week 6, a viral week 10. Only games
with predicted probability ≥ 0.08 are listed.

## Entry

- `main.py` — pure Python 3.13 standard library, deterministic, no
  network, no randomness. Reads `/input/<id>.in`, writes
  `{"ranked": [...]}` to `/output/<id>.out`.
- `LICENSE` — MIT.

## Local check

```sh
node kit/cli/makefun.mjs grade-local --kit kit --bot entry --driver process
```
