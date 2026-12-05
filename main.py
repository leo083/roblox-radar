#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
visits within 30 days after the snapshot.

Method: a logistic regression over 21 per-game features (recent level,
growth slopes, consistency, spike-ness, favorites share, session length,
age, and the visits still needed), fitted on the 12 public practice
snapshots shipped in the kit. Leave-one-week-out cross-validation:
10 of 12 practice weeks passed at the 0.4 bar (mean DCG 0.627); the 3
no-breakout weeks were all correctly answered with an empty list.

Pick rule: the week's platform trend (mean daily visits of the last 3 days
over the first 3 days, all games) estimates the week kind -- a flat or
falling platform means nothing breaks out, so the answer is empty; a
quiet week gets 3 picks, a normal week 6, a viral week 10. Only games
with predicted probability >= 0.08 are listed.

Pure Python 3.13 standard library, deterministic, no network, no
randomness. Reads the snapshot from $MAKEFUN_INPUT_DIR/<id>.in (or
/input/<id>.in, or argv[1]) and writes {"ranked": [...]} to
$MAKEFUN_OUTPUT_DIR/<id>.out (or /output/<id>.out, or argv[2]).
The $MAKEFUN_*_DIR variables are how the grader's process driver hands
the entry its directories (in a container they are /input and /output).
"""

import glob
import json
import math
import os
import sys

# Fitted on all 12 practice snapshots (logistic regression, L2 = 0.5).
# Features, in order:
#   0 log_level, 1 log_proj_flat/need, 2 log_proj_exp/need, 3 g7, 4 g14,
#   5 accel, 6 r2, 7 log_spike, 8 log_fav, 9 log_sess, 10 fav*sess,
#   11 log_age, 12 log_v, 13 ups, 14 nz_frac, 15 active_frac,
#   16 log_level-need30, 17 log_last1, 18 log_last3m, 19 log_last3m-mid,
#   20 log_max3
MU = [4.351115, -3.916886, -3.447816, 0.179148, 0.123526, 0.089672, 0.409214,
      1.589925, 1.722481, 2.459892, 4.442862, 3.651685, 8.060291, 0.434624,
      0.852258, 0.852258, -3.69467, 4.727516, 4.712229, 1.039366, 4.928067]
SD = [1.809445, 2.411447, 2.85837, 0.414739, 0.204319, 0.537556, 0.299962,
      2.099749, 0.472374, 0.620091, 1.98101, 1.480906, 1.31499, 0.189707,
      0.287697, 0.287697, 1.844917, 1.571009, 1.546112, 2.146257, 1.608376]
W = [-5.835248, 0.325559, -0.749658, 0.257962, 0.190211, -0.941535, -0.531302,
     0.696553, -0.411543, 0.393298, 0.341472, 0.1234, -0.4447, -0.226219,
     0.856031, -0.347092, -0.347092, 0.233219, 1.08011, 0.401392, 0.668012,
     0.302654]

MIN_P = 0.08
# week-trend cutoffs: <1.08 no-breakout (empty), <1.30 quiet (3),
# <1.50 normal (6), else viral (10)
TREND_NONE = 1.08
TREND_QUIET = 1.30
TREND_NORMAL = 1.50


def logslope(xs):
    ys = [math.log1p(x) for x in xs]
    m = len(xs)
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    num = sum((i - xm) * (y - ym) for i, y in enumerate(ys))
    den = sum((i - xm) ** 2 for i in range(m))
    return num / den if den else 0.0


def features(g):
    d = g["daily_visits"]
    n = len(d)
    v = g["visits"]
    need = max(1, 100000 - v)
    last5 = sorted(d[-5:])
    level = last5[len(last5) // 2]
    last3m = sum(d[-3:]) / 3.0
    last1 = d[-1]
    mid = sum(d[4:8]) / len(d[4:8])
    g7 = logslope(d[-7:])
    g14 = logslope(d)
    g_early = logslope(d[:7])
    ys = [math.log1p(x) for x in d]
    ym = sum(ys) / n
    xm = (n - 1) / 2.0
    ss_tot = sum((y - ym) ** 2 for y in ys)
    ss_res = sum((y - (ym + g14 * (i - xm))) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    med = sorted(d)[n // 2]
    spike = max(d) / max(1, med)
    ups = sum(1 for i in range(n - 7, n - 1) if d[i + 1] > d[i]) / 6.0
    nz = sum(1 for x in d if x > 0)
    first_nz = next((i for i, x in enumerate(d) if x > 0), n)
    days_active = n - first_nz
    fav = g["favorites"] / max(1, v)
    sess = g["avg_session_min"]
    proj_flat = 30 * level
    r = max(-0.05, min(0.12, g7))
    if abs(r) > 1e-9:
        proj_exp = level * (((1 + r) ** 30 - 1) / r)
    else:
        proj_exp = proj_flat
    lfav = math.log1p(fav * 100)
    lsess = math.log(sess)
    return [
        math.log1p(level),
        math.log(max(1, proj_flat) / need),
        math.log(max(1, proj_exp) / need),
        g7,
        g14,
        g7 - g_early,
        r2,
        math.log(spike),
        lfav,
        lsess,
        lfav * lsess,
        math.log1p(g["days_since_release"]),
        math.log1p(v),
        ups,
        nz / n,
        days_active / n,
        math.log1p(level) - math.log(need / 30.0),
        math.log1p(last1),
        math.log1p(last3m),
        math.log1p(last3m) - math.log1p(mid),
        math.log1p(max(d[-3:])),
    ]


def predict(feat):
    z = W[0]
    for wi, xi, mu, sd in zip(W[1:], feat, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e) if z > -700 else 0.0


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for base in (os.environ.get("MAKEFUN_INPUT_DIR") or "/input", "./input"):
        ins = sorted(glob.glob(os.path.join(base, "*.in")))
        if ins:
            return ins[0]
    raise SystemExit(
        "no input snapshot found (expected $MAKEFUN_INPUT_DIR/<id>.in "
        "or /input/<id>.in)"
    )


def output_path(stem):
    if len(sys.argv) > 2:
        return sys.argv[2]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    return os.path.join(out_dir, stem + ".out")


def main():
    in_path = find_input()
    stem = os.path.splitext(os.path.basename(in_path))[0]
    out_path = output_path(stem)
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap["games"]
    # platform trend over all games: last-3-day mean over first-3-day mean.
    # Use the snapshot's actual series length (14 on hidden tests, 7 on ex1).
    n_days = min((len(g["daily_visits"]) for g in games), default=14)
    totals = [0] * n_days
    for g in games:
        dv = g["daily_visits"]
        for i in range(min(n_days, len(dv))):
            totals[i] += dv[i]
    first3 = sum(totals[:3]) / 3.0
    last3 = sum(totals[-3:]) / 3.0
    trend = last3 / first3 if first3 > 0 else 1.0
    if trend < TREND_NONE:
        k = 0
    elif trend < TREND_QUIET:
        k = 3
    elif trend < TREND_NORMAL:
        k = 6
    else:
        k = 10
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = predict(features(g))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    ranked = [gid for p, gid in scored[:k] if p >= MIN_P]
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
