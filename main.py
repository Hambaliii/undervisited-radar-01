#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25000).

Model: 12 snapshot-only features per eligible game -> logistic regression
(fitted offline on the 12 public practice snapshots; constants embedded
below) -> Platt-style calibration -> adaptive pick count by expected score.

Usage: main.py [input_path output_path]
  No args: discover the single *.in file under /input, write
  /output/<id>.out. Pure stdlib, no network, deterministic.
  /input discovery: the *.in files are sorted lexicographically and the
  first one is used, so the choice is deterministic even if several
  .in files are present (the pack normally mounts exactly one)."""

import json
import math
import os
import sys

import json
import math
import os
import sys

# --- Fitted constants (from the builder's own fit on p01..p12) -------------
# Logistic regression, standardized features, gradient descent (L2 1.0,
# lr 0.5, 300 iters, positive-class weight n/(2*n_pos), negative-class
# weight 1.0, intercept init log(pos/neg)).
# Calibration: calibrated_p = sigmoid(z - 3.0).
MU = [4.074081822407095, 4.7122287438902815, 0.004491924345525365,
      0.7409964731083395, 0.3038746537254008, 0.2939228921329635,
      0.05246721000601697, 0.6949354838709677, 3.6516849955654793,
      8.06029058782559, 0.8522580645161291, 1.2361409386922013]
SD = [1.917731508263247, 1.5461124279882392, 0.07132851032379556,
      1.868003207639868, 0.3765411296463428, 0.3485173281943095,
      0.029846974926636682, 0.38740678536009854, 1.4809064955449678,
      1.3149902098839392, 0.2876971381497694, 0.21216732530204657]
W = [0.7329885630791823, 1.069111081680163, 1.0140629154047025,
     -0.6665312411541516, -1.1368633457709503, 0.8014391508959819,
     0.5654311831489339, 0.32680764612171564, -0.8004395316303506,
     0.34114507172594993, -1.1463744700506853, 0.7517511963930186]
B = -3.334932602927201

PLATT_SHIFT = 3.0        # calibrated_p = sigmoid(z - PLATT_SHIFT)
ELIGIBLE_VISITS = 25000
MAX_PICKS = 10
GATE_P = 0.30            # empty-list gate: top p < GATE_P and drift < GATE_DRIFT
GATE_DRIFT = 1.05


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def platform_drift(games):
    """Mean total daily visits of ALL games, last 7 days / first 7 days."""
    first7 = 0.0
    last7 = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        first7 += sum(d[:7])
        last7 += sum(d[-7:])
    if first7 == 0:
        return 1.0
    return last7 / first7


def features(g, drift):
    """The 12 snapshot-only features for one game.

    "Series median" is the median over the full daily_visits series as
    given (including zeros). Zeros are kept in the median on purpose:
    a game that only started seeing traffic in the last few days must
    not look like a steady performer, so its median stays low and the
    spike/recency ratios stay honest. Divisions by the median use
    max(median, 1): with a median of 0 the ratio would be undefined,
    and a median below 1 would inflate a single visit into a huge
    ratio; flooring at 1 keeps those ratios bounded and comparable.
    Winsorizing caps each day at 3x the median: a single viral day
    (up to 20x the median in the practice data) must not dominate the
    trend or the last-7 median, while a 3x cap still lets a genuine
    2-3x level shift through; if the median is 0 no capping is
    applied, because any positive cap would be 0 and would erase the
    only signal a brand-new game has. "First week" = days 1-7,
    "second week" = days 8-14; for a short (7-day) series the second
    week is empty and its median is 0. Feature 11 divides by the
    actual series length.
    """
    d = g.get("daily_visits") or []
    n = len(d)
    med = _median(d)
    med_g = max(med, 1.0)
    if med > 0:
        cap = 3.0 * med
        w = [min(v, cap) for v in d]
    else:
        w = list(d)

    # 1. log1p of the median of the winsorized last-7 daily visits.
    f1 = math.log1p(_median(w[-7:]))
    # 2. log1p of the mean of the last 3 daily visits (raw).
    last3 = d[-3:]
    f2 = math.log1p(sum(last3) / len(last3)) if last3 else 0.0
    # 3. Winsorized log-slope: least-squares slope of log(daily) vs day
    #    index on the winsorized series, positive days only; 0 if fewer
    #    than 3 positive days. Computed over the FIRST 7 days (the launch
    #    week): the full-series slope is dominated by 3-point noise on
    #    brand-new games (only 3-4 positive days, all at the end), whose
    #    standardized slopes reach +4 SD and drive false-positive top
    #    picks on nothing-weeks. The first week is the stable trend
    #    window; recent momentum is already carried by F1/F2/F6. This
    #    is deliberately not the last-7 slope either: the last week is
    #    where a breakout's spike lands, and a slope there would just
    #    re-measure the spike F5/F6 already capture.
    pts = [(i, math.log(v)) for i, v in enumerate(w[:7]) if v > 0]
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        f3 = num / den if den > 0 else 0.0
    else:
        f3 = 0.0
    # 4. log((median second-week daily + 1) / (median first-week daily + 1)).
    f4 = math.log((_median(d[7:14]) + 1.0) / (_median(d[:7]) + 1.0))
    # 5. Spike ratio: max daily / series median, capped at 20, / 20.
    f5 = (min(max(d) / med_g, 20.0) / 20.0) if d else 0.0
    # 6. Recency ratio: last day / series median, capped at 10, / 10.
    f6 = (min(d[-1] / med_g, 10.0) / 10.0) if d else 0.0
    # 7. Favorites rate.
    visits = g.get("visits", 0) or 0
    f7 = (g.get("favorites", 0) / visits) if visits > 0 else 0.0
    # 8. Session length.
    f8 = (g.get("avg_session_min", 0) or 0) / 20.0
    # 9. log1p(days_since_release). 10. log1p(visits).
    f9 = math.log1p(g.get("days_since_release", 0) or 0)
    f10 = math.log1p(visits)
    # 11. Share of nonzero days.
    f11 = (sum(1 for v in d if v > 0) / n) if n else 0.0
    # 12. Platform drift (same for every game in the snapshot).
    f12 = drift
    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12]


def calibrated_probs(snapshot, mu=MU, sd=SD, w=W, b=B):
    """Return (ranked [(game_id, calibrated_p)] desc, drift).

    Ranking is by calibrated_p descending; ties break on game id so the
    order is deterministic.
    """
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if (g.get("visits", 0) or 0) >= ELIGIBLE_VISITS:
            continue
        feats = features(g, drift)
        z = b
        for j in range(12):
            z += w[j] * (feats[j] - mu[j]) / sd[j]
        p = _sigmoid(z - PLATT_SHIFT)
        scored.append((g["id"], p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return scored, drift


def _rank_weights(k):
    return [1.0 / math.log2(i + 1) for i in range(1, k + 1)]


def choose_picks(scored, drift):
    """Adaptive pick count by expected score. Returns a list of game ids."""
    if not scored:
        return []
    top_p = scored[0][1]
    if top_p < GATE_P and drift < GATE_DRIFT:
        return []
    ps = [p for _, p in scored]
    exp_b = min(sum(ps), float(MAX_PICKS))
    ceil_eb = int(math.ceil(exp_b))
    wts = _rank_weights(MAX_PICKS)
    # P(no breakout at all) over ALL eligible games, not just the top
    # 10: the k=0 option must be scored against the whole candidate
    # pool, because a game ranked 11th could still be the breakout and
    # picking nothing only wins if none of them breaks out. Using only
    # the top 10 would understate P(none) and bias the choice toward
    # picking when the honest expected score says stay out.
    log_none = 0.0
    for p in ps:
        log_none += math.log1p(-p)
    p_none = math.exp(log_none)
    best_k = 0
    best_score = p_none
    for k in range(1, MAX_PICKS + 1):
        num = sum(wts[i] * ps[i] for i in range(min(k, len(ps))))
        den = sum(wts[:max(k, ceil_eb)])
        score = num / den if den > 0 else 0.0
        if score > best_score:
            best_score = score
            best_k = k
    return [gid for gid, _ in scored[:best_k]]


def rank_games(snapshot, mu=MU, sd=SD, w=W, b=B):
    """Full pipeline: snapshot dict -> list of picked game ids."""
    scored, drift = calibrated_probs(snapshot, mu, sd, w, b)
    return choose_picks(scored, drift)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path, out_path = argv[1], None
    else:
        # Deterministic discovery: sort the *.in names and take the
        # first. The pack normally mounts exactly one file; if several
        # are present this rule fixes which one is read instead of
        # depending on directory order.
        inputs = sorted(
            f for f in os.listdir("/input") if f.endswith(".in")
        )
        if not inputs:
            raise SystemExit("no .in file found under /input")
        in_path = os.path.join("/input", inputs[0])
        out_path = None
    if out_path is None:
        base = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", base + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_games(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
