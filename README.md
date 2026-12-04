[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hambaliii/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hambaliii/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A calibrated breakout forecaster for Roblox games under 25,000 visits: it reads
one snapshot of game records and ranks the titles most likely to pass 100,000
visits within the 30 days after the snapshot.

The forecaster is a 12-feature logistic regression (robust medians and
winsorized growth slopes, so one-day spikes cannot inflate a game) with a
calibration shift, an expected-score pick count (0–10 picks, so quiet weeks
stay short and viral weeks go long), and an empty-list gate for weeks where
nothing breaks out. It is fitted on the 12 public practice snapshots and ships
its fitted constants inside `main.py`; at run time it reads only the snapshot.

## Run

```sh
python3 main.py
```

Per test case the grader mounts the snapshot at `/input/<id>.in` and reads the
answer at `/output/<id>.out` (JSON `{"ranked": ["g123", ...]}`, at most 10
eligible game ids). Python 3.13, standard library only, deterministic, under
2 seconds per case.
