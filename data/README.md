# Data

This repository does **not** ship recordings from a real athlete.

The `training-load-dashboard demo` command invents a 16-week endurance diary
in memory (`SYNTH-01`, January–April 2026) and writes copies into `results/`:

- `synthetic_profile.csv` — fictional heart-rate rest and maximum used for TRIMP
- `synthetic_sessions.csv` — session duration, CR-10 RPE, heart-rate, and Edwards zones
- `synthetic_recovery.csv` — daily resting HR, rMSSD, sleep, and wellness

Every row is tagged `data_source=synthetic-demo`. The recovery series are
constructed to co-vary with recent load so the dashboard has something to
plot; they are not a physiological model.

To compute the same metrics on your own diary, use
`training-load-dashboard compute` with the CSV columns documented in the
root README. Do not commit identifiable athlete data to a public fork.
