# training-load-dashboard

Compute **session training load**, **acute/chronic load ratios**, **Foster monotony and strain**, and a **Banister fitness–fatigue** series from a training diary, then write a local static dashboard (PNG figures plus a single HTML file). No server is required.

The numbers and figures below come from `training-load-dashboard demo` on a bundled 16-week **synthetic** endurance diary. That diary is invented. It is not a recording from a real athlete.

<p>
  <img src="figures/daily_load.png" alt="Daily sRPE bars with Edwards and Banister TRIMP on a second axis" width="900">
</p>

## Quick start

Python 3.10 or later. No dataset download is required:

```bash
git clone https://github.com/liuzijunnn-ops/training-load-dashboard.git
cd training-load-dashboard
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
training-load-dashboard demo        # also: python -m training_load_dashboard demo
pytest
```

The demo writes `figures/*.png`, `results/dashboard.html`, and CSV/Markdown tables. Open the HTML file in a browser; it only references the local PNGs. GitHub Actions runs `pytest` and `training-load-dashboard demo` on Python 3.10 and 3.12.

To compute the same metrics on your own diary:

```bash
training-load-dashboard compute \
  --sessions path/to/sessions.csv \
  --daily path/to/recovery.csv \
  --profile path/to/profile.csv
```

Session CSV columns: `date`, `duration_min`, `rpe` (Foster CR-10, 0–10). Optional: `hr_avg`, `z1_min`…`z5_min` (minutes in Edwards zones), `session_type`. Profile CSV (one row): `sex` (`male` or `female`), `hr_rest`, `hr_max`. Daily recovery CSV: `date`, and optionally `rhr_bpm`, `rmssd_ms`, `sleep_h`, `wellness`. Missing TRIMP inputs are left as NaN; sRPE-only diaries still produce monotony, ACWR alternatives, and the Banister series.

## Problem

Coaches and researchers routinely collapse a week of sessions into a few load and recovery numbers: how hard was today, how does this week compare with the last month, is the week too monotonous, and where is the athlete in a fitness–fatigue sense? This repository implements the standard published formulae for those questions, puts the caveats next to the plots — especially for the acute:chronic workload ratio — and keeps the whole path offline and testable.

## Methods

Daily load is the sum of session scores on that calendar day. Rest days enter as 0, which matters for monotony and for rolling windows.

### Foster session-RPE

> Foster, C. (1998). Monitoring training in athletes with reference to overtraining syndrome. *Medicine & Science in Sports & Exercise, 30*(7), 1164–1168. https://doi.org/10.1097/00005768-199807000-00023

sRPE (arbitrary units) = CR-10 rating × duration in minutes. This is the primary daily-load series used for monotony, strain, ACWR alternatives, and the Banister model in the demo.

### Banister TRIMP and Edwards TRIMP

> Banister, E. W. (1991). Modeling elite athletic performance. In J. D. MacDougall, H. A. Wenger, & H. J. Green (Eds.), *Physiological Testing of the High-Performance Athlete* (2nd ed., pp. 403–424). Human Kinetics.

> Edwards, S. (1993). *The Heart Rate Monitor Book*. Polar Electro.

Banister TRIMP = *T* × ΔHR × *a* × exp(*b* × ΔHR), where *T* is duration in minutes, ΔHR = (HR_ex − HR_rest) / (HR_max − HR_rest), and (*a*, *b*) are 0.64, 1.92 for males and 0.86, 1.67 for females. The demo uses session-average heart rate, which under-represents interval work relative to a beat-by-beat calculation.

Edwards TRIMP = Σ (zone number × minutes in that zone), with five bands of % HR_max: 50–60, 60–70, 70–80, 80–90, and 90–100 (weights 1–5). Time below 50% HR_max does not contribute.

### Acute and chronic load, and why ACWR is not a gold standard

Coupled ACWR is the 7-day rolling mean of daily sRPE divided by the 28-day rolling mean. The acute window sits inside the chronic window, so the two sides of the ratio are mathematically coupled (the last 7 days appear in both). Uncoupled ACWR uses the 28 days *before* the acute window, so the windows do not overlap. An EWMA alternative (Williams et al., 2017) replaces both windows with exponential moving averages, λ = 2 / (*N* + 1), hence λ = 2/8 for a 7-day span and λ = 2/29 for a 28-day span, with the first day's load as the initial value.

> Williams, S., West, S., Cross, M. J., & Stokes, K. A. (2017). Better way to determine the acute:chronic workload ratio? *British Journal of Sports Medicine, 51*(3), 209–210. https://doi.org/10.1136/bjsports-2016-096589

The coupled ratio, and the commonly drawn 0.8–1.3 “sweet spot” and 1.5 “danger” bands, are often traced to Gabbett (2016). Subsequent work has argued that those bands are not validated injury thresholds, that coupling inflates spurious associations, and that a ratio of two lagged means is a poor decision rule on its own (see Impellizzeri, McCall, Ward, Durstine, & van Mechelen, and related commentaries, 2020). This repository still plots coupled ACWR so it can be compared with the uncoupled and EWMA ratios, but it is not treated as a gold standard and the cited bands are annotated as controversy, not as advice.

The EWMA ratio is also unsettled in the first weeks, because the chronic component starts from the first impulse. The demo therefore reports both the raw peak and the peak after 28 days of history.

### Foster monotony and strain

For each Monday-start calendar week, including rest days as 0:

- monotony = daily mean / sample standard deviation (ddof=1)
- weekly load = sum of daily loads
- strain = monotony × weekly load

Monotony and strain are undefined when every day in the week has the same load (SD = 0).

### Banister fitness–fatigue

> Calvert, T. W., Banister, E. W., Savage, M. V., & Bach, T. (1976). A systems model of the effects of training on physical performance. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-6*(2), 94–102. https://doi.org/10.1109/TSMC.1976.5409179

On daily sRPE impulses *w*(*t*), with time constants in days:

- fitness(*t*) = e^(−1/τ1) · fitness(*t*−1) + *w*(*t*)
- fatigue(*t*) = e^(−1/τ2) · fatigue(*t*−1) + *w*(*t*)
- status(*t*) = *k*1 · fitness(*t*) − *k*2 · fatigue(*t*)

Default values are τ1 = 45, τ2 = 15, *k*1 = 1, *k*2 = 2. Today's impulse contributes the same day (lag 0). The recurrence matches the convolution Σ *w*(*s*) exp(−(*t*−*s*)/τ), which the tests check directly. These defaults are starting values from the literature, not fitted to the demo diary.

### Recovery covariates

The demo also plots resting HR, rMSSD, sleep hours, and a 1–10 wellness rating. Those four series are synthetic and were *constructed* to co-vary with recent load so the dashboard has aligned traces. They are not a physiological model and not a clinical score.

## Demo results

Reproduced by `training-load-dashboard demo` (seed 2026). Four 3+1 mesocycles (build, build, build, deload) from 2026-01-05 to 2026-04-26:

- 112 days, 16 weeks, 88 sessions, 24 rest days
- Total sRPE 35101.0 AU; mean weekly sRPE 2193.8 AU
- Total Edwards TRIMP 14585.7; total Banister TRIMP 11296.3
- Peak coupled ACWR 1.307 on 2026-04-16 (third day of the peak build week, 3400 AU)
- Peak uncoupled ACWR 1.415 on 2026-03-20
- Peak EWMA ratio 1.489 on 2026-01-17; after 28 days of history, 1.349 on 2026-02-07
- Peak monotony 1.251 and peak strain 4002.3, both in the week starting 2026-03-16 (weekly sRPE 3199.7)
- Banister status on sRPE (τ1=45 d, τ2=15 d, k1=1, k2=2): lowest −2115.2 on 2026-01-24, highest 3887.2 on 2026-04-26 (end of the final deload); peak fitness 15244.7 on 2026-04-18
- Synthetic recovery means: resting HR 57.0 bpm, rMSSD 50.0 ms, sleep 7.03 h, wellness 6.28

Weekly sRPE follows the planned targets (1500, 1800, 2100, 1200, …, 3400, 1200 AU) to within 1 AU after duration scaling and rounding. Deload weeks also show the lowest monotony, because a smaller training week still contains rest days and so has a relatively larger daily SD.

<p>
  <img src="figures/acute_chronic.png" alt="Rolling and EWMA acute and chronic sRPE" width="900">
</p>

<p>
  <img src="figures/acwr.png" alt="Coupled, uncoupled, and EWMA load ratios with cited bands labelled as controversy" width="900">
</p>

<p>
  <img src="figures/monotony_strain.png" alt="Weekly sRPE with Foster monotony and strain" width="900">
</p>

<p>
  <img src="figures/banister_ff.png" alt="Banister fitness, fatigue, and status on daily sRPE" width="900">
</p>

<p>
  <img src="figures/recovery.png" alt="Synthetic resting HR, rMSSD, sleep, and wellness" width="900">
</p>

The grey bands on the time-series figures are weeks whose total sRPE is below 80% of the previous week (the four programmed deloads). The 0.8–1.3 shading and the dotted 1.5 line on the ratio figure are the commonly cited bands discussed above, not validated thresholds.

## Reproduce

```bash
training-load-dashboard demo --figure-dir figures --output-dir results
```

`results/summary.md` lists the same headline numbers. `results/dashboard.html` is the static report. `results/synthetic_sessions.csv`, `synthetic_recovery.csv`, and `synthetic_profile.csv` are the generated diary, each tagged `data_source=synthetic-demo`.

## Repository layout

```
src/training_load_dashboard/
  session_load.py      # sRPE, Banister TRIMP, Edwards TRIMP
  rolling.py           # coupled/uncoupled ACWR, EWMA, Foster monotony and strain
  banister.py          # fitness–fatigue impulse–response
  synthetic.py         # deterministic 16-week demonstration diary
  pipeline.py          # daily aggregation and headline summary
  plots.py             # PNG figures (Agg by default)
  report.py            # Markdown + local HTML dashboard
  cli.py               # training-load-dashboard demo | compute
tests/                 # formula tests and a CLI demo smoke test (no download)
.github/workflows/     # pytest + demo on Python 3.10 and 3.12
figures/               # figures reproduced by the demo
results/               # tables and dashboard.html from the demo
```

## Licence

The code and the bundled synthetic diary are [MIT](LICENSE). If you use the methods, cite the original papers listed above.

## 中文简介

本仓库从课次日记计算训练负荷与恢复相关指标，并生成一份无需服务器的本地静态仪表盘（PNG 图 + 单个 HTML）。课次负荷包括 Foster 的 sRPE（CR-10 评分 × 分钟），以及在有心率信息时的 Banister TRIMP 和 Edwards TRIMP。在日负荷序列上再计算：7/28 天滚动均值的耦合 ACWR、窗口不重叠的非耦合 ACWR、Williams 等（2017）的 EWMA 比值、Foster 的周一至周日单调性与紧张度，以及 Banister 的体能–疲劳冲击响应模型（默认 τ1=45 天、τ2=15 天、k1=1、k2=2）。

耦合 ACWR 及文献中常见的 0.8–1.3、1.5 区间只作为对照画出，不作为金标准，也不是损伤阈值。EWMA 在序列开头会受到初值影响，演示结果同时报告 28 天之后的峰值。

`training-load-dashboard demo` 使用仓库内的 16 周合成耐力日记（2026-01-05 至 2026-04-26，四个“三周渐进 + 一周减载”周期，88 次课、24 个休息日），不是真实运动员记录。复现结果：总 sRPE 35101.0 AU，周均 2193.8 AU；耦合 ACWR 峰值 1.307（2026-04-16）；EWMA 比值峰值 1.489（2026-01-17），28 天后为 1.349（2026-02-07）；单调性与紧张度峰值出现在 2026-03-16 那一周（1.251 与 4002.3）；Banister 状态最低为 −2115.2（2026-01-24），在最后一次减载结束时升至 3887.2（2026-04-26）。演示中的静息心率、rMSSD、睡眠和主观 wellness 是为了与负荷对齐而生成的协变量，不是生理模型，也不是临床评分。
