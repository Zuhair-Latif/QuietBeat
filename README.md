# QuietBeat: fewer, better ECG arrhythmia alerts

**Live demo (no install):** https://Zuhair-Latif.github.io/quietbeat/

Bedside and telemetry heart monitors raise so many false arrhythmia alarms that
staff learn to tune them out. That is alarm fatigue: the bottleneck is attention,
not knowledge. QuietBeat flags ectopic (out-of-place) heartbeats from a single
ECG lead and is measured the way a ward feels it: how many real events it catches,
and **how many false alerts per monitored hour** it costs.

On 22 patients it never saw during training (11.0 monitored hours):

| | Ventricular beats caught | Precision | False alerts / hour | Wrongly flagged beats |
| --- | --- | --- | --- | --- |
| Rule baseline (monitor-style heuristic) | 93.4% | 71.7% | 11.0 | 1,189 |
| **QuietBeat** | **96.7%** (95% CI 93.9 to 98.0) | **92.5%** (76.3 to 98.1) | **7.7** (1.8 to 16.4) | **253** |

So QuietBeat catches more ventricular ectopic beats than the baseline and cuts
wrongly flagged beats by 79%. It is **weak on supraventricular beats**: most of its
S alerts are false, and its S catch rate swings from 66% to 91% with the random
seed. Full results: [results/RESULTS.md](results/RESULTS.md).

> Research prototype on a public research dataset. Not a medical device. Never use it to silence a monitor or to make a care decision.

---

## What it does

1. **Cleans the ECG** (baseline-wander removal with two median filters, 0.5 to 40 Hz band-pass).
2. **Finds every heartbeat** with a Pan-Tompkins style QRS detector written from scratch
   (band-pass, derivative, squaring, moving-window integration, adaptive thresholds,
   search-back, T-wave rejection). On held-out records it finds 99.6% of beats with
   99.9% precision.
3. **Describes each beat** with 48 features:
   - rhythm: RR intervals and their ratios to the patient's recent rhythm (causal running averages);
   - shape: QRS width, area, polarity, and similarity to a **patient-adaptive template**
     (the median of that patient's previous 30 beats), which lets the model judge each beat
     against the patient's own normal rather than a population average;
   - morphology: the beat waveform sampled every 25 ms from -250 to +450 ms.
4. **Classifies each beat** as normal (N), supraventricular ectopic (S) or ventricular ectopic (V):
   - V: gradient boosting on all features;
   - S: a smaller, more regularised booster on rhythm and template features only
     (chosen by cross-validation on training patients, see below).
5. **Turns flags into alerts**: flagged beats less than 10 s apart form one alert; an alert is
   false if it contains no real event.

Everything except the post-RR interval uses only past data, so a live version would flag
a beat about one heartbeat after it happens.

## Evaluation

- **Dataset:** MIT-BIH Arrhythmia Database (48 half-hour two-lead recordings, 47 adults).
  The 4 paced records (102, 104, 107, 217) are excluded, as in the AAMI EC57 convention.
- **Split by patient, not by beat.** The standard inter-patient split of de Chazal et al. (2004):
  22 records train (DS1), 22 records test (DS2). No patient appears in both. Beat-level random
  splits leak a patient's own beats into training and inflate results; this project avoids that.
- **No peeking.** All thresholds and the S-model choice are fixed using out-of-fold predictions
  on training patients only (5-fold cross-validation grouped by patient). The test patients are
  scored once.
- **End-to-end scoring.** Each ectopic beat the detector misses counts as a miss; each false
  detection that gets flagged counts as a false positive. Beat matching uses the AAMI 150 ms window.
- **Metrics in clinical units:** sensitivity (share of real ectopic beats caught), precision,
  **false alerts per monitored hour**, wrongly flagged beats per hour, and episode-level
  sensitivity (10 s groups of real ectopic beats with at least one beat caught).
- **Uncertainty:** 95% confidence intervals from 1,000 bootstrap resamples of whole test patients
  (beats from one patient are not independent). Seed variance over 3 seeds.
- **Baselines:** a hand-written rule (wide and unlike the template = V; early but normal-looking = S)
  and a logistic regression on the same features.

### Results on held-out patients

| Model | V caught | V precision | False V alerts/h | S caught | S precision | False S alerts/h |
| --- | --- | --- | --- | --- | --- | --- |
| Rule baseline | 93.4% | 71.7% | 11.0 | 79.9% | 47.8% | 27.2 |
| Logistic regression | 97.2% | 50.1% | 22.8 | 29.0% | 14.3% | 32.9 |
| **QuietBeat** | **96.7%** | **92.5%** | **7.7** | 91.3% | 28.3% | 32.2 |

Seed variance (QuietBeat, 3 seeds): V caught 96.6% (sd 0.1), V precision 92.3% (sd 0.3);
S caught 75.4% (sd 11.3), S precision 27.6% (sd 0.7).

**How the S stage was chosen** (training patients only, grouped 5-fold CV, best F1):

| Candidate | F1 | Sensitivity | Precision |
| --- | --- | --- | --- |
| Rule baseline | 0.297 | 47.5% | 21.6% |
| Full booster, all features | 0.335 | 41.7% | 27.9% |
| Regularised booster, all features | 0.311 | 45.3% | 23.6% |
| **Small booster, rhythm + template (chosen)** | **0.396** | 78.8% | 26.5% |

On the test patients the rule baseline turned out to have better S precision than the chosen
model. We report that rather than switch after seeing test results.

**Where it fails:** record 222 (atrial flutter and fibrillation episodes, 75.8 false V alerts/h),
111 and 117. See `results/figures/per_record_veb.png` and the per-record table `results/per_record.csv`.

![trade-off](results/figures/veb_tradeoff.png)

## How to run it

Requires Python 3.10 or newer. Tested on Python 3.13 with numpy 2.5.3, scipy 1.18.1,
scikit-learn 1.9.1, wfdb 5.14.0, matplotlib 3.11.2, PyYAML 6.0.3.

```bash
git clone https://github.com/Zuhair-Latif/quietbeat.git
cd quietbeat
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py      # about 85 MB from PhysioNet, checksum-verified
python -m quietbeat.run              # full study, about 3 minutes on a laptop
python -m pytest -q                  # 5 fast tests, no dataset needed
```

`python -m quietbeat.run` rebuilds everything in `results/` (metrics.json, RESULTS.md,
per_record.csv, figures) and the demo data in `docs/data/`. To reproduce the S-model
selection table: `python scripts/select_s_model.py`.

To view the demo locally: `cd docs && python -m http.server 8000`, then open http://localhost:8000.

## Configuration

Every setting lives in [`config.yaml`](config.yaml): random seeds, train/test record lists,
filter bands, detector settings, feature windows, model hyperparameters, the sensitivity
target used to pick the V threshold, the alert merge window, and the number of bootstrap
resamples. Change a value and rerun `python -m quietbeat.run`.

## Repository layout

```
config.yaml               all settings
quietbeat/
  data.py                 record loading, AAMI class mapping, checksum check
  qrs.py                  ECG cleaning, QRS detector, beat matching
  features.py             48 per-beat features
  models.py               rule baseline, logistic regression, QuietBeat
  evaluate.py             end-to-end scoring, alerts per hour, patient bootstrap
  run.py                  the whole study
  report.py               RESULTS.md and figures
  export_demo.py          data files for the web demo
scripts/
  download_data.py        PhysioNet download with SHA-256 checks
  select_s_model.py       how the S stage was chosen (training patients only)
tests/                    quick tests with synthetic ECG
results/                  generated results (committed so judges can read them)
docs/                     static web demo for GitHub Pages
data/SHA256SUMS.txt       PhysioNet's published checksums
```

## Who benefits, who could be harmed

- **Benefits:** nurses and monitor technicians, who could see fewer, better-targeted ectopy
  alerts; patients, if fewer false alarms means real alarms get answered faster.
- **Harm from a miss:** a missed ventricular beat could hide the start of a dangerous rhythm.
  At the default setting about 3% of ventricular ectopic beats are missed.
- **Harm from a false alert:** each one adds to alarm fatigue. Supraventricular alerts are
  mostly false; trusting them would make fatigue worse, not better.
- **Who might be underserved:** MIT-BIH is 47 adults recorded 1975 to 1979, mostly older,
  with no paced patients, no children and no demographic balance reporting. Performance on
  other groups, devices or noisy wearables is unknown.

## Limitations

- Small, old dataset; 22 test patients, so confidence intervals are wide.
- One lead (MLII), offline, needs one beat of look-ahead.
- Supraventricular detection is weak and unstable across seeds.
- Fusion (F) and unclassifiable (Q) beats are excluded from scoring; paced patients are excluded.
- Episode and alert definitions (10 s groups) are our own simplification, not a clinical standard.
- Not prospectively tested, not validated against a commercial monitor's alarms.

## With another month

1. Validate on other public databases (INCART 12-lead, MIT-BIH Supraventricular, European ST-T)
   without retraining, to test generalisation honestly.
2. Use the second lead, and add a P-wave detector to improve supraventricular beats.
3. Make it fully causal and stream it beat by beat; measure decision latency.
4. Calibrate probabilities and add a noise / signal-quality gate so noisy segments do not alarm.
5. Ask ward nurses which alert rate they would tolerate, and set the operating point from that.

## Attribution

See [ATTRIBUTION.md](ATTRIBUTION.md). Data: Moody GB, Mark RG, MIT-BIH Arrhythmia Database,
PhysioNet, doi:10.13026/C2F305, ODC-By 1.0. Code assistance from an AI assistant (Claude, by
Anthropic) is disclosed there.

## License

Code: MIT (see [LICENSE](LICENSE)). The raw MIT-BIH files are not included; download them with
`scripts/download_data.py`. `docs/data/` holds a filtered, downsampled (120 Hz) copy of the 22
test records for the web demo, derived from MIT-BIH and shared under its ODC-By 1.0 license with
the attribution above.
