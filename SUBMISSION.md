# Devpost submission kit

Copy each block into the matching Devpost field.

---

## Project name

QuietBeat

## Tagline (one line)

Catches 96.7% of ventricular ectopic beats on unseen patients with 79% fewer false flags than a monitor-style rule, measured in false alerts per hour.

## Links

- Live demo: https://Zuhair-Latif.github.io/quietbeat/
- Code: https://github.com/Zuhair-Latif/quietbeat
- Video: (your YouTube or Vimeo link)

## Built with

python, numpy, scipy, scikit-learn, wfdb, matplotlib, javascript, html, css, github-pages, physionet

---

## Written description (paste into "About the project")

### The problem and who has it

Heart monitors on wards and telemetry units alarm constantly, and most alarms are false or not actionable. Nurses learn to tune them out, which is how real events get missed. This is alarm fatigue, and it is an attention problem, not a knowledge problem. Ectopic heartbeats (beats that start in the wrong place) are one common alarm source: some matter, many are noise. The people who carry the cost are bedside nurses and monitor technicians, and the patients whose real alarm gets lost in the noise.

### What QuietBeat does

QuietBeat reads a single ECG lead, finds every heartbeat, and flags ventricular (V) and supraventricular (S) ectopic beats. Flags less than 10 seconds apart are grouped into one alert. It is judged by two numbers a ward cares about: how many real ectopic beats it catches, and how many false alerts per monitored hour it costs.

### Method

1. Signal cleaning: two median filters remove baseline wander, then a 0.5 to 40 Hz band-pass filter.
2. Beat detection: a Pan-Tompkins style QRS detector written from scratch (adaptive thresholds, search-back for missed beats, T-wave rejection). It finds 99.6% of beats on held-out patients with 99.9% precision.
3. 48 features per beat: RR-interval rhythm features relative to the patient's own recent rhythm, QRS width and shape, the beat waveform every 25 ms, and similarity to a patient-adaptive template (the median of that patient's last 30 beats). The template lets the model compare each beat with the patient's own normal beat instead of a population average.
4. Classification: gradient boosting for V. For S, a smaller and more regularised booster on rhythm and template features, chosen by cross-validation on training patients.
5. Two baselines on the same pipeline: a hand-written monitor-style rule, and logistic regression.

### Evaluation

- Data: MIT-BIH Arrhythmia Database, 44 non-paced records.
- Split by patient: the standard inter-patient split (de Chazal 2004), 22 patients for training, 22 for testing, no overlap. Splitting by beat would leak each patient into training and inflate results.
- No peeking: thresholds and the S-model choice were fixed with grouped cross-validation on training patients only. The test patients were scored once.
- End-to-end: a beat the detector misses counts as a miss; a false detection that gets flagged counts as a false positive (AAMI EC57 150 ms matching).
- Metrics: sensitivity, precision, false alerts per monitored hour, wrongly flagged beats per hour, episode sensitivity. 95% confidence intervals by bootstrap over whole patients. Seed variance over 3 seeds.

Results on 22 unseen patients (11.0 monitored hours):

| Model | V caught | V precision | False V alerts/h | Wrongly flagged V beats |
| --- | --- | --- | --- | --- |
| Rule baseline | 93.4% | 71.7% | 11.0 | 1,189 |
| Logistic regression | 97.2% | 50.1% | 22.8 | 3,124 |
| QuietBeat | 96.7% (CI 93.9 to 98.0) | 92.5% (CI 76.3 to 98.1) | 7.7 (CI 1.8 to 16.4) | 253 |

QuietBeat catches more ventricular ectopic beats than the rule and cuts wrongly flagged beats by 79%. Across 3 seeds, V results barely move (sensitivity sd 0.1 points).

Supraventricular beats are where it fails: 91.3% caught but only 28.3% precision at the main seed, and the catch rate ranges from 66% to 91% across seeds. The simple rule has better S precision (47.8%) on the test patients. We report that instead of switching models after seeing test results.

Everything is reproducible with one command (`python -m quietbeat.run`): fixed seeds, all settings in config.yaml, checksum-verified data download.

### Who benefits and who could be harmed

Benefits: nurses and monitor technicians, through fewer and better-targeted ectopy alerts; patients, if real alarms get answered faster.

Harm from a miss: about 3% of ventricular ectopic beats are missed at the default setting; a miss could hide the start of a dangerous rhythm. Harm from a false alert: each one adds to alarm fatigue, and S alerts are mostly false. Groups the data does not represent: children, paced patients (excluded), modern wearables, and any population not in a 1970s Boston Holter dataset. QuietBeat is a research prototype meant to help a human prioritise, never to silence a monitor or decide care.

### Limitations

- Small and old dataset: 47 adults recorded 1975 to 1979; only 22 test patients, so confidence intervals are wide.
- One lead, offline, one beat of look-ahead.
- Weak and seed-unstable supraventricular detection.
- Fusion and unclassifiable beats are excluded from scoring.
- The 10-second alert grouping is our own simplification, not a clinical standard.
- No prospective or real-ward testing.

### What we would do with another month

1. Test on other public ECG databases (INCART, MIT-BIH Supraventricular, European ST-T) without retraining.
2. Use the second lead and add P-wave detection to fix supraventricular beats.
3. Make the pipeline fully causal and stream it beat by beat, measuring latency.
4. Add a signal-quality gate so noisy stretches do not alarm, and calibrate probabilities.
5. Ask nurses what alert rate they would accept and set the operating point from their answer.

### Attribution

Data: MIT-BIH Arrhythmia Database (Moody & Mark, PhysioNet, doi:10.13026/C2F305, ODC-By 1.0). Methods re-implemented from Pan & Tompkins (1985) and de Chazal et al. (2004). Libraries: NumPy, SciPy, scikit-learn, wfdb-python, Matplotlib, PyYAML. Code and documentation were drafted with help from an AI assistant (Claude, by Anthropic) and reviewed and run by the author. Full list in ATTRIBUTION.md.

---

## Video script (about 2.5 minutes)

The rules say the demo must visibly work in the first 60 seconds. So show it working first and explain afterwards.

**0:00 to 0:10 (screen: the live demo page)**
"This is QuietBeat. It flags abnormal heartbeats on an ECG, and it is tested on 22 patients it never saw during training."

**0:10 to 0:45 (screen: section 1, the ECG strip)**
Click "Next ventricular beat" a few times.
"Blue boxes are ventricular beats it caught. The top letter is the cardiologist's label, the bottom letter is QuietBeat's call." Click "Next wrong flag": "Orange is a beat it flagged wrongly." Click "Next miss": "Red is one it missed." Pick record 222 from the menu: "And this patient is where it struggles most."

**0:45 to 1:15 (screen: section 2, the sliders and numbers)**
Drag the ventricular slider left, then right.
"Monitors trade missed events against false alarms. Drag this and you see the trade live: catch rate here, false alerts per hour here. The marked default was chosen on training patients only. At that setting it catches 96.7% of ventricular beats with 7.7 false alerts per hour."

**1:15 to 1:45 (screen: sections 3 and 4)**
"Compared with a monitor-style rule, it catches more and wrongly flags 79% fewer beats. The intervals come from resampling whole patients."

**1:45 to 2:15 (screen: GitHub README, scroll the method)**
"Under the hood: my own QRS detector, 48 features per beat including a template of each patient's own normal beat, and gradient boosting. Split by patient, thresholds fixed before testing, and one command reproduces every number."

**2:15 to 2:35 (screen: the 'Where it fails' box)**
"It is honest about its limits. Supraventricular beats are weak and unstable. The data is a small 1970s dataset. This is a prototype to help nurses prioritise, not to silence a monitor. Thanks for watching."
