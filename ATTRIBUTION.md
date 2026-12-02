# Attribution

Everything this project uses that its author did not write.

## Data

- **MIT-BIH Arrhythmia Database**, version 1.0.0.
  Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45-50 (2001).
  Dataset: https://physionet.org/content/mitdb/1.0.0/ , doi:10.13026/C2F305. License: Open Data Commons Attribution (ODC-By) 1.0.
- **PhysioNet** standard citation: Goldberger A, Amaral L, Glass L, Hausdorff J, Ivanov PC, Mark R, et al.
  *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.*
  Circulation 101(23):e215-e220 (2000).
- `data/SHA256SUMS.txt` lists the SHA-256 checksums PhysioNet publishes for these files.

## Methods taken from published work (re-implemented here, no code copied)

- QRS detection: Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Trans Biomed Eng 32(3):230-236 (1985).
- Inter-patient DS1/DS2 split and RR-interval features: de Chazal P, O'Dwyer M, Reilly RB.
  *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE Trans Biomed Eng 51(7):1196-1206 (2004).
- Beat classes and the 150 ms matching window: ANSI/AAMI EC57, *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.*

## Software libraries

| Library | Used for | License |
| --- | --- | --- |
| NumPy | arrays and maths | BSD-3-Clause |
| SciPy | filters, peak finding, median filter | BSD-3-Clause |
| scikit-learn | gradient boosting, logistic regression, grouped CV | BSD-3-Clause |
| wfdb-python | reading PhysioNet record and annotation files | MIT |
| Matplotlib | result figures | Matplotlib (PSF-based) license |
| PyYAML | reading config.yaml | MIT |
| pytest | tests | MIT |

The web demo (`docs/`) uses no third-party code: plain HTML, CSS and JavaScript.

## Models

No pre-trained models are used. All models are trained from scratch by `python -m quietbeat.run`.

## AI assistance

Code, documentation and the demo page were drafted with the help of an AI assistant
(Claude, by Anthropic), then reviewed, run and checked by the author. Every number in
the README and results is produced by the code in this repository.
