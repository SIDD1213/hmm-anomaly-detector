# 🛠️ Anomaly Detector with Hidden Markov Models

Real-time anomaly detection on a simulated machine sensor (temperature + vibration) using a Gaussian-emission HMM (`hmmlearn`).

## 🔄 Pipeline
1. **Simulate data** – machine cycles through 3 hidden modes (idle / normal / heavy load). Normal train + validation streams, and a test stream with 5 injected faults.
2. **Standardise** – temperature (~60) and vibration (~0.5) are on different scales, so a `StandardScaler` is fitted on training data only.
3. **Model selection** – fit HMMs with 1–6 states, pick by BIC (see below).
4. **Threshold** – average log-likelihood per sample for every 30-sample sliding window of *held-out normal data*; threshold = 1st percentile.
5. **Real-time detection** – `StreamDetector.update(sample)` keeps a rolling buffer and scores the latest window for every new sample.
6. **Visualise** – readings with detected anomaly regions (`reports/anomaly_detection.png`).

## 🔢 Model selection (number of hidden states)
Each candidate was fitted 5 times (EM gets stuck in local optima) and the best likelihood kept.

| States | Params | Train log-lik | Val log-lik / sample | BIC |
|---|---|---|---|---|
| 1 | 4 | -17027 | -2.80 | 34089 |
| 2 | 11 | -5694 | -0.50 | 11484 |
| **3** | **20** | **5448** | **1.11** | **-10721** |
| 4 | 31 | 5453 | 1.11 | -10637 |
| 5 | 44 | 5469 | 1.10 | -10555 |
| 6 | 59 | 5468 | 1.11 | -10422 |

**Chosen: 3 states.** Log-likelihood jumps massively from 1 → 2 → 3 states, then flattens (+5 for 4 states). Validation likelihood stops improving at 3, and BIC, which penalises extra parameters, is lowest at 3. This matches the three operating modes of the machine (idle, normal, heavy load). More states only fit noise. Plot: `reports/model_selection.png`.

## 📈 Results (test stream, 3000 steps, 5 faults)
| Metric | Value |
|---|---|
| Faults detected | **4 / 5** |
| Window precision / recall / F1 | 0.87 / 0.76 / 0.81 |
| False alarm rate on clean windows | 1.6% |

| Fault | Detected |
|---|---|
| Vibration spike | ✅ |
| Temperature drift | ✅ |
| Noise burst | ✅ |
| Level shift | ✅ |
| Stuck sensor | ❌ |

**Threshold sensitivity** (`reports/threshold_sensitivity.csv`): using the 0.5th percentile instead of the 1st cuts false alarms to 0.2% with precision 0.98 and the same 4/5 faults, so the threshold is a precision/recall knob to tune against the real cost of false alarms.

## ⚠️ Limitations (honest notes)
- **Stuck sensor missed:** a frozen value inside the normal range still looks likely under a Gaussian emission. Extra features (rolling variance) or a rule would be needed.
- **Window smearing:** one flagged window marks 30 samples, so point-level precision is low (0.28). Window-level metrics are the fairer measure.
- **Detection delay:** an anomaly is only flagged once enough of it is inside the window.
- Data is simulated; real sensors would need drift handling and retraining.

## ⚙️ How to run
```bash
python -m pip install -r requirements.txt
python -m src.generate_data     # creates data/
python -m src.train             # model selection + training + threshold
python -m src.detect            # streaming detection, metrics, plot
python -m pytest                # tests
```

## 📁 Structure
```
src/config.py         settings
src/generate_data.py  simulator + fault injection
src/detector.py       HMM fitting, BIC, thresholds, StreamDetector
src/train.py          training script
src/detect.py         evaluation + visualisation
tests/                unit tests
reports/              plots and metrics
```
