# Denoising-Sensors
# COSC 4364 — Final Project

**Denoising Audio and Sensor Signals via Moving Average and Low-Pass Filters**

Team members: Tuong Vuong, Mirha Batool, Hong Quan Nguyen

---

## 1. Files

| File | Description |
| --- | --- |
| `denoise.py` | Complete source code — the only file that needs to be run |
| `report.docx` | Written report |
| `readme.md` | This file |

## 2. Installation and dependencies

No compilation is required — the project is a single Python script.

Requires **Python 3.10 or newer** with **NumPy** and **Matplotlib**:

```
pip install numpy matplotlib
```

No other library is used. The project deliberately uses no numerical or
signal-processing library: every filter, frequency response, group delay,
envelope, delay estimator and error metric is implemented in `denoise.py`
itself, using methods from the course modules.

Verified working on:

- Python 3.13, NumPy 2.5, Matplotlib 3.11 (results reported in the report)
- Python 3.10, NumPy 2.2, Matplotlib 3.10 (independent re-run; identical results)

## 3. How to run

From the folder containing `denoise.py`:

```
python denoise.py
```

Takes about 12 seconds. No command-line arguments. **No input data files are
needed** — both test signals are generated inside the program from closed-form
expressions, and the noise is drawn from a fixed random seed, so the run
reproduces the reported numbers exactly.

## 4. Input values used to produce the reported results

All inputs are named constants in the parameter block at the top of
`denoise.py`. To run with different inputs, edit them there and run again.

| Parameter | Value |
| --- | --- |
| `RANDOM_SEED` | 4364 (fixed, so results are reproducible) |
| `WINDOW_SIZES` | 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100 |
| `INPUT_SNR_LEVELS_DB` | 0, 5, 10 |
| `NUMBER_OF_TRIALS` | 30 noise realizations per setting |
| `WARMUP_SAMPLES` | 100 (start-up samples excluded from scoring) |
| `ENVELOPE_WINDOW` | 256 (window of the audio energy envelope) |
| `AUDIO_TONE_HZ` | 600 Hz (carrier of the audio test signal) |
| `TIMING_SIGNAL_LENGTH` | 4000 samples for the running-time test |
| `TIMING_REPEATS` | 5 repeats, fastest run kept |

Test signals, both generated in the code:

- **Sensor** — fs = 1 kHz, 2 s (2000 samples). Sinusoids at 2 Hz and 5 Hz plus
  three Gaussian pulses of width 15 ms at 0.45 s, 1.05 s and 1.60 s.
- **Audio** — fs = 22.05 kHz, 1 s (22 050 samples). A 600 Hz tone gated by three
  Gaussian bursts of width 60 ms at 0.20 s, 0.50 s and 0.80 s.

## 5. Outputs

- **Console** — the verification table (Table 1 of the report), then the best
  window size for each filter at each signal and input SNR (Table 2).
- **`figures/fig1_frequency_response.png` … `fig5_runtime_vs_N.png`** —
  Figures 1 to 5 of the report.
- **`results.json`** — every number reported, including the full sweep (mean and
  standard deviation of SNR improvement, RMSE, delay and delay-compensated SNR
  improvement for every filter, window size and input SNR), the running times,
  and the best-window summary used in Table 2.

Running times are measured on the machine that runs the program and will differ
slightly from the report. Every other number reproduces exactly.

## 6. Checking the program against a known answer

The program verifies itself before running any experiment and prints the result
first. Each check compares the code against a value worked out by hand or
against a second, independent implementation — never against an outside library.

| Check | Expected |
| --- | --- |
| RMSE on a known case | exactly 0.100000 |
| SNR on a known case | exactly 16.989700 dB |
| Each filter written two independent ways | agreement to round-off |
| WMA weights sum to one, every N | agreement to round-off |
| Constant input passes through unchanged | agreement to round-off |
| Measured noise power gain vs formula | within a few percent (statistical) |
| SMA group delay vs exact (N−1)/2 | agreement to round-off |

To test a filter on your own input:

```python
>>> import numpy as np
>>> import denoise as m
>>> m.simple_moving_average_loop(np.array([1.0, 2.0, 3.0, 4.0]), 2)
array([0.5, 1.5, 2.5, 3.5])
```

The first output is 1/2 because samples before the start of the signal are taken
as zero — the convention used throughout and stated in the report.

## 7. Code organisation

One file, in the same order as the report:

1. **Parameter block** — every setting of the study, in one place
2. **Mini Project 1** — `signal_to_noise_ratio_db`, `root_mean_square_error`,
   `add_white_noise`
3. **Mini Project 2** — the three filters, each written twice: a
   sample-by-sample loop (what a sensor would run; used for the timing test) and
   an array form (used for the sweeps)
4. **Frequency-domain analysis** — `frequency_response`, `group_delay_samples`,
   `low_frequency_delay_samples`, `white_noise_power_gain`
5. **Test signals** — `make_sensor_signal`, `make_audio_signal`,
   `energy_envelope`
6. **Delay measurement** — `measure_delay_samples`
7. **Verification** — `run_verification`
8. **Experiments** — `run_window_sweep`, `measure_running_time`
9. **Figures**, then `main()`
