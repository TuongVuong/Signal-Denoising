"""
COSC 4364 - Final Project
Denoising Audio and Sensor Signals via Moving Average and Low-Pass Filters


Run:   python denoise.py      
Needs: Python 3.10+, NumPy, Matplotlib. No other library: every filter,
       frequency response, delay and metric here is implemented in this file
       using methods from the course modules.
Input: none. Both test signals are generated below and the noise uses a fixed
       seed, so a run reproduces the reported numbers exactly. All settings are
       the named constants in the parameter block.
Output: figures/fig1..fig5.png, results.json, and a console summary.

Notation: s = clean signal, x = noisy input, y = filter output (the estimate
of s), fs = sampling rate, N = window size, alpha = EMA smoothing coefficient.
"""

import json
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write figures to file without opening a window
import matplotlib.pyplot as plt


# Parameters - every setting of the study
RANDOM_SEED = 4364                  # fixed, so all results are reproducible
WINDOW_SIZES = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20,
                25, 30, 40, 50, 60, 80, 100]     # window sizes N tested
INPUT_SNR_LEVELS_DB = [0, 5, 10]    # input noise levels in decibels
NUMBER_OF_TRIALS = 30               # noise realizations averaged per setting
WARMUP_SAMPLES = max(WINDOW_SIZES)  # start-up samples excluded from scoring
FILTER_NAMES = ["SMA", "WMA", "EMA"]
FILTER_COLORS = {"SMA": "#1f77b4", "WMA": "#d62728", "EMA": "#2ca02c"}

ENVELOPE_WINDOW = 256               # window of the audio energy envelope
AUDIO_TONE_HZ = 600.0               # carrier frequency of the audio signal
TIMING_SIGNAL_LENGTH = 4000         # samples used in the running-time test
TIMING_REPEATS = 5                  # timing repeats, fastest run kept

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)


# Mini Project 1 - noise metrics

def signal_to_noise_ratio_db(clean_signal, estimate):
    """SNR in decibels of an estimate measured against the clean signal."""
    error_power = np.sum((clean_signal - estimate) ** 2)
    return 10.0 * np.log10(np.sum(clean_signal ** 2) / error_power)


def root_mean_square_error(clean_signal, estimate):
    """RMSE between the clean signal and an estimate, in signal units."""
    return np.sqrt(np.mean((clean_signal - estimate) ** 2))


def add_white_noise(clean_signal, target_snr_db, generator):
    """Add zero-mean white Gaussian noise scaled to give the requested SNR."""
    signal_power = np.mean(clean_signal ** 2)
    noise_power = signal_power / (10.0 ** (target_snr_db / 10.0))
    return clean_signal + generator.normal(0.0, np.sqrt(noise_power),
                                           size=clean_signal.shape)


# Each filter is written twice: a sample-by-sample loop, which is the form a
# sensor would run and is what the timing test measures, and an array form used
# for the large sweeps. run_verification checks the two against each other.
# All filters treat samples before n = 0 as zero.

def simple_moving_average_loop(input_signal, window_size):
    """SMA, recursive form: add the newest sample, drop the oldest.
    Cost per sample does not depend on the window size."""
    output_signal = np.empty(len(input_signal))
    running_sum = 0.0
    for sample_index in range(len(input_signal)):
        running_sum += input_signal[sample_index]
        if sample_index >= window_size:
            running_sum -= input_signal[sample_index - window_size]
        output_signal[sample_index] = running_sum / window_size
    return output_signal


def simple_moving_average_fast(input_signal, window_size):
    """SMA as a difference of a cumulative sum."""
    cumulative = np.concatenate(([0.0], np.cumsum(input_signal)))
    upper_index = np.arange(1, len(input_signal) + 1)
    lower_index = np.maximum(0, upper_index - window_size)
    return (cumulative[upper_index] - cumulative[lower_index]) / window_size


def weighted_moving_average_weights(window_size):
    """Linearly decreasing weights w_k = 2(N - k) / (N(N + 1)), k = 0..N-1.
    They sum to one, so a constant signal passes through unchanged."""
    tap_index = np.arange(window_size)
    return 2.0 * (window_size - tap_index) / (window_size * (window_size + 1))


def weighted_moving_average_loop(input_signal, window_size):
    """WMA, direct form. Cost per sample grows with the window size."""
    weights = weighted_moving_average_weights(window_size)
    output_signal = np.empty(len(input_signal))
    for sample_index in range(len(input_signal)):
        weighted_sum = 0.0
        for tap_index in range(min(window_size, sample_index + 1)):
            weighted_sum += weights[tap_index] * input_signal[sample_index - tap_index]
        output_signal[sample_index] = weighted_sum
    return output_signal


def weighted_moving_average_fast(input_signal, window_size):
    """WMA as one shifted, scaled copy of the input per tap."""
    weights = weighted_moving_average_weights(window_size)
    signal_length = len(input_signal)
    output_signal = np.zeros(signal_length)
    for tap_index in range(window_size):
        output_signal[tap_index:] += weights[tap_index] * input_signal[:signal_length - tap_index]
    return output_signal


def exponential_moving_average_loop(input_signal, window_size):
    """EMA, a first-order recursive filter holding one stored value.
    alpha = 2/(N+1) makes a span-N EMA comparable with an N-point SMA."""
    alpha = 2.0 / (window_size + 1)
    output_signal = np.empty(len(input_signal))
    previous_output = 0.0
    for sample_index in range(len(input_signal)):
        previous_output = alpha * input_signal[sample_index] + (1.0 - alpha) * previous_output
        output_signal[sample_index] = previous_output
    return output_signal


def exponential_moving_average_geometric(input_signal, window_size):
    """EMA as a weighted sum with geometric weights, used only to check the
    recursive form. The weight series is truncated below machine precision."""
    alpha = 2.0 / (window_size + 1)
    decay = 1.0 - alpha
    number_of_taps = min(int(np.ceil(np.log(1e-18) / np.log(decay))) + 1, len(input_signal))
    weights = alpha * decay ** np.arange(number_of_taps)
    signal_length = len(input_signal)
    output_signal = np.zeros(signal_length)
    for tap_index in range(number_of_taps):
        output_signal[tap_index:] += weights[tap_index] * input_signal[:signal_length - tap_index]
    return output_signal


LOOP_FILTERS = {"SMA": simple_moving_average_loop,     # timed
                "WMA": weighted_moving_average_loop,
                "EMA": exponential_moving_average_loop}

FAST_FILTERS = {"SMA": simple_moving_average_fast,     # used for the sweeps
                "WMA": weighted_moving_average_fast,
                "EMA": exponential_moving_average_loop}


# Frequency-domain analysis
# Responses are evaluated straight from the filter definitions, so no transform
# library is needed.

def frequency_response(filter_name, window_size, normalized_frequency):
    """Complex response H(f) at frequencies given as f / fs. The SMA and WMA are
    finite weighted sums; the EMA response follows from its difference equation."""
    angular_frequency = 2.0 * np.pi * np.atleast_1d(np.asarray(normalized_frequency, dtype=float))
    if filter_name == "EMA":
        alpha = 2.0 / (window_size + 1)
        return alpha / (1.0 - (1.0 - alpha) * np.exp(-1j * angular_frequency))
    weights = (np.ones(window_size) / window_size if filter_name == "SMA"
               else weighted_moving_average_weights(window_size))
    return np.exp(-1j * np.outer(angular_frequency, np.arange(window_size))) @ weights


def group_delay_samples(filter_name, window_size, normalized_frequency):
    """Group delay in samples: minus the derivative of the phase of H with
    respect to angular frequency, by the central difference of Module 5.
    The phase jumps by pi wherever H passes through zero, so the delay is
    undefined at a spectral null; those cases return "not a number"."""
    step = 1e-5
    frequencies = np.array([normalized_frequency - step,
                            normalized_frequency,
                            normalized_frequency + step])
    response = frequency_response(filter_name, window_size, frequencies)
    reference_gain = float(np.abs(frequency_response(filter_name, window_size, 0.0))[0])
    if float(np.min(np.abs(response))) < 1e-6 * reference_gain:
        return float("nan")
    phase = np.unwrap(np.angle(response))
    return -(phase[2] - phase[0]) / (2.0 * (2.0 * np.pi * step))


def low_frequency_delay_samples(filter_name, window_size):
    """Delay well below the cut-off: the centroid of the filter weights."""
    return {"SMA": (window_size - 1) / 2.0,
            "WMA": (window_size - 1) / 3.0,
            "EMA": (window_size - 1) / 2.0}[filter_name]


def white_noise_power_gain(filter_name, window_size):
    """Factor by which a filter multiplies white noise power: the sum of the
    squared weights."""
    if filter_name == "SMA":
        return 1.0 / window_size
    if filter_name == "WMA":
        return 2.0 * (2 * window_size + 1) / (3.0 * window_size * (window_size + 1))
    alpha = 2.0 / (window_size + 1)
    return alpha / (2.0 - alpha)


def expected_delay_samples(signal_name, filter_name, window_size, sampling_rate_hz):
    """Low-frequency delay for the sensor signal, whose energy sits near 0 Hz;
    group delay at the tone for the audio signal, whose energy sits around it."""
    if signal_name == "Sensor":
        return low_frequency_delay_samples(filter_name, window_size)
    return group_delay_samples(filter_name, window_size, AUDIO_TONE_HZ / sampling_rate_hz)


# Test signals - generated here, so no input data files are needed

def make_sensor_signal():
    """Slow sensor trace, fs = 1 kHz over 2 s: two low-frequency sinusoids plus
    three short Gaussian pulses standing in for events a detector must find."""
    sampling_rate_hz = 1000
    time_axis = np.arange(0, 2.0, 1.0 / sampling_rate_hz)
    clean_signal = (0.6 * np.sin(2 * np.pi * 2 * time_axis)
                    + 0.3 * np.sin(2 * np.pi * 5 * time_axis + 0.7))
    for pulse_time, pulse_amplitude in [(0.45, 1.5), (1.05, -1.2), (1.60, 1.8)]:
        clean_signal += pulse_amplitude * np.exp(-0.5 * ((time_axis - pulse_time) / 0.015) ** 2)
    return sampling_rate_hz, time_axis, clean_signal


def make_audio_signal():
    """Siren-like sound, fs = 22.05 kHz over 1 s: a 600 Hz tone gated by three
    Gaussian bursts. Its energy sits in a band away from 0 Hz, which is what
    makes the moving averages behave differently on it."""
    sampling_rate_hz = 22050
    time_axis = np.arange(0, 1.0, 1.0 / sampling_rate_hz)
    burst_envelope = np.zeros_like(time_axis)
    for burst_time in [0.20, 0.50, 0.80]:
        burst_envelope += np.exp(-0.5 * ((time_axis - burst_time) / 0.060) ** 2)
    return sampling_rate_hz, time_axis, burst_envelope * np.sin(2 * np.pi * AUDIO_TONE_HZ * time_axis)


TEST_SIGNALS = {"Sensor": make_sensor_signal, "Audio": make_audio_signal}


def energy_envelope(input_signal):
    """Envelope of a tonal signal: square it, then smooth with our own SMA. The
    audio delay is measured on envelopes because the 600 Hz carrier repeats too
    quickly to time a shift of a few samples."""
    return np.sqrt(simple_moving_average_fast(input_signal ** 2, ENVELOPE_WINDOW))


# Delay measurement

def measure_delay_samples(reference_signal, output_signal, maximum_lag):
    """Lag in samples maximising the cross-correlation of reference and output,
    refined to a fraction of a sample by fitting a parabola through the peak."""
    lag_values = np.arange(-maximum_lag, maximum_lag + 1)
    signal_length = len(reference_signal)
    # The same reference segment is used at every lag, so the overlap length
    # cannot bias which lag wins.
    reference_core = reference_signal[maximum_lag:signal_length - maximum_lag]
    correlation = np.array([np.dot(reference_core,
                                   output_signal[maximum_lag + lag:
                                                 signal_length - maximum_lag + lag])
                            for lag in lag_values])
    peak_index = int(np.argmax(correlation))
    fractional_offset = 0.0
    if 0 < peak_index < len(correlation) - 1:
        denominator = (correlation[peak_index - 1] - 2 * correlation[peak_index]
                       + correlation[peak_index + 1])
        if denominator != 0:
            fractional_offset = 0.5 * (correlation[peak_index - 1]
                                       - correlation[peak_index + 1]) / denominator
    return float(lag_values[peak_index] + fractional_offset)


# Verification - run before the experiments. Every check compares against a
# value worked out by hand or a second, independent implementation.

def run_verification(generator):
    """Return the verification checks and their errors."""
    checks = {}

    # 1. Metrics on a known case: for a sine over whole periods and an estimate
    # offset by c, the exact RMSE is c and the exact SNR is 10 log10(0.5 / c^2).
    sample_index = np.arange(10000)
    reference_signal = np.sin(2 * np.pi * sample_index / 100)
    constant_offset = 0.1
    checks["rmse_known_case"] = {
        "computed": root_mean_square_error(reference_signal, reference_signal + constant_offset),
        "exact": constant_offset}
    checks["snr_db_known_case"] = {
        "computed": signal_to_noise_ratio_db(reference_signal, reference_signal + constant_offset),
        "exact": 10 * np.log10(0.5 / constant_offset ** 2)}

    # 2. The loop and array forms of each filter must agree.
    random_input = generator.normal(size=3000)
    loop_versus_array = {}
    for filter_name, array_form in [("SMA", simple_moving_average_fast),
                                    ("WMA", weighted_moving_average_fast),
                                    ("EMA", exponential_moving_average_geometric)]:
        worst_error = 0.0
        for window_size in [2, 5, 10, 33, 100]:
            difference = LOOP_FILTERS[filter_name](random_input, window_size) \
                         - array_form(random_input, window_size)
            worst_error = max(worst_error, float(np.max(np.abs(difference))))
        loop_versus_array[filter_name] = worst_error
    checks["loop_vs_array_max_abs_error"] = loop_versus_array

    # 3. The WMA weights must sum to one at every window size.
    checks["wma_weight_sum_error"] = max(
        abs(weighted_moving_average_weights(N).sum() - 1) for N in WINDOW_SIZES)

    # 4. Unity gain at 0 Hz: a constant input must come out unchanged once the
    # start-up transient has passed. The EMA approaches its final value
    # geometrically rather than reaching it, so it gets a long settling region.
    constant_input = np.full(4000, 2.5)
    checks["constant_input_error"] = {
        name: float(np.max(np.abs(FAST_FILTERS[name](constant_input, 50)[2000:] - 2.5)))
        for name in FILTER_NAMES}

    # 5. Measured noise power gain must match the formula. This one is
    # statistical, so it is expected to agree to a few percent, not to
    # machine precision.
    noise_input = generator.normal(size=400000)
    noise_gain_error = {}
    for filter_name in FILTER_NAMES:
        worst_error = 0.0
        for window_size in [5, 20, 50]:
            measured = np.var(FAST_FILTERS[filter_name](noise_input, window_size)[1000:])
            predicted = white_noise_power_gain(filter_name, window_size)
            worst_error = max(worst_error, abs(measured - predicted) / predicted)
        noise_gain_error[filter_name] = worst_error
    checks["noise_power_gain_relative_error"] = noise_gain_error

    # 6. The SMA has linear phase, so its group delay from numerical
    # differentiation must equal (N - 1)/2 away from its spectral nulls.
    checks["sma_group_delay_error"] = max(
        abs(group_delay_samples("SMA", N, 0.037) - (N - 1) / 2.0) for N in [5, 20, 50])

    return checks


# Main experiment - sweep the window size and the input SNR

def run_window_sweep(generator):
    """For every signal, input SNR, filter and window size, measure the mean and
    spread over the noise trials of the SNR improvement, RMSE, output delay and
    delay-compensated SNR improvement."""
    all_results = {}
    for signal_name, signal_maker in TEST_SIGNALS.items():
        sampling_rate_hz, _, clean_signal = signal_maker()
        delay_reference = clean_signal if signal_name == "Sensor" else energy_envelope(clean_signal)
        all_results[signal_name] = {"sampling_rate_hz": sampling_rate_hz}

        for input_snr_db in INPUT_SNR_LEVELS_DB:
            per_filter = {name: {"delta_snr_db": [], "delta_snr_std_db": [],
                                 "rmse": [], "delay_ms": [], "delay_std_ms": [],
                                 "delta_snr_aligned_db": []} for name in FILTER_NAMES}

            # The same noisy signals go through all three filters, so the
            # filters are compared on identical noise.
            noisy_trials = [add_white_noise(clean_signal, input_snr_db, generator)
                            for _ in range(NUMBER_OF_TRIALS)]
            scored = slice(WARMUP_SAMPLES, None)
            input_snr_measured = np.array([signal_to_noise_ratio_db(clean_signal[scored], x[scored])
                                           for x in noisy_trials])

            for filter_name in FILTER_NAMES:
                for window_size in WINDOW_SIZES:
                    delta_snr, rmse_values, delays, aligned_delta_snr = [], [], [], []
                    maximum_lag = int(1.5 * window_size) + 5

                    if signal_name == "Audio":
                        # The envelope of a noisy signal is too rough to time a
                        # shift of a few samples, so the audio delay is measured
                        # on the filtered clean signal. The filters are linear,
                        # so noise does not change their delay.
                        audio_delay = measure_delay_samples(
                            delay_reference,
                            energy_envelope(FAST_FILTERS[filter_name](clean_signal, window_size)),
                            maximum_lag)

                    for trial_index, noisy_signal in enumerate(noisy_trials):
                        filtered_signal = FAST_FILTERS[filter_name](noisy_signal, window_size)
                        delta_snr.append(signal_to_noise_ratio_db(clean_signal[scored],
                                                                  filtered_signal[scored])
                                         - input_snr_measured[trial_index])
                        rmse_values.append(root_mean_square_error(clean_signal[scored],
                                                                  filtered_signal[scored]))
                        if signal_name == "Sensor":
                            delays.append(measure_delay_samples(clean_signal, filtered_signal,
                                                                maximum_lag))
                        else:
                            delays.append(audio_delay)

                        # Shift the output back by the measured delay, using the
                        # linear interpolation of Module 4 for the fractional
                        # part, to separate loss caused by delay from loss
                        # caused by smoothing.
                        position = np.arange(len(filtered_signal))
                        realigned = np.interp(position + delays[-1], position, filtered_signal)
                        core = slice(WARMUP_SAMPLES, -WARMUP_SAMPLES)
                        aligned_delta_snr.append(
                            signal_to_noise_ratio_db(clean_signal[core], realigned[core])
                            - signal_to_noise_ratio_db(clean_signal[core], noisy_signal[core]))

                    record = per_filter[filter_name]
                    record["delta_snr_db"].append(float(np.mean(delta_snr)))
                    record["delta_snr_std_db"].append(float(np.std(delta_snr)))
                    record["rmse"].append(float(np.mean(rmse_values)))
                    record["delay_ms"].append(float(np.mean(delays) * 1000 / sampling_rate_hz))
                    record["delay_std_ms"].append(float(np.std(delays) * 1000 / sampling_rate_hz))
                    record["delta_snr_aligned_db"].append(float(np.mean(aligned_delta_snr)))

            all_results[signal_name][input_snr_db] = {
                "input_snr_measured_db": float(input_snr_measured.mean()),
                "rmse_noisy": float(np.mean([root_mean_square_error(clean_signal[scored], x[scored])
                                             for x in noisy_trials])),
                "filters": per_filter}
    return all_results


def measure_running_time(generator):
    """Running time of the loop forms in microseconds per sample - the
    per-sample work a sensor would do. Fastest of several repeats is kept."""
    random_input = generator.normal(size=TIMING_SIGNAL_LENGTH)
    timings = {name: [] for name in FILTER_NAMES}
    for filter_name in FILTER_NAMES:
        for window_size in WINDOW_SIZES:
            best_seconds = np.inf
            for _ in range(TIMING_REPEATS):
                start_time = time.perf_counter()
                LOOP_FILTERS[filter_name](random_input, window_size)
                best_seconds = min(best_seconds, time.perf_counter() - start_time)
            timings[filter_name].append(best_seconds / TIMING_SIGNAL_LENGTH * 1e6)
    return timings


# Figures

def figure_frequency_response():
    """Figure 1: magnitude response of each filter at two window sizes."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    normalized_frequency = np.linspace(0, 0.5, 2048)
    for axis, window_size in zip(axes, [5, 20]):
        for filter_name in FILTER_NAMES:
            magnitude = np.abs(frequency_response(filter_name, window_size, normalized_frequency))
            axis.plot(normalized_frequency, 20 * np.log10(np.maximum(magnitude, 1e-6)),
                      color=FILTER_COLORS[filter_name], label=filter_name)
        axis.set_ylim(-50, 3)
        axis.set_xlim(0, 0.5)
        axis.set_title(f"N = {window_size}")
        axis.set_xlabel("Normalised frequency f / fs")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("|H(f)|  (dB)")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURE_DIR, "fig1_frequency_response.png"), dpi=200)
    plt.close(figure)


def figure_waveforms(generator, best_windows):
    """Figure 2: a section of each signal, clean, noisy and filtered."""
    figure, axes = plt.subplots(2, 1, figsize=(9, 5.5))
    for axis, signal_name, (start_s, end_s) in zip(axes, ["Sensor", "Audio"],
                                                   [(0.39, 0.56), (0.195, 0.215)]):
        _, time_axis, clean_signal = TEST_SIGNALS[signal_name]()
        noisy_signal = add_white_noise(clean_signal, 5, generator)
        shown = (time_axis >= start_s) & (time_axis <= end_s)
        axis.plot(time_axis[shown] * 1000, noisy_signal[shown], color="0.75", lw=0.8,
                  label="Noisy (5 dB)")
        axis.plot(time_axis[shown] * 1000, clean_signal[shown], color="k", lw=1.6, label="Clean")
        for filter_name in FILTER_NAMES:
            window_size = best_windows[signal_name][5][filter_name]
            filtered_signal = FAST_FILTERS[filter_name](noisy_signal, window_size)
            axis.plot(time_axis[shown] * 1000, filtered_signal[shown],
                      color=FILTER_COLORS[filter_name], lw=1.1,
                      label=f"{filter_name} (N={window_size})")
        axis.set_title(f"{signal_name} signal")
        axis.set_xlabel("Time (ms)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, ncol=5, loc="upper right")
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURE_DIR, "fig2_waveforms.png"), dpi=200)
    plt.close(figure)


def figure_delta_snr(all_results):
    """Figure 3: SNR improvement against window size."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for row, signal_name in enumerate(TEST_SIGNALS):
        for column, input_snr_db in enumerate(INPUT_SNR_LEVELS_DB):
            axis = axes[row, column]
            for filter_name in FILTER_NAMES:
                record = all_results[signal_name][input_snr_db]["filters"][filter_name]
                axis.errorbar(WINDOW_SIZES, record["delta_snr_db"],
                              yerr=record["delta_snr_std_db"],
                              color=FILTER_COLORS[filter_name], marker="o", ms=3,
                              lw=1.2, capsize=2, label=filter_name)
            axis.axhline(0, color="k", lw=0.6)
            axis.set_xscale("log")
            axis.set_title(f"{signal_name}, input SNR {input_snr_db} dB", fontsize=9)
            axis.grid(alpha=0.3, which="both")
            if column == 0:
                axis.set_ylabel("Delta SNR (dB)")
            if row == 1:
                axis.set_xlabel("Window size N")
    axes[0, 0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURE_DIR, "fig3_dsnr_vs_N.png"), dpi=200)
    plt.close(figure)


def figure_delay(all_results):
    """Figure 4: measured delay against the delay predicted by theory."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    window_array = np.array(WINDOW_SIZES)
    for axis, signal_name in zip(axes, ["Sensor", "Audio"]):
        filters_record = all_results[signal_name][5]["filters"]
        sampling_rate_hz = all_results[signal_name]["sampling_rate_hz"]
        for filter_name in FILTER_NAMES:
            axis.errorbar(window_array, filters_record[filter_name]["delay_ms"],
                          yerr=filters_record[filter_name]["delay_std_ms"],
                          fmt="o", ms=3.5, color=FILTER_COLORS[filter_name],
                          capsize=2, label=f"{filter_name} measured")
            axis.plot(window_array,
                      [expected_delay_samples(signal_name, filter_name, N, sampling_rate_hz)
                       * 1000 / sampling_rate_hz for N in window_array], "--",
                      color=FILTER_COLORS[filter_name], lw=1, label=f"{filter_name} theory")
        axis.set_xlabel("Window size N")
        axis.set_ylabel("Peak time delay (ms)")
        theory_label = ("theory = low-frequency delay" if signal_name == "Sensor"
                        else f"theory = group delay at {AUDIO_TONE_HZ:.0f} Hz")
        axis.set_title(f"{signal_name} (fs = {sampling_rate_hz} Hz), input SNR 5 dB; {theory_label}",
                       fontsize=8.5)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURE_DIR, "fig4_delay_vs_N.png"), dpi=200)
    plt.close(figure)


def figure_running_time(timings):
    """Figure 5: running time per sample of the loop implementations."""
    figure, axis = plt.subplots(figsize=(6.2, 3.4))
    for filter_name in FILTER_NAMES:
        axis.plot(WINDOW_SIZES, timings[filter_name], "o-", ms=3,
                  color=FILTER_COLORS[filter_name], label=filter_name)
    axis.set_xlabel("Window size N")
    axis.set_ylabel("Running time (microseconds / sample)")
    axis.set_title("Sample-by-sample loop implementations", fontsize=9)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURE_DIR, "fig5_runtime_vs_N.png"), dpi=200)
    plt.close(figure)


def main():
    generator = np.random.default_rng(RANDOM_SEED)

    # Verify the metrics and the filters before using them.
    verification = run_verification(generator)
    print("VERIFICATION")
    print(json.dumps(verification, indent=1, default=float))

    results = run_window_sweep(generator)
    timings = measure_running_time(generator)

    # Best window = the N in the grid with the highest mean SNR improvement.
    best_windows, summary = {}, {}
    print("\nBEST WINDOW PER FILTER AND CONDITION")
    for signal_name in TEST_SIGNALS:
        best_windows[signal_name], summary[signal_name] = {}, {}
        sampling_rate_hz = results[signal_name]["sampling_rate_hz"]
        for input_snr_db in INPUT_SNR_LEVELS_DB:
            best_windows[signal_name][input_snr_db] = {}
            summary[signal_name][input_snr_db] = {}
            for filter_name in FILTER_NAMES:
                record = results[signal_name][input_snr_db]["filters"][filter_name]
                best_index = int(np.argmax(record["delta_snr_db"]))
                best_window = WINDOW_SIZES[best_index]
                best_windows[signal_name][input_snr_db][filter_name] = best_window
                summary[signal_name][input_snr_db][filter_name] = {
                    "best_N": best_window,
                    "delta_snr_db": record["delta_snr_db"][best_index],
                    "delta_snr_std_db": record["delta_snr_std_db"][best_index],
                    "rmse": record["rmse"][best_index],
                    "delay_ms": record["delay_ms"][best_index],
                    "theory_delay_ms": expected_delay_samples(signal_name, filter_name,
                                                              best_window, sampling_rate_hz)
                                       * 1000 / sampling_rate_hz,
                    "delta_snr_aligned_db": record["delta_snr_aligned_db"][best_index],
                    "runtime_us_per_sample": timings[filter_name][best_index],
                    "rmse_noisy": results[signal_name][input_snr_db]["rmse_noisy"]}
                print(f"{signal_name:6s} {input_snr_db:2d} dB {filter_name}: "
                      f"N={best_window:3d} dSNR={record['delta_snr_db'][best_index]:6.2f} dB "
                      f"RMSE={record['rmse'][best_index]:.4f} "
                      f"delay={record['delay_ms'][best_index]:.3f} ms "
                      f"time={timings[filter_name][best_index]:.3f} us/sample")

    figure_frequency_response()
    figure_waveforms(np.random.default_rng(RANDOM_SEED + 1), best_windows)
    figure_delta_snr(results)
    figure_delay(results)
    figure_running_time(timings)

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as results_file:
        json.dump({"verification": verification,
                   "window_sizes": WINDOW_SIZES,
                   "runtime_us_per_sample": timings,
                   "summary": summary,
                   "sweep": results}, results_file, indent=1, default=float)
    print("\nWrote figures/ and results.json")


if __name__ == "__main__":
    main()
