# import cvxpy as cp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

def data_agg():
    df_2 = pd.read_csv('sphinx_challenge_results_planet2.csv')
    df_2['step'] = df_2.index
    df_2['p'] = df_2['survived'].astype(int)

    df_1 = pd.read_csv('sphinx_challenge_results_planet1.csv')
    df_1['step'] = df_1.index
    df_1['p'] = df_1['survived'].astype(int)

    df_0 = pd.read_csv('sphinx_challenge_results_planet0.csv')
    df_0['step'] = df_0.index
    df_0['p'] = df_0['survived'].astype(int)

    df_final = pd.concat([df_0[['step', 'p']].assign(door = 0), df_1[['step', 'p']].assign(door = 1), df_2[['step', 'p']].assign(door = 2)])
    signal = df_final.pivot(index='step', values='p', columns='door')[2].values
    return signal
    # print(df_final.pivot(index='step', values='p', columns='door'))

def dominant_frequency(signal):
    # === PARAMETERS ===
    # signal: 1D numpy array of binary values (0/1) representing survival probabilities over time steps
    # === PREPROCESS: remove mean & apply window ===
    fs = 1  # Sampling steps

    signal_centered = signal - np.mean(signal)
    windowed_signal = signal_centered * np.hanning(len(signal_centered))

    # === FOURIER TRANSFORM ===
    fft_vals = np.fft.fft(windowed_signal)
    fft_freqs = np.fft.fftfreq(len(windowed_signal), 1 / fs)

    # === KEEP POSITIVE FREQUENCIES ===
    positive_freqs = fft_freqs[:len(fft_freqs)//2]
    fft_pos = fft_vals[:len(fft_vals)//2]
    # magnitude = np.abs(fft_vals[:len(fft_vals)//2])
    magnitude = np.abs(fft_pos)

    # === FIND DOMINANT FREQUENCY ===
    dominant_idx = np.argmax(magnitude)
    dominant_frequency = positive_freqs[dominant_idx]
    print(f"Dominant frequency: {dominant_frequency:.6f} Hz")
    return dominant_frequency, dominant_idx, positive_freqs, magnitude, fft_pos, windowed_signal

def cycle_distribution_analysis(signal, dominant_frequency):
    # === ESTIMATE START OFFSET / PHASE ===
    if dominant_frequency <= 0:
        print("No periodic component found.")
    else:
        # integer period (in steps). round to nearest whole step for indexing
        period = int(round(1.0 / dominant_frequency))
        print(f"Estimated period (steps): {period}")

        # 1) average probability per phase index (0..period-1)
        idx = np.arange(len(signal))
        mods = idx % period
        mean_p_by_phase = np.zeros(period)
        counts_by_phase = np.zeros(period, dtype=int)
        for k in range(period):
            sel = mods == k
            counts_by_phase[k] = sel.sum()
            mean_p_by_phase[k] = signal[sel].mean() if sel.any() else 0.0

        # integer best (most common ON position / highest mean prob)
        best_mod = int(np.argmax(mean_p_by_phase))
        print(f"Integer best phase (0..{period-1}): {best_mod}  mean p={mean_p_by_phase[best_mod]:.3f}  count={counts_by_phase[best_mod]}")

        # 2) fractional peak: circular center-of-mass weighted by sample probabilities
        thetas = 2.0 * np.pi * idx / period
        z = np.sum(signal * np.exp(1j * thetas))  # complex vector sum
        if np.abs(z) < 1e-12:
            frac_peak = float(best_mod)
        else:
            angle = np.angle(z)  # [-pi,pi]
            frac_peak = (angle / (2.0 * np.pi) * period) % period
        print(f"Fractional (center-of-mass) peak inside period: {frac_peak:.3f} steps (0..{period-1})")

        # 3) optional: compute histogram of ON indices (if signal is binary 0/1)
        on_idx = np.where(signal > 0.5)[0]
        if on_idx.size:
            on_mods = on_idx % period
            on_counts = np.bincount(on_mods, minlength=period)
            on_best = int(np.argmax(on_counts))
            print(f"Most common ON index modulo period: {on_best} (seen {on_counts[on_best]} times)")
        else:
            print("No ON samples (signal > 0.5) found.")

        # 4) plot mean probability across the cycle
        plt.figure(figsize=(8,3))
        plt.bar(np.arange(period), mean_p_by_phase, width=1.0, align='center')
        plt.axvline(best_mod, color='red', linestyle='--', label=f"int peak={best_mod}")
        plt.axvline(frac_peak, color='orange', linestyle=':', label=f"frac peak={frac_peak:.2f}")
        plt.xlabel(f"index mod {period}")
        plt.ylabel("mean probability")
        plt.title("Mean p at each position inside one cycle")
        plt.legend()
        plt.tight_layout()
        plt.show()




def other_frequency_detector(fft_pos, positive_freqs, windowed_signal, dominant_idx, dominant_frequency, magnitude):
    if dominant_frequency > 0:
        # FFT-phase based estimate
        phase = np.angle(fft_pos[dominant_idx])
        period = 1.0 / dominant_frequency  # in sampling steps
        time_offset = (-phase) / (2 * np.pi * dominant_frequency)  # in steps
        time_offset_mod = time_offset % period
        print(f"FFT-phase offset: {time_offset_mod:.6f} steps (period {period:.6f})")

        # Hilbert-based instantaneous phase (more robust for non-stationary signals)
        try:
            analytic = hilbert(windowed_signal)
            inst_phase = np.unwrap(np.angle(analytic))
            phase0 = inst_phase[0]
            t0_hilbert = (-phase0) / (2 * np.pi * dominant_frequency)
            t0_hilbert_mod = t0_hilbert % period
            print(f"Hilbert-based offset: {t0_hilbert_mod:.6f} steps")
        except Exception as e:
            print("Hilbert method skipped (scipy not available):", e)

        # Correlation with a reference sinusoid (integer-lag estimate)
        t = np.arange(len(windowed_signal))
        ref = np.sin(2 * np.pi * dominant_frequency * t)
        corr = np.correlate(windowed_signal, ref, mode='full')
        lag = np.argmax(corr) - (len(windowed_signal) - 1)
        lag_mod = lag % period
        print(f"Correlation lag: {lag:.6f} steps (mod period {lag_mod:.6f})")
    else:
        print("Dominant frequency is zero (no periodic component).")

    # === PLOT RESULTS ===
    plt.figure(figsize=(10, 4))
    plt.plot(positive_freqs, magnitude, lw=1.5)
    plt.title("Frequency Spectrum of Binary Signal")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()