import numpy as np
from pulp import LpProblem, LpVariable, lpSum, value, LpMaximize, LpStatus, PULP_CBC_CMD
import pandas as pd

def expected_success_probability(results):
    """
    Calculate the expected success probability based on the game results.
    Parameters
    ----------
    results : list of dict
        Each dict should have keys 'morties_on_planet_jessica' and 'morties_lost'.
    Returns
    -------
    float
        Expected success probability.
    """
    total_morties = 1000 - results[-1].get('morties_in_citadel')
    base_p = 0
    for r in results:
        base_p += r.get('expected_success_probability') * r.get('morties_sent')
    return base_p / total_morties if total_morties > 0 else 0.0

def harmonic_filler(n, peak):
    if not peak:
        return None
    if peak * 10 % 10 != 5:
        raise ValueError("Peak must be a half-integer (e.g., 2.5, 3.5)")
    left_peak = int(peak - 0.5) % n
    right_peak = int(peak + 0.5) % n
    half_wave = int(n/2)

    probabilities = [0.0] * n
    probabilities[left_peak] = 1.0
    probabilities[right_peak] = 1.0

    probabilities[(left_peak + half_wave) % n] = 0.0
    probabilities[(right_peak + half_wave) % n] = 0.0

    num_steps = half_wave - 1
    cadence = 1.0 / (num_steps)

    for i in range(1, int(num_steps)):
        prob = 1.0 - i * cadence
        probabilities[(left_peak - i) % n] = prob
        probabilities[(right_peak + i) % n] = prob

    return probabilities


def sine_wave_filler(n, peak):
    if not peak:
        return None
    if peak * 10 % 10 != 5:
        raise ValueError("Peak must be a half-integer (e.g., 2.5, 3.5)")
    x = np.arange(n)
    # phase shift to align peak at desired position
    phase_shift = (peak / n) * 2 * np.pi
    probabilities = 0.5 * (1 + np.cos(2 * np.pi * x / n - phase_shift))
    return probabilities.tolist()


def circular_median(x, p_threshold=0.75, peak=True):
    x = np.array(x)
    N = len(x)
    if peak:
        ones_idx = np.where(x >= p_threshold)[0]
    else:
        ones_idx = np.where(x <= (1 - p_threshold))[0]
    if len(ones_idx) == 0:
        return None, 0
    
    data_points = len(ones_idx)

    # Convert indices to angles
    angles = 2 * np.pi * ones_idx / N

    # Convert to complex numbers on the unit circle
    points = np.exp(1j * angles)

    # Circular mean direction (vector mean)
    mean_angle = np.angle(np.mean(points))

    # Map mean_angle back to index space (0–N)
    if mean_angle < 0:
        mean_angle += 2 * np.pi
    pos = mean_angle * N / (2 * np.pi)

    # always return the midpoint between two integer indices (x.5)
    median_half = (np.floor(pos) + 0.5) % N

    return float(median_half), data_points

def estimate_circular_peak(x):
    """
    Estimate the peak (max) and min positions on a cyclic vector x of length n,
    where some entries may be missing (np.nan). Assumes there is one peak and
    the min is exactly opposite the peak (index + n/2 mod n).

    Returns:
      dict with keys:
        - 'mu' : fractional index of peak in [0, n)
        - 'min_idx' : fractional index of min = (mu + n/2) mod n
        - 'amplitude' : estimated A (peak minus baseline in cos model)
        - 'baseline' : estimated C
        - 'B1','B2' : linear coefficients (A cos phi, A sin phi)
        - 'r2' : coefficient of determination on observed entries
        - 'fitted' : fitted values for observed positions as a dict {idx: val}
    """
    x = np.asarray(x)
    n = x.size

    # observed positions
    obs_mask = ~np.isnan(x)
    if obs_mask.sum() == 0:
        raise ValueError("No observed (non-nan) entries to fit.")
    idx = np.where(obs_mask)[0]
    y = x[obs_mask].astype(float)

    # angles for observed indices
    theta = 2 * np.pi * idx / n
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # design matrix: [cos(theta), sin(theta), 1]
    X = np.column_stack([cos_t, sin_t, np.ones_like(cos_t)])

    # least squares
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)  # beta = [B1, B2, C]
    B1, B2, C = beta
    A = np.hypot(B1, B2)  # amplitude
    phi = np.arctan2(B2, B1)             # in [-pi, pi]
    if phi < 0:
        phi = phi + 2*np.pi              # map to [0, 2pi)
    mu = (phi * n) / (2*np.pi)           # fractional index in [0, n)

    # fitted values and R^2
    y_hat = X.dot(beta)
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan

    # prepare fitted dict for observed indices (helpful for debugging)
    fitted = {int(i): float(val) for i, val in zip(idx, y_hat)}

    result = {
        'mu': mu % n,
        'min_idx': (mu + n/2) % n,
        'amplitude': A,
        'baseline': C,
        'B1': B1,
        'B2': B2,
        'phi_radians': phi,
        'r2': r2,
        'fitted': fitted,
    }
    return (np.floor(mu) + 0.5) % n, (np.floor(mu + n/2) + 0.5) % n


def optimize_doors_setup(peaks):
    planet0 = sine_wave_filler(10, peaks[0].get('estimated_peak'))*100
    planet1 = sine_wave_filler(20, peaks[1].get('estimated_peak'))*50
    planet2 = sine_wave_filler(200, peaks[2].get('estimated_peak'))*5

    p0 = np.asarray(planet0)
    p1 = np.asarray(planet1)
    p2 = np.asarray(planet2)

    # sanity check: ensure same length
    if not (p0.size == p1.size == p2.size):
        raise ValueError("planet arrays must have the same length")

    # elementwise max and best-planet index (0/1/2)
    p_max = np.maximum.reduce([p0, p1, p2])
    best_planet = np.argmax(np.vstack([p0, p1, p2]), axis=0)

    df_final = pd.DataFrame({'step': list(range(1000)), 'p': p_max, 'planet': best_planet})
    return df_final


def optimize_doors(df_final: pd.DataFrame, n: int, cur: int, rem: int):
    """
    Solve the door optimization problem (with planets):
    maximize sum_i x_i * F_i
    subject to:
        1 <= sum_j x_i <= 3
        sum_ y_i <= 1
        0 <= x_i <= 3*y_i
        y_i in {0,1}
    Parameters
    ----------
    df_final : pd.DataFrame
        Must have columns ['step', 'planet', 'p'] where:
            step : int (n..1000)`
            planet : int (1..3)
            p : float (F_i, survival probability)
    n : int
        Current step
    rem: int
        Number of morties remaining
    Returns
    -------
    dict with optimal x, y, and total objective value
    """
    # Filter for the first n steps
    df = df_final[df_final["step"] >= n].copy()
    steps = [int(s) for s in sorted(df["step"].unique())]
    

    model = LpProblem("Door_Optimization", LpMaximize)

    # Define decision variables
    # x = {(i, j): cp.Variable(nonneg=True, integer = True) for i in steps for j in planets}
    # y = {(i, j): cp.Variable(boolean=True) for i in steps for j in planets}
    morties = {i: LpVariable(f"Morties_Step_{i}", lowBound=0, upBound=3, cat='Integer') for i in steps}

    # Objective
    F = {row.step: row.p for row in df.itertuples()}
    objective = (lpSum([(F[i] * morties[i]) for i in steps]) + cur) / 1000
    model += objective, "Expected Survival Probability"

    # Constraints
    # no more than x morties sent overall
    model += sum([morties[i] for i in steps]) <= rem, f"Max_Morties_Remaining"

    # the only steps with 0 morties are the steps after rem is exhausted within the opimization
    for i in steps[1:]:
        model += 3*morties[i-1] >= morties[i], f"No_Skipped_Steps_{i}"

    
    # Problem
    solver = PULP_CBC_CMD(msg=False)    
    model.solve(solver)

    
    result = {
        "status": LpStatus[model.status],
        "objective_value": value(model.objective),
        "strategy": None,
        "probability_thresholds": {1: 0.8, 2: 0.8, 3: 1.0} #default values
    }

    # Build a per-step strategy: best planet (highest morties) for each step
    if result["status"] != "Optimal":
        print(result)
        print(n, rem, steps)
        return result
    
    strategy = {}
    morty_thresholds = {1: 0.0, 2: 0.0, 3: 1.0}
    for i in steps:
        planet = int(df_final.loc[df_final['step'] == i, 'planet'].iloc[0])
        morty = morties[i].varValue
        if morty > 0:
            strategy[int(i)] = {"planet": planet, "morties": morty, "probability": F[i]}
            if morty_thresholds[morty] < F[i]:
                morty_thresholds[morty] = F[i]
    morty_thresholds[2] = max(morty_thresholds[2], morty_thresholds[1])

    result["strategy"] = strategy
    result["probability_thresholds"] = morty_thresholds

    return result


def optimize_doors_chance(df_final: pd.DataFrame, n: int, cur: int, rem: int, target_success: int, scenarios: int = 1000, seed = None):
    """
    DOES NOT CONVERGE YET!
    
    Seed: pass in a seed for reproducibility in debugging /scenario comparison

    Scenario-based SAA where all morties sent in a single step succeed or fail together.
    - df_final must have columns ['step','planet','p']
    - decisions: integer y_i in {0..3} morties at each step i
    - scenarios: Monte-Carlo sampled Bernoulli outcomes per step
    Returns: dict with estimated probability and variable assignments
    """
    rng = np.random.default_rng(seed)
    df = df_final[df_final["step"] >= n].copy()
    steps = [int(s) for s in sorted(df["step"].unique())]
    if len(steps) == 0:
        return {"status": "NoSteps", "probability": 0.0}

    # map step -> survival prob and step index
    F = {row.step: row.p for row in df.itertuples()}
    step_to_idx = {s: idx for idx, s in enumerate(steps)}
    S = scenarios

    # simulate one Bernoulli per step per scenario (collective outcome)
    # outcomes shape: (S, len(steps)), values 0/1
    outcomes = rng.random(size=(S, len(steps))) < np.array([F[s] for s in steps])

    model = LpProblem("Chance_SAA_Collective", LpMaximize)
    # y_i = number of morties sent at step i (integer 0..3)
    y = {i: LpVariable(f"y_{i}", lowBound=0, upBound=3, cat="Integer") for i in steps}
    # z_s = 1 if scenario s meets target_success
    z = {s: LpVariable(f"z_{s}", cat="Binary") for s in range(S)}

    # total morties constraint
    model += lpSum([y[i] for i in steps]) <= rem, "Total_Morties_Limit"

    # the only steps with 0 morties are the steps after rem is exhausted within the opimization
    for i in steps[1:]:
        model += 3*y[i-1] >= y[i], f"No_Skipped_Steps_{i}"

    # link z_s to scenario survivors using big-M:
    # survivors_s = sum_i (outcome[s, idx]* y_i)
    for s in range(S):
        model += lpSum([outcomes[s, step_to_idx[i]] * y[i] for i in steps]) + cur >= target_success * z[s], f"Scenario_target_{s}"

    # objective: maximize number of scenarios meeting target
    model += lpSum([z[s] for s in range(S)]), "Max_Satisfied_Scenarios"

    solver = PULP_CBC_CMD(msg=False)
    # model.solve(solver)
    model.solve()

    status = LpStatus[model.status]
    satisfied = sum(int(z[s].varValue) for s in range(S))
    prob_est = satisfied / S


    result = {
        "status": LpStatus[model.status],
        "estimated_probability": prob_est,
        "satisfied_scenarios": satisfied,
        "scenarios": S,
        "strategy": None,
        "probability_thresholds": {1: 0.8, 2: 0.8, 3: 1.0} #default values
    }

    # Build a per-step strategy: best planet (highest morties) for each step
    if result["status"] != "Optimal":
        print(result)
        print(n, rem, steps)
        return result


    strategy = {}
    morty_thresholds = {1: 0.0, 2: 0.0, 3: 1.0}
    for i in steps:
        num = y[i].varValue
        if num > 0:
            planet = int(df.loc[df['step'] == i, 'planet'].iloc[0])
            strategy[i] = {"planet": planet, "morties": num, "probability": F[i]}
            if morty_thresholds[num] < F[i]:
                morty_thresholds[num] = F[i]
    morty_thresholds[2] = max(morty_thresholds[2], morty_thresholds[1])

    result = {
        "status": status,
        "estimated_probability": prob_est,
        "satisfied_scenarios": satisfied,
        "scenarios": S,
        "strategy": strategy
    }

    return result

#---------------------------------------------------
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import os
import time

def _compute_peak_combo(args):
    i, j, k = args
    peaks = {
        0: {'estimated_peak': i + 0.5},
        1: {'estimated_peak': j + 0.5},
        2: {'estimated_peak': k + 0.5},
    }
    df_final = optimize_doors_setup(peaks)
    strategy = optimize_doors(df_final, 0, 0, 1000)
    # prefer explicit key if available
    estimated_probability = strategy.get('objective_value', None)
    return (i + 0.5, j + 0.5, k + 0.5, estimated_probability)

if __name__ == "__main__":
    all_peaks_file = 'all_peak_combinations.csv'
    combos = list(product(range(10), range(20), range(200)))
    total = len(combos)
    print("CPUS:", os.cpu_count(), "Total Combos:", total)
    chunksize = 50
    max_workers = max(1, os.cpu_count() - 1)

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as exe, open(all_peaks_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['peak_planet_0', 'peak_planet_1', 'peak_planet_2', 'estimated_probability'])

        futures = {exe.submit(_compute_peak_combo, c): c for c in combos}
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                row = fut.result()
            except Exception as e:
                row = ("ERROR", str(futures[fut]), str(e))
            writer.writerow(row)
            file.flush()
            os.fsync(file.fileno())
            if done % chunksize == 0 or done == total:
                elapsed = time.perf_counter() - start
                avg = elapsed / done
                eta = (total - done) * avg
                print(f"Processed {done}/{total} ({done/total:.1%}), elapsed {elapsed:.1f}s, ETA {eta:.1f}s", flush=True)

    # chance testing
    # peaks = {
    #     0: {'estimated_peak': 8.5},
    #     1: {'estimated_peak': 4.5},
    #     2: {'estimated_peak': 80.5},
    # }
    # df_final = optimize_doors_setup(peaks)
    # strategy = optimize_doors_chance(df_final, 11, 20, 970, 920, scenarios=1000, seed=42)
    # print(strategy)