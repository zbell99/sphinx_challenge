import requests
import enum
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt
import csv
import traceback

import helpers

class StatusMessages(enum.Enum):
    ONE = "Sometimes science is more art than science, Morty."
    TWO = "Wubba lubba dub dub!"
    THREE = "Nobody exists on purpose. Nobody belongs anywhere. We're all going to die. Come save some Morties."
    FOUR = "I'm not looking for judgement, just a yes or no. Can you save these Morties?"
    FIVE = "Listen Morty, I hate to break it to you, but what people call 'love' is just a chemical reaction."
    SIX = "I'm a scientist; because I invent, transform, create, and destroy for a living."
    SEVEN = "You pass butter. Just kidding, you save Morties."
    EIGHT = "Your boos mean nothing, I've seen what makes you cheer!"
    NINE = "Quantum carburetor? Jesus, Morty. You can't just add a sci-fi word to a car word."
    TEN = "Existence is pain to a Meeseeks... and also to Morties on the wrong planet."
    ELEVEN = "To live is to risk it all, otherwise you're just an inert chunk of randomly assembled molecules."
    TWELVE = "This is why you don't freeze time, you guys. It's incredibly irresponsible."
    THIRTEEN = "Get your sh*t together. Get it all together, and put it in a backpack."
    FOURTEEN = "That's planning for failure, Morty. Even dumber than regular planning."
    FIFTEEN = "Don't break an arm jerking yourself off."
    SIXTEEN = "Keep going! Or don't. I'm not your dad."
    SEVENTEEN = "Get Schwifty!"


class SphinxChallenge:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = 'https://challenge.sphinxhq.com/api/mortys/'
        self.headers = {
            'Authorization': f'Bearer {self.api_key}'
        }
        self.results = []
        self.remaining = 1000
        self.curr_success = 0
        self.curr_steps = 0

        # Three-planet streaming phasor manager (planet 0: N=10, 1: N=20, 2: N=200)
        self.planet_manager = helpers.ThreePlanetManager(Ns=(10,20,200))
        # print(self.planet_manager.Ns)
        # print(self.planet_manager.phasors)


    def get_status(self):
        response = requests.get(f'{self.base_url}status/', headers=self.headers)
        try: 
            res = response.json()
        except ValueError:
            print("Response content is not valid JSON")
            res = response.text
            
        return res, response.status_code


    def start_game(self):
        self.results = []
        self.remaining = 1000
        self.curr_success = 0
        self.curr_steps = 0
        self.planet_manager.reset()

        response = requests.post(f'{self.base_url}start/', headers=self.headers)
        try: 
            res = response.json()
        except ValueError:
            print("Response content is not valid JSON")
            res = response.text
            
        return res, response.status_code
    

    def portal(self, planet, morties):
        payload = {
            'planet': int(planet),
            'morty_count': int(morties)
        }
        # print(f"Opening portal to planet {planet} with {morties} morties...")
        response = requests.post(f'{self.base_url}portal/', headers=self.headers, json=payload)
        try: 
            res = response.json()
        except ValueError:
            # print("Response content is not valid JSON")
            res = {}
            
        return res, response.status_code
    

    def record_response(self, chosen_planet, num_morties, p=0.5):
        response, code = self.portal(chosen_planet, num_morties)
        if response:
            response['planet'] = int(chosen_planet)
            response['code'] = code
            response['expected_success_probability'] = p
            self.results.append(response)
            
            self.remaining = response.get('morties_in_citadel', self.remaining)
            self.curr_success = response.get('morties_on_planet_jessica', self.curr_success)
            self.curr_steps = response.get('steps_taken', self.curr_steps)

            # update streaming phasor manager so each new API response updates planet state
            try:
                # compute cycle index for this planet (wrap by planet period)
                cycle_idx = response.get('steps_taken') % self.planet_manager.Ns[chosen_planet]
                # print(f"Cycle index for planet {chosen_planet}: {cycle_idx}")
                # observed probability for this API response: 1.0 if survived True else 0.0
                p_obs = 1.0 if response.get('survived') else 0.0
                # print(f"Updating phasor for planet {chosen_planet} at cycle index {cycle_idx} with observed p={p_obs}")
                self.planet_manager.update(planet=chosen_planet, idx=cycle_idx, p=p_obs)
            except Exception:
                print("Phasor update failed")
                pass
        else:
            print(f"Error: No response received for portal to planet {chosen_planet} with {num_morties} morties. Trying again.")
            self.record_response(chosen_planet=chosen_planet, num_morties=num_morties, p=p)
        return
    

    def naive_exploration(self):
        chosen_planet = int(np.random.randint(0, 3))
        self.record_response(chosen_planet=chosen_planet, num_morties=1)
        return
    

    def initial_exploration(self):
        self.record_response(chosen_planet=1, num_morties=1)
        self.record_response(chosen_planet=2, num_morties=1)
        self.record_response(chosen_planet=0, num_morties=1)

        return
    

    def initial_exploration_alternate(self):
        self.record_response(chosen_planet=0, num_morties=1)
        self.record_response(chosen_planet=1, num_morties=1)
        for _ in range(3):
            # use weighted sampling based on planet success curves (first 9 steps)
            peaks = self.estimate_peaks()
            peaks_list = [peaks[0]['estimated_peak'], peaks[1]['estimated_peak']]
            p0 = helpers.sine_wave_filler(10, peaks_list[0])
            p1 = helpers.sine_wave_filler(20, peaks_list[1])

            # ensure numpy arrays for probability math and only consider steps 0..8
            p0_arr = np.asarray(p0[:9], dtype=float)
            p1_arr = np.asarray(p1[:9], dtype=float)

            # fallback to uniform if any issues (e.g., sum == 0 or NaNs)
            if not np.isfinite(p0_arr).all() or p0_arr.sum() == 0:
                p0_arr = np.ones(9, dtype=float)
            if not np.isfinite(p1_arr).all() or p1_arr.sum() == 0:
                p1_arr = np.ones(9, dtype=float)

            p0_probs = p0_arr / p0_arr.sum()
            p1_probs = p1_arr / p1_arr.sum()

            # choose four unique steps alternating planets: p1, p0, p1, p0
            chosen = [2] * 9

            i1 = int(np.random.choice(range(9), p=p1_probs))
            chosen[i1] = 1

            avail2 = [i for i in range(9) if i != i1]
            p0_avail = p0_probs[avail2]
            p0_avail = p0_avail / p0_avail.sum()
            i2 = int(np.random.choice(avail2, p=p0_avail))
            chosen[i2] = 0

            avail3 = [i for i in range(9) if i not in (i1, i2)]
            p1_avail = p1_probs[avail3]
            p1_avail = p1_avail / p1_avail.sum()
            i3 = int(np.random.choice(avail3, p=p1_avail))
            chosen[i3] = 1

            avail4 = [i for i in range(9) if i not in (i1, i2, i3)]
            p0_avail2 = p0_probs[avail4]
            p0_avail2 = p0_avail2 / p0_avail2.sum()
            i4 = int(np.random.choice(avail4, p=p0_avail2))
            chosen[i4] = 0

            for step in range(9):
                if chosen[step] != 2:
                    self.record_response(chosen_planet=chosen[step], num_morties=1)
                else:
                    self.record_response(chosen_planet=2, num_morties=3)    
        return
    

    def learning_exploration(self, num_attempts, peaks = None):
        params = {
            'num_attempts': num_attempts,
            'peaks': peaks
        }
        if not peaks:
            # print("Using manual peaks for learning exploration:", peaks)
            # estimated_peaks = game.estimate_peaks(graph=False)
            estimated_peaks = game.get_streaming_or_batch_peaks(min_weight=1e-8)
            params['peaks'] = estimated_peaks
            params['num_morties'] = 1

        # print("Starting learning exploration with params:", params)
        game.exploration(rules=params)
        return


    def exploration(self, rules = {}):
        """
        rules can include:
        - peaks: manual dict of estimated peaks per planet {0: peak0, 1: peak1, 2: peak2}
        - num_attempts: int, number of exploration attempts to make
        - remaining_target: int, target number of morties remaining in citadel to stop exploration
        - num_morties: int, number of morties to send each attempt
        - shiny_hunting: dict, parameters for shiny hunting strategy 
        """
        remaining_target = rules.get('remaining_target', 0)
        num_attempts = rules.get('num_attempts', 1)
        num_morties = rules.get('num_morties', None)
        peaks_init = rules.get('peaks', None)

        if not num_morties:
            if peaks_init:
                df = self.planet_manager.to_schedule(peaks_init)
            else:
                # df = helpers.optimize_doors_setup(self.estimate_peaks())
                df = self.planet_manager.to_schedule(self.get_streaming_or_batch_peaks(min_weight=5))
            strategy = helpers.optimize_doors(df, self.curr_steps + 1, self.curr_success, self.remaining)
            # print("Initial Thresholds:", strategy['probability_thresholds'], " Objective Value:", strategy['objective_value'])
            required_p = (915 - self.curr_success) / self.remaining
            if required_p > 1.0:
                return f"low expected value: required p for 915 - {required_p:.3f}"
            if strategy['objective_value'] < 0.875 and self.curr_success/(1000 - self.remaining) < 0.86:
                # print("Low expected value:", strategy['objective_value'])
                return f"low expected value {strategy['objective_value']:.3f}"

            if 'shiny_hunting' in rules:
                strategy = self.shiny_hunting(rules['shiny_hunting'], strategy, required_p)

        attempts = 0
        while self.remaining > remaining_target and attempts < num_attempts:
            if peaks_init and attempts == 0:
                peaks = peaks_init
            else:
                # prefer streaming phasor estimates when available, fallback to batch if low weight
                peaks = self.get_streaming_or_batch_peaks(min_weight=5)
                # print("Using streaming phasor peaks for exploration:", peaks)
                # peaks2 = self.estimate_peaks(graph=False)
                # print("Using batch estimated peaks for exploration:", peaks2)
            attempts += 1

            ### DUMB LIMITING LOGIC FOR MANUAL PEAKS ###
            if peaks_init and self.curr_steps < 20: # only use manual peaks for first attempt
                peaks[2]['estimated_peak'] = peaks_init[2]['estimated_peak']
                for p in (0, 1):
                    if not peaks[p]['estimated_peak']:
                        peaks[p]['estimated_peak'] = peaks_init[p]['estimated_peak']
            ###########################################

            # print("Exploration Attempt", self.curr_steps+1, "with peaks:", {k: v['estimated_peak'] for k, v in peaks.items()})

            planet0 = helpers.sine_wave_filler(10, peaks[0].get('estimated_peak'))
            planet1 = helpers.sine_wave_filler(20, peaks[1].get('estimated_peak'))
            planet2 = helpers.sine_wave_filler(200, peaks[2].get('estimated_peak'))

            p0 = planet0[(self.curr_steps + 1) % len(planet0)]
            p1 = planet1[(self.curr_steps + 1) % len(planet1)]
            p2 = planet2[(self.curr_steps + 1) % len(planet2)]

            planet = [p0, p1, p2]

            # chosen_planet = helpers.random_exploration(planet, deviation = 0.00005*remaining)
            best_prob = max(planet)
            tolerance = 0.01  # or a larger value if you want "close" to mean within, say, 0.01
            planet_options = [i for i, p in enumerate(planet) if np.isclose(p, best_prob, atol=tolerance)]
            chosen_planet = int(np.random.choice(planet_options))

            # print(f"Attempt {curr_step}: Chosen Planet {chosen_planet} with probability {planet[chosen_planet]} and options {planet}")

            if not num_morties:
                if planet[chosen_planet] >= strategy['probability_thresholds'][2]:
                    morties = 3
                elif planet[chosen_planet] >= strategy['probability_thresholds'][1]:
                    morties = 2
                else:
                    morties = 1
            else:
                morties = num_morties

            ### DUMB LIMITING LOGIC FOR MANUAL PEAKS ###
            if self.curr_steps<90 and chosen_planet != 2:
                # limit to 1 morty on non-planet 2 for first attempt with manual peaks
                morties = 1
            ###########################################

            morties = min(morties, self.remaining)

            # print(f"Attempt {attempts}: Sending {morties} Morties to Planet {chosen_planet} (p={planet[chosen_planet]:.4f})")
            self.record_response(chosen_planet, morties, planet[chosen_planet])
            # print(f"Attempt {attempts}: Sent {num_morties} Morties to Planet {chosen_planet}. Remaining in citadel: {remaining}.")
        return


    def estimate_peaks(self, graph=False):
        # build a clean DataFrame from results
        df = pd.DataFrame(self.results).copy()
        df['survived'] = df['survived'].astype(bool)  # ensure boolean

        # cycle lengths per planet (use global steps_taken)
        cycle_lens = {0: 10, 1: 20, 2: 200}
        lens_series = df['planet'].map(cycle_lens)

        # vectorized cycle step (keeps global steps_taken semantics)
        df['cycle_step'] = df['steps_taken'] % lens_series

        success_rates = {}
        for planet, length in cycle_lens.items():
            dfp = df.loc[df['planet'] == planet]
            rates = dfp.groupby('cycle_step')['survived'].mean().reindex(range(length), fill_value=np.nan).values
            counts = dfp.groupby('cycle_step')['survived'].count().reindex(range(length), fill_value=0).values
            success_rates[planet] = {'rates': rates.tolist(), 'counts': counts.tolist(), 'estimated_peak': None}
        # print(success_rates)

        peaks = self.get_streaming_or_batch_peaks(min_weight=1e-8)
        for planet, rates in success_rates.items():
            # rates['estimated_peak'], rates['estimated_trough'] = helpers.estimate_circular_peak(rates['rates'])
            rates['estimated_peak'] = peaks[planet]['estimated_peak']
            rates['estimated_trough'] = (rates['estimated_peak'] + cycle_lens[planet]/2) % cycle_lens[planet]
            # print(f"Planet {planet} Estimated Peak at cycle step {rates['estimated_peak']}")

        def plot_success_rates(graph_name):
            n = len(cycle_lens)
            fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), sharey=False)
            if n == 1:
                axes = [axes]

            for ax, (planet, length) in zip(axes, cycle_lens.items()):
                dfp = df.loc[df['planet'] == planet]
                agg = dfp.groupby('cycle_step')['survived'].agg(
                    success=lambda s: (s == True).sum(),
                    failure=lambda s: (s == False).sum(),
                    missing=lambda s: s.isna().sum()
                ).reindex(range(length), fill_value=0)

                x = np.arange(length)
                missing = agg['missing'].values
                failure = agg['failure'].values
                success = agg['success'].values

                # stacked bars: missing at bottom, then failure (0), then success (1)
                ax.bar(x, missing, color='#d3d3d3', label='missing')
                ax.bar(x, failure, bottom=missing, color='#ff9999', label='failure (0)')
                ax.bar(x, success, bottom=missing+failure, color='#66c2a5', label='success (1)')
                if success_rates[planet]['estimated_peak'] is not None:
                    ax.axvline(success_rates[planet]['estimated_peak'], color='blue', linestyle='--', label='Estimated Peak')
                if success_rates[planet]['estimated_trough'] is not None:
                    ax.axvline(success_rates[planet]['estimated_trough'], color='orange', linestyle='--', label='Estimated Trough')

                ax.set_title(f'Planet {planet} — Counts per Cycle Step (missing / 0 / 1)')
                ax.set_xlabel('Cycle Step')
                ax.set_ylabel('Count')
                ax.set_xlim(-0.5, length - 0.5)
                # ax.legend()

            plt.tight_layout()
            plt.savefig(graph_name)
            plt.close()
        
        if graph:
            plot_success_rates(f"success_rates_phasor_{len(df)}.png")

        return success_rates
    
    def get_streaming_or_batch_peaks(self, min_weight=5):
        """
        Return peaks preferring streaming phasor estimates when phasor effective weight >= min_weight.
        Otherwise fall back to the batch estimate_peaks().
        Returns mapping {planet: {'estimated_peak': x}}
        """
        defaults = {
            0: 5.5,
            1: 2.5,
            2: 36.5
        }
        pm = self.planet_manager.peak_all(snap_half=True, min_weight=1e-8)
        # if any planet has insufficient weight, use batch
        # for i, res in pm.items():
        #     peak = res.get('estimated_peak', None)
        #     details = res.get('details', None)

        #     if peak is None or (details is None) or details.get('effective_weight', 0) < min_weight:
        #         return self.estimate_peaks()
        for i , res in pm.items():
            if res.get('details', {}).get('effective_weight', 0) < min_weight:
                pm[i]['estimated_peak'] = defaults.get(i, None)
        # all planets ok, return simple mapping
        return {i: {'estimated_peak': pm[i]['estimated_peak']} for i in pm}


    def shiny_hunting(self, rules, strategy, required_p):
        for p, adj in rules.items():
            if required_p >= p:
                print(f"Applying shiny hunting adjustments for required p={required_p:.3f} >= {p}")
                strategy['probability_thresholds'][1] -= adj[0]
                strategy['probability_thresholds'][2] -= adj[1]
                break
        return strategy
    

    def close_peak_checker(self):
        estimated_peaks = self.get_streaming_or_batch_peaks(min_weight=1e-8)
        peak_diff = abs(estimated_peaks[0]['estimated_peak'] - estimated_peaks[1]['estimated_peak']) % 10
        if peak_diff < 3.0 or peak_diff > 7.0:
            # print(f"*** Close Peaks: {peak_diff:.2f}) ***")
            return True
        return False

def naive_game():
    game.start_game()
    game.initial_exploration()
    # counter = 0
    while game.remaining > 0:
        # counter += 1
        # print(f"Naive Exploration Step {counter} with {game.remaining} Morties remaining...")
        game.naive_exploration()
        if game.curr_steps % 50 == 0 or (game.curr_steps < 50 and game.curr_steps % 10 == 0):
            estimated_peaks = game.estimate_peaks(graph=False)
            response, _ = game.get_status()
            if response:
                success = response.get('morties_on_planet_jessica')
                fail = response.get('morties_lost')
                print(f"Status after {game.curr_steps} steps: {success / (fail + success):.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
                print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
                # print(f"Median Peaks: {estimated_peaks[0]['median_peak']}, {estimated_peaks[1]['median_peak']}, {estimated_peaks[2]['median_peak']}")
                # print(f"Median Troughs: {estimated_peaks[0]['median_trough']}, {estimated_peaks[1]['median_trough']}, {estimated_peaks[2]['median_trough']}")
            else:
                print("No status response received.")
def run():
    game.start_game()

    # game.initial_exploration()
    # game.initial_exploration_alternate()
    # response, _ = game.get_status()
    # if response:
    #     success = response.get('morties_on_planet_jessica')
    #     fail = response.get('morties_lost')
    #     rate = success / (fail + success)
    #     print(f"Status after {game.curr_steps} steps: {rate:.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
    #     if rate < 0.70:
    #         return "bad luck initial exploration"
    #     # print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
    #     # print(f"Median Peaks: {estimated_peaks[0]['median_peak']}, {estimated_peaks[1]['median_peak']}, {estimated_peaks[2]['median_peak']}")
    #     # print(f"Median Troughs: {estimated_peaks[0]['median_trough']}, {estimated_peaks[1]['median_trough']}, {estimated_peaks[2]['median_trough']}")
    # else:
    #     print("No status response received.")

    # estimated_peaks = game.estimate_peaks(graph=False)
    # estimated_peaks = game.get_streaming_or_batch_peaks(min_weight=1e-8)
    peaks = {
        0: {"estimated_peak": 5.5},
        1: {"estimated_peak": 2.5},
        2: {"estimated_peak": 36.5}
    }
    game.learning_exploration(num_attempts=20, peaks=peaks)
    response, _ = game.get_status()
    if response:
        success = response.get('morties_on_planet_jessica')
        fail = response.get('morties_lost')
        rate = success / (fail + success)
        print(f"Status after {game.results[-1]['steps_taken']} steps: {rate:.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
        if rate < 0.60:
            return "bad luck initial exploration"
        
    for i in range(30):
        game.record_response(chosen_planet=2, num_morties=3)

    response, _ = game.get_status()
    if response:
        success = response.get('morties_on_planet_jessica')
        fail = response.get('morties_lost')
        rate = success / (fail + success)
        print(f"Status after {game.results[-1]['steps_taken']} steps: {rate:.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
        if rate < 0.75:
            return "bad luck initial exploration"
    

    upd_peaks = game.get_streaming_or_batch_peaks(min_weight=5)
    if upd_peaks[0]['estimated_peak'] is not None:
        peaks[0]['estimated_peak'] = upd_peaks[0]['estimated_peak']
    if upd_peaks[1]['estimated_peak'] is not None:
        peaks[1]['estimated_peak'] = upd_peaks[1]['estimated_peak']
    
    game.learning_exploration(num_attempts=20, peaks=peaks)

    response, _ = game.get_status()
    if response:
        success = response.get('morties_on_planet_jessica')
        fail = response.get('morties_lost')
        rate = success / (fail + success)
        print(f"Status after {game.results[-1]['steps_taken']} steps: {rate:.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
        if rate < 0.80:
            return "bad luck initial exploration"


    shiny_hunting_rules = {}   
    
    # print(f"Estimated Peaks after Secondary Exploration: \n  Planet 0: {estimated_peaks[0]['estimated_peak']} \n  Planet 1: {estimated_peaks[1]['estimated_peak']} \n  Planet 2: {estimated_peaks[2]['estimated_peak']}")

    while game.remaining > 0:
        if game.curr_steps <= 60:
            num_attempts = 10
        else:
            num_attempts = 50
        runner = game.exploration(rules={'num_attempts': num_attempts, "shiny_hunting": shiny_hunting_rules})
        if runner and "low expected value" in runner:
            return runner
        # estimated_peaks = game.get_streaming_or_batch_peaks()
        # print(f"Estimated Peaks after further Exploration: {float(estimated_peaks[0]['estimated_peak'])} {float(estimated_peaks[1]['estimated_peak'])} {float(estimated_peaks[2]['estimated_peak'])}")

        if game.curr_steps % 50 >= 0 and game.curr_steps % 50 < num_attempts and game.curr_steps > 100:
            # if game.close_peak_checker():
            #     return "close peaks"
            # peaks_g = game.estimate_peaks(graph=True)
            
            response, _ = game.get_status()
            if response:
                success = response.get('morties_on_planet_jessica')
                fail = response.get('morties_lost')
                print(f"Status after {game.curr_steps} steps: {success / (fail + success):.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
                # print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
                # print(f"Median Peaks: {estimated_peaks[0]['median_peak']}, {estimated_peaks[1]['median_peak']}, {estimated_peaks[2]['median_peak']}")
                # print(f"Median Troughs: {estimated_peaks[0]['median_trough']}, {estimated_peaks[1]['median_trough']}, {estimated_peaks[2]['median_trough']}")
            else:
                print("No status response received.")
    
    #FINAL STATUS
    response, _ = game.get_status()
    if response:
        success = response.get('morties_on_planet_jessica')
        fail = response.get('morties_lost')
        expected_p = helpers.expected_success_probability(results=game.results)
        print(f"Final Result: {success / (fail + success):.2%} success rate")
        print(f"Expected Success Probability: {expected_p:.2%}")
    else:
        print("No status response received.")
    
    return "completed"
        

if __name__ == '__main__':
    game = SphinxChallenge('YOUR_API_KEY_HERE')
    # print("Starting Sphinx Challenge Game...")
    # naive_game()
    # run()
    deaths=0

    with open('game_results_best_peaks.csv', mode='a', newline='') as file:
        writer = csv.writer(file)
        # writer.writerow(['iteration', 'reason', 'remaining', 'success_rate', 'peak_planet_0', 'peak_planet_1', 'peak_planet_2', 'expected_success_probability', 'raw_result'])
        for i in range(1, 100000):
            print(f"\n=== RUNNING GAME ITERATION {i} ===\n")
            try:
                status = run()
                if status != "completed":
                    print(f"Game ended early due to: {status}")
                if status == "bad luck initial exploration":
                    continue
                peaks = game.get_streaming_or_batch_peaks(min_weight=1e-8)
                # peaks = game.estimate_peaks(graph=False)
                writer.writerow([i,
                                status,
                                game.results[-1]['morties_in_citadel'],
                                game.results[-1]['morties_on_planet_jessica'] / (1000 - game.results[-1]['morties_in_citadel']),
                                peaks[0]['estimated_peak'],
                                peaks[1]['estimated_peak'],
                                peaks[2]['estimated_peak'],
                                helpers.expected_success_probability(results=game.results),
                                game.results])
                deaths = 0
            except Exception as e:
                deaths += 1
                print(f"Game iteration {i} failed with exception: {e}. Total deaths so far: {deaths}")
                i-=1
                if deaths > 10:
                    break
