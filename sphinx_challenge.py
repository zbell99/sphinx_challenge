import requests
import enum
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import csv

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
        response = requests.post(f'{self.base_url}start/', headers=self.headers)
        try: 
            res = response.json()
        except ValueError:
            print("Response content is not valid JSON")
            res = response.text
            
        return res, response.status_code
    

    def portal(self, planet, morties):
        payload = {
            'planet': planet,
            'morty_count': morties
        }
        response = requests.post(f'{self.base_url}portal/', headers=self.headers, json=payload)
        try: 
            res = response.json()
        except ValueError:
            # print("Response content is not valid JSON")
            res = None
            
        return res, response.status_code
    
    def record_response(self, chosen_planet, num_morties, p=0.5):
        response, code = self.portal(chosen_planet, num_morties)
        if response:
            response['planet'] = chosen_planet
            response['code'] = code
            response['expected_success_probability'] = p
            self.results.append(response)
        return
    
    def initial_exploration(self):
        self.record_response(chosen_planet=0, num_morties=1)
        if self.results[-1]['survived']:
            # print("Survived planet 0!")
            peak0 = 0.5
        else:
            # print("Did not survive planet 0.")
            peak0 = 5.5

        self.record_response(chosen_planet=1, num_morties=1)
        #always 5 steps away from planet 0's peak
        cands = [ (peak0 + 5) % 20, (peak0 - 5) % 20 ]
        dist = lambda x: min(x, 20 - x)  # circular distance to 0
        if self.results[-1]['survived']:
            # choose the candidate 5 steps away from peak0 that is closer to step 0 on planet 1's 20-step cycle
            peak1 = min(cands, key=dist)
        else:
            # print("Did not survive planet 1.")
            peak1 = max(cands, key=dist)

        self.record_response(chosen_planet=2, num_morties=1)
        if self.results[-1]['survived']:
            # print("Survived planet 2!")
            peak2 = 22.5
        else:
            # print("Did not survive planet 2.")
            peak2 = 82.5

        return {0: {"estimated_peak": peak0}, 1: {"estimated_peak": peak1}, 2: {"estimated_peak": peak2}}

    def exploration(self, rules = {}):
        """
        rules can include:
        - peaks: manual dict of estimated peaks per planet {0: peak0, 1: peak1, 2: peak2}
        - num_attempts: int, number of exploration attempts to make
        - remaining_target: int, target number of morties remaining in citadel to stop exploration
        - num_morties: int, number of morties to send each attempt
        - shiny_hunting: dict, parameters for shiny hunting strategy 
        """
        remaining = self.results[-1]['morties_in_citadel']
        curr_success = self.results[-1]['morties_on_planet_jessica']
        curr_step = self.results[-1]['steps_taken'] + 1
        remaining_target = rules.get('remaining_target', 0)
        num_attempts = rules.get('num_attempts', 1)
        num_morties = rules.get('num_morties', None)
        peaks_init = rules.get('peaks', None)

        if not num_morties:
            df = helpers.optimize_doors_setup(self.estimate_peaks())
            strategy = helpers.optimize_doors(df, curr_step, curr_success, remaining)
            required_p = (900 - curr_success) / remaining
            if strategy['objective_value'] < 0.87 and curr_success/(1000 - remaining) < 0.85:
                return "low expected value"
            if 'shiny_hunting' in rules:
                for p, adj in rules['shiny_hunting'].items():
                    if required_p >= p:
                        strategy['probability_thresholds'][1] -= adj[0]
                        strategy['probability_thresholds'][2] -= adj[1]
                        break

            # if strategy['objective_value'] < 0.92:
            #     strategy = helpers.optimize_doors_chance(df, curr_step, curr_success, remaining, 920)
            # print("Updated Thresholds:", strategy['probability_thresholds'])
            # strategy = {}
            # strategy['probability_thresholds'] = {1: 0.75, 2: 0.88}

        attempts = 0
        while remaining > remaining_target and attempts < num_attempts:
            attempts += 1
            if peaks_init and attempts == 0:
                peaks = peaks_init
            else:
                peaks = self.estimate_peaks()
            planet0 = helpers.sine_wave_filler(10, peaks[0].get('estimated_peak'))
            planet1 = helpers.sine_wave_filler(20, peaks[1].get('estimated_peak'))
            planet2 = helpers.sine_wave_filler(200, peaks[2].get('estimated_peak'))

            p0 = planet0[curr_step % len(planet0)]
            p1 = planet1[curr_step % len(planet1)]
            p2 = planet2[curr_step % len(planet2)]

            planet = [p0, p1, p2]
            chosen_planet = int(np.argmax(planet))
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
            morties = min(morties, remaining)

            self.record_response(chosen_planet, morties, planet[chosen_planet])
            remaining = self.results[-1].get('morties_in_citadel')
            try:
                curr_step = self.results[-1].get('steps_taken') + 1
            except:
                print(self.results[-1])
                curr_step = self.results[-1].get('steps_taken') + 1
            # print(f"Attempt {attempts}: Sent {num_morties} Morties to Planet {chosen_planet}. Remaining in citadel: {remaining}.")
        return

    
    def estimate_peaks(self):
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
            rates = dfp.groupby('cycle_step')['survived'].mean().reindex(range(length), fill_value=0.5)
            success_rates[planet] = {'rates': rates.tolist(), 'median_peak': None, 'median_trough': None, 'estimated_peak': None}
        # print(success_rates)

        for planet, rates in success_rates.items():
            rates['median_peak'], rates['median_trough'] = helpers.estimate_circular_peak(rates['rates'])
            rates['estimated_peak'] = rates['median_peak']

        def plot_success_rates():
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
                if success_rates[planet]['median_peak'] is not None:
                    ax.axvline(success_rates[planet]['median_peak'], color='blue', linestyle='--', label='Median Peak')
                if success_rates[planet]['median_trough'] is not None:
                    ax.axvline(success_rates[planet]['median_trough'], color='orange', linestyle='--', label='Median Trough')

                ax.set_title(f'Planet {planet} — Counts per Cycle Step (missing / 0 / 1)')
                ax.set_xlabel('Cycle Step')
                ax.set_ylabel('Count')
                ax.set_xlim(-0.5, length - 0.5)
                ax.legend()

            plt.tight_layout()
            plt.savefig(f'success_rates_{len(df)}.png')
        # if len(df) % 50 == 0:
        #     plot_success_rates()

        return success_rates
    
    def close_peak_checker(self):
        estimated_peaks = game.estimate_peaks()
        peak_diff = abs(estimated_peaks[0]['estimated_peak'] - estimated_peaks[1]['estimated_peak']) % 10
        if peak_diff < 3.0 or peak_diff > 7.0:
            print(f"\n\n*** ALERT: Close Peaks Detected (Diff: {peak_diff:.2f}). Starting new game ***\n\n")
            return True
        return False

def run():
    game.start_game()

    peaks = game.initial_exploration()

    game.exploration(
        rules={'peaks': peaks, 'num_attempts': 1, 'num_morties': 1}
    )

    while game.results[-1]['morties_in_citadel'] > 960:
        game.exploration(rules={'num_attempts': 10, 'num_morties': 1})


    shiny_hunting_rules = {
        0.99: [0.5, 0.4],
        0.98: [0.4, 0.3],
        0.97: [0.3, 0.2],
        0.96: [0.2, 0.1],
        0.95: [0.1, 0.1],
        0.94: [0.1, 0.05],
        0.93: [0.05, 0.05],
        0.92: [0.05, 0.0],
    }   
    
    # print(f"Estimated Peaks after Secondary Exploration: \n  Planet 0: {estimated_peaks[0]['estimated_peak']} \n  Planet 1: {estimated_peaks[1]['estimated_peak']} \n  Planet 2: {estimated_peaks[2]['estimated_peak']}")
    while game.results[-1]['morties_in_citadel'] > 0:
        num_attempts = 50
        runner = game.exploration(rules={'num_attempts': num_attempts, "shiny_hunting": shiny_hunting_rules})
        if runner == "low expected value":
            return "low expected value"
        # estimated_peaks = game.estimate_peaks()
        # print(f"Estimated Peaks after further Exploration: {estimated_peaks}")

        num_steps = game.results[-1]['steps_taken']
        if num_steps % 50 >= 0 and num_steps % 50 < num_attempts:
            if game.close_peak_checker():
                return "close peaks"
            

            # response, _ = game.get_status()
            # if response:
            #     success = response.get('morties_on_planet_jessica')
            #     fail = response.get('morties_lost')
            #     print(f"\n\nStatus after {game.results[-1]['steps_taken']} steps: {success / (fail + success):.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
            #     print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
            #     # print(f"Median Peaks: {estimated_peaks[0]['median_peak']}, {estimated_peaks[1]['median_peak']}, {estimated_peaks[2]['median_peak']}")
            #     # print(f"Median Troughs: {estimated_peaks[0]['median_trough']}, {estimated_peaks[1]['median_trough']}, {estimated_peaks[2]['median_trough']}")
            # else:
            #     print("No status response received.")
    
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
    game = SphinxChallenge('e14b1342e60318338cb9875f15676883c0579af0')

    with open('game_results_sine.csv', mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iteration', 'reason', 'remaining', 'peak_planet_0', 'peak_planet_1', 'peak_planet_2', 'success_rate', 'expected_success_probability', 'raw_result'])
        for i in range(1, 10000):
            print(f"\n=== RUNNING GAME ITERATION {i} ===\n")
            status = run()
            if status != "completed":
                print(f"Game ended early due to: {status}")
            writer.writerow([i,
                            status,
                            game.results[-1]['morties_in_citadel'],
                            game.estimate_peaks()[0]['estimated_peak'],
                            game.estimate_peaks()[1]['estimated_peak'],
                            game.estimate_peaks()[2]['estimated_peak'],
                            game.results[-1]['morties_on_planet_jessica'] / (1000 - game.results[-1]['morties_in_citadel']),
                            helpers.expected_success_probability(results=game.results),
                            game.results])

