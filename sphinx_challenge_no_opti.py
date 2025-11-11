import requests
import enum
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import helpers

"""
    Sphinx Challenge Old Solution - No optimization algorithm
"""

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
        if self.results[-1]['survived']:
            # print("Survived planet 1!")
            peak1 = 1.5
        else:
            # print("Did not survive planet 1.")
            peak1 = 11.5

        self.record_response(chosen_planet=2, num_morties=1)
        if self.results[-1]['survived']:
            # print("Survived planet 2!")
            peak2 = 2.5
        else:
            # print("Did not survive planet 2.")
            peak2 = 102.5
        
        return {0: peak0, 1: peak1, 2: peak2}
    
    def exploration(self, peaks, rules = {}):
        """
        rules can include:
        - num_attempts: int, number of exploration attempts to make
        - remaining_target: int, target number of morties remaining in citadel to stop exploration
        - num_morties: int, number of morties to send each attempt
        """
        planet0 = helpers.harmonic_filler(10, peaks[0])
        planet1 = helpers.harmonic_filler(20, peaks[1])
        planet2 = helpers.harmonic_filler(200, peaks[2])

        remaining = self.results[-1]['morties_in_citadel']
        curr_step = self.results[-1]['steps_taken'] + 1
        remaining_target = rules.get('remaining_target', 0)
        num_attempts = rules.get('num_attempts', 1)

        attempts = 0
        while remaining > remaining_target and attempts < num_attempts:
            attempts += 1
            p0 = planet0[curr_step % len(planet0)]
            p1 = planet1[curr_step % len(planet1)]
            p2 = planet2[curr_step % len(planet2)]

            planet = [p0, p1, p2]
            chosen_planet = int(np.argmax(planet))
            # print(f"Attempt {curr_step}: Chosen Planet {chosen_planet} with probability {planet[chosen_planet]} and options {planet}")

            num_morties = rules.get('num_morties', None)
            if not num_morties:
                if planet[chosen_planet] >= 0.87:
                    num_morties = 3
                elif planet[chosen_planet] >= 0.75:
                    num_morties = 2
                else:
                    num_morties = 1
                num_morties = min(num_morties, remaining)

            self.record_response(chosen_planet, num_morties, p=planet[chosen_planet])
            remaining = self.results[-1].get('morties_in_citadel')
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

        # for planet, rates in success_rates.items():
        #     rates["median_peak"], len_peak = helpers.circular_median(rates['rates'], peak=True)
        #     # print(f"Planet {planet} - Median Peak: {rates['median_peak']} with {len_peak} data points")
        #     rates["median_trough"], len_trough = helpers.circular_median(rates['rates'], peak=False)
        #     # print(f"Planet {planet} - Median Trough: {rates['median_trough']} with {len_trough} data points")

        #     if len_peak >= len_trough:
        #         rates["estimated_peak"] = rates["median_peak"]
        #     else:
        #         rates["estimated_peak"] = rates["median_trough"] + cycle_lens[planet] / 2
        #         rates["estimated_peak"] %= cycle_lens[planet]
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


def run():
    game.start_game()

    peaks = game.initial_exploration()
    # if peaks[2] != 102.5:
    #     #restart if we failed the initial test on planet 2
    #     print("Failed initial test on planet 2, restarting game...")
    #     run()
    #     exit()

    game.exploration(
        peaks=peaks, rules={'num_attempts': 1, 'num_morties': 1}
    )
    estimated_peaks = game.estimate_peaks()

    while game.results[-1]['morties_in_citadel'] > 960:
        game.exploration(peaks={
            0: estimated_peaks[0]['estimated_peak'],
            1: estimated_peaks[1]['estimated_peak'],
            2: estimated_peaks[2]['estimated_peak']
        }, rules={'num_attempts': 1, 'num_morties': 1})
        estimated_peaks = game.estimate_peaks()

    # print(f"Estimated Peaks after Secondary Exploration: \n  Planet 0: {estimated_peaks[0]['estimated_peak']} \n  Planet 1: {estimated_peaks[1]['estimated_peak']} \n  Planet 2: {estimated_peaks[2]['estimated_peak']}")
    while game.results[-1]['morties_in_citadel'] > 0:
        game.exploration(peaks={
            0: estimated_peaks[0]['estimated_peak'],
            1: estimated_peaks[1]['estimated_peak'],
            2: estimated_peaks[2]['estimated_peak']
        })
        estimated_peaks = game.estimate_peaks()
        # print(f"Estimated Peaks after further Exploration: {estimated_peaks}")

        # if game.results[-1]['steps_taken'] % 50 == 0:
        #     response, _ = game.get_status()
        #     if response:
        #         success = response.get('morties_on_planet_jessica')
        #         fail = response.get('morties_lost')
        #         print(f"\n\nStatus after {game.results[-1]['steps_taken']} steps: {success / (fail + success):.2%} success rate with {1000 - response.get('morties_in_citadel')} Morties sent.")
        #         print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
        #         # print(f"Median Peaks: {estimated_peaks[0]['median_peak']}, {estimated_peaks[1]['median_peak']}, {estimated_peaks[2]['median_peak']}")
        #         # print(f"Median Troughs: {estimated_peaks[0]['median_trough']}, {estimated_peaks[1]['median_trough']}, {estimated_peaks[2]['median_trough']}")
        #     else:
        #         print("No status response received.")
    
    
    #FINAL STATUS
    response, _ = game.get_status()
    if response:
        success = response.get('morties_on_planet_jessica')
        fail = response.get('morties_lost')
        expected_p = helpers.expected_success_probability(results=game.results)
        print(f"Final Result: {success / (fail + success):.2%} success rate")
        print(f"Estimated Peaks: {estimated_peaks[0]['estimated_peak']}, {estimated_peaks[1]['estimated_peak']}, {estimated_peaks[2]['estimated_peak']}")
        print(f"Expected Success Probability: {expected_p:.2%}")
    else:
        print("No status response received.")

if __name__ == '__main__':
    game = SphinxChallenge('e14b1342e60318338cb9875f15676883c0579af0')
    for i in range(1, 500):
        print(f"\n=== RUNNING GAME ITERATION {i} ===\n")
        run()

