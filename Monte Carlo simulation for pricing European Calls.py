# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 09:38:48 2025

@author: Adrian.ph689

Description
-----------
This code calculates the price of a European call option using the Monte Carlo method.
"""

import numpy as np
import time
import matplotlib.pyplot as plt
import scipy.stats as stats

#%% Monte Carlo simulation

def Monte_Carlo(t, S0, T, K, r, sigma, i):
    """
    Approximates the value of a European Call option using Monte Carlo simulation.

    Parameters
    ----------
    t : float
        Initial time (usually 0).
    S0 : int
        Stock's initial value.
    T : float
        Expiry date (years)
    K : int
        Strike price.
    r : float
        Annualised risk-free interest rate.
    sigma : float
        Stock's annualised volatility.
    i : int
        Resolution parameter - time step / num coin flips.

    Returns
    -------
    V0 : float
        The option's current value at time=t.

    """

    N = 252                       # num time steps (1 step per trading in a year)
    dt = (T-t) / N                # time step
    time_vector = np.linspace(t, T, N+1)
    S_matrix = np.zeros((i, N+1)) # for storing GBM paths
    
    start_time = time.time()      # begin time for loop
    
    # Running i simulations
    for idx in range(i):
        
        if time.time() - start_time > TIME_LIMIT:   # to prevent code from running too long
            break
        
        S = np.zeros(N+1)                       # creating vector of stock values
        S[0] = S0
        Z = np.random.standard_normal(N)  # randommly sampled normal dist. vector
        
        # Populating S vector
        for j in range(1, N+1):
            S[j] = S[j-1] * np.exp((r - 0.5*sigma**2) * dt + sigma * np.sqrt(dt) * Z[j-1])
        S_matrix[idx] = S
        
    V = np.maximum(S_matrix[:, -1] - K, 0)
    V0 = np.exp(-r * (T-t)) * np.mean(V)
    
    return V0, V, S_matrix, time_vector

#%% Variables

# Constant variables
sigma = 0.2 # annualised volatility of stock
S0 = 100    # initial price of the stock (£)
t = 0       # initial time (years)
K = 110     # strike price of stock at expiry (£)
T = 1       # time until expiry (years)
r = 0.05    # annualised risk-free interest rate

N = 252     # num time steps (1 step = 1 trading day/year)

# Test variable
i = 5000
TIME_LIMIT = 10 # max time (s) per I

#%% Calculating and plotting results

V0, V, S_matrix, time_vector = Monte_Carlo(t, S0, T, K, r, sigma, i)

fig, axs = plt.subplots(1, 2, figsize=(8, 6))

# Left: GBM Paths
for S in S_matrix:
    axs[0].plot(time_vector, S)
axs[0].set_title("Simulated GBM Price Paths", fontsize=14)
axs[0].set_xlabel("Time (Years)", fontsize=12)
axs[0].set_ylabel("Stock Price", fontsize=12)
axs[0].grid(True)

# Right: Histogram of Final Prices
final_S = S_matrix[:, -1]
mu = final_S.mean()
sigma = final_S.std()
axs[1].hist(final_S, bins=25, orientation='horizontal', density=True)
y = np.linspace(mu - 3*sigma, mu + 3*sigma, 101)
axs[1].plot(stats.norm.pdf(y, mu, sigma), y)
axs[1].set_title("Terminal Stock Price Distribution", fontsize=14)
axs[1].set_xlabel("Density", fontsize=12)
axs[1].set_ylabel("Price", fontsize=12)
axs[1].grid(True)

plt.tight_layout()
plt.show()


plt.figure(figsize=(6, 4))
plt.hist(V, bins=25, density=True)
plt.axvline(V0, color='green', linestyle='--', linewidth=2, label=f'Discounted Value = {V0:.2f}')
plt.title("Distribution of Option Payoffs at Maturity", fontsize=14)
plt.xlabel("Payoff", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
