# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 11:09:48 2025

@author: Adrian.ph689

Description
-----------
This code calculates the price of a European call option using the finite difference method.
"""

import numpy as np
import time
import matplotlib.pyplot as plt

#%% Function Definitions

def Finite_Difference(t, S0, T, K, r, sigma, i):
    """
    Approximates the value of a European Call option using the Finite Difference method.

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
    # Defining variables
    S_max = 3*K                     # max S considered in mesh
    S = np.linspace(0, S_max, i+1)  # creating S axis
    
    N = 252                         # num time steps (1 step per trading in a year)
    tau = np.linspace(T, t, N+1)    # creating tau axis
    dtau = (T-t) / N                # time step
    
    # Creating the call matrix
    V = np.zeros((N+1, i+1))
    V[0, :] = np.maximum(S-K, 0)          # initial condition
    V[:, 0] = 0                           # boundary condition for S=0
    V[:, -1] = S_max - K*np.exp(-r * tau) # boundary condition for S=S_max 
    
    # Creating Crank-Nicolson coefficients
    idx = np.arange(1,i)
    alpha = dtau * (r * idx - sigma**2 * idx**2) / 4
    beta = dtau * (r + sigma**2 * idx**2) / 2
    gamma = dtau * (-r * idx - sigma**2 * idx**2) / 4
    
    A = alpha
    B = 1 + beta
    C = gamma
    D = -alpha
    E = 1 - beta
    F = -gamma
    
    start_time = time.time()    # begin time for loop
    
    # Solving for each time step
    for n in range(N):
        
        if time.time() - start_time > TIME_LIMIT:   # to prevent code from running too long
            break
        
        # Setting up matrix to solve
        M = np.zeros((i+1, i+1))
        M[0,0] = 1
        M[i,i] = 1
        
        # Setting up RHS vevctor with boundary conditions
        RHS = np.zeros(i+1)
        RHS[0] = 0
        RHS[i] = S_max - K * np.exp(-r * tau[n+1])
        
        # Populating matrix and RHS vector
        for j in range(1, i):
            M[j,j-1] = A[j-1]
            M[j,j] = B[j-1]
            M[j, j+1] = C[j-1]
            
            RHS[j] = D[j-1] * V[n,j-1] + E[j-1] * V[n,j] + F[j-1] * V[n,j+1]

        # Solve the tridiagonal system
        V[n + 1, :] = np.linalg.solve(M, RHS)
        V0 = np.interp(S0, S, V[-1])
    
    return V0, V, tau, S

#%% Defining Variables

# Constant variables

sigma = 0.2 # annualised volatility of stock
S0 = 100    # initial price of the stock (£)
t = 0       # initial time (years)
K = 110     # strike price of stock at expiry (£)
T = 1       # time until expiry (years)
r = 0.05    # annualised risk-free interest rate

N = 252     # num time steps (1 step = 1 trading day/year)

# Test variable
i = 100
TIME_LIMIT = 30 # max time per I

#%% RUnning code and plotting graph

V0, V, tau, S = Finite_Difference(t, S0, T, K, r, sigma, i)

from matplotlib import cm

T_mesh, S_mesh = np.meshgrid(tau, S)     # Shape (N+1, i+1)
V_surface = V.T  # Transpose so it matches shape (i+1, N+1)

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(S_mesh, T_mesh, V_surface,
                           cmap=cm.viridis, edgecolor='k', linewidth=0.3, alpha=0.9)

ax.set_xlabel('Asset Price $S$')
ax.set_ylabel('Time to Maturity $\\tau$')
ax.set_zlabel('Option Value $V(S, \\tau)$')
ax.set_title('3D Surface: European Call Option (Crank-Nicolson)')
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.tight_layout()
plt.show()
