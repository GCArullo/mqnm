"""Figure 2: singular values and quality factors as a function of n_max and l_max. 
"""

import numpy as np
import matplotlib.pyplot as plt

from mqnm.forecast import _problem, _network, Settings, rho_220
from mqnm.source import Binary 
from mqnm import prior, spectrum 
from mqnm.plots import save
import mqnm.units as u


# GW250114-like system in ET, default priors
chif = 0.7
binary = Binary.with_chi_f(1.0, chif)
rho220 = rho_220(binary, _network("ET-D")) 
pr = prior.get()

# GW250114-like system
Mf, z = 68.1, 0.09

sing_vals_n, q_factors_n = {}, {}

for n_max in range(2,8):
    set = Settings(n_max=n_max, l_max=7)
    lab = spectrum.mode_set(set.l_max, set.n_max, set.mirrors) 
    p = _problem(binary, _network("ET-D"), pr.widths(binary,lab), lab, set, *set.rho_window)

    sing_vals_n[n_max] = p.s * u.strain_scale(Mf * (1 + z), u.luminosity_distance(z)) 

    # neglect mirror modes for the Q plots
    lab = spectrum.mode_set(n_max=n_max, l_max=7, mirrors=False)
    omegas = np.array([spectrum.modes(chif, lab)[i].omega for i in range(len(lab))])
    q_factors_n[n_max] = 0.5 * omegas.real / -omegas.imag 

sing_vals_l, q_factors_l = {}, {}

for l_max in range(2,8):
    set = Settings(l_max=l_max, n_max = 7)
    lab = spectrum.mode_set(set.l_max, set.n_max, set.mirrors)
    p = _problem(binary, _network("ET-D"), pr.widths(binary,lab), lab, set, *set.rho_window)

    sing_vals_l[l_max] = p.s * u.strain_scale(Mf, u.luminosity_distance(z))

    # neglect mirror modes for the Q plots
    lab = spectrum.mode_set(l_max=l_max, n_max = 7, mirrors=False)
    omegas = np.array([spectrum.modes(chif, lab)[i].omega for i in range(len(lab))])
    q_factors_l[l_max] = 0.5 * omegas.real / -omegas.imag 


markers = ["o", "s", "^", "D", "*", "p", "x", "+"]

fig, axs = plt.subplots(2,2, figsize=(10, 8), layout="constrained", sharex='col')

bins = np.linspace(0,14,30)

for i, _max in enumerate(range(2,8)):

    axs[0,0].scatter(range(1, len(sing_vals_n[_max])+1), sing_vals_n[_max], label = r'$n_{\rm max}=\;$' + str(_max),  alpha=0.85, s= 45,  marker = markers[i])
    axs[0,1].hist(q_factors_n[_max], bins = bins,  label = r'$n_{\rm max}=\;$'+ str(_max), lw=0.7, alpha = 0.8, edgecolor = 'k', zorder = 8-i)
    axs[1,0].scatter(range(1, len(sing_vals_l[_max])+1), sing_vals_l[_max], label = r'$\ell_{\rm max}=\;$' + str(_max),alpha=0.85, s= 35, marker = markers[i])
    axs[1,1].hist(q_factors_l[_max], bins = bins,  label = r'$\ell_{\rm max}=\;$'+ str(_max), lw=0.7, alpha = 0.8,  edgecolor = 'k', zorder = 8-i)

for i in range(2):
    axs[i,0].set_ylabel(r'$s_k$')
    axs[i,0].set_xscale('log')
    axs[i,0].set_yscale('log')
    axs[i,0].set_xlim(1.1, 1200)
    axs[i,0].legend(loc='upper right')

    axs[i,1].set_yscale('log')
    axs[i,1].legend(fontsize = 12, labelspacing =0.3)

axs[0,0].set_ylim(2e-15, 900)
axs[1,1].set_xlabel(r'$Q$')

save(fig, "./pdf/fig02_singular_vals_Q")
plt.close(fig)
