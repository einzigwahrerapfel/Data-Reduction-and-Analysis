#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 14:04:08 2026

@author: lenny
"""

import numpy as np
import matplotlib.pyplot as plt
from specutils import Spectrum1D
from specutils.fitting import fit_lines
from scipy.signal import find_peaks
from specutils.analysis import correlation #correlation.template_correlate
import astropy.units as u
from astropy.time import Time, TimeDelta
from scipy.optimize import curve_fit
from PyAstronomy.pyasl import crosscorrRV
from datetime import datetime
from pathlib import Path
from astropy.io import fits
from scipy.signal import medfilt

from scipy.special import voigt_profile, wofz
from astropy.modeling.models import Voigt1D
from scipy.stats import chi2
from funktionen_platospec import calculate_rv_with_ccf, analyze_rv_period, solve_relative_rvs, voigt_pro, make_rel_rv_array, remove_cosmic_rays_1d
from rv_perioden import finde_perioden, drucke


import urllib.request
import os
from astropy.io import fits
import tarfile
import gzip

from PyAstronomy import pyasl

from scipy.constants import c
from math import log10
from brokenaxes import brokenaxes


def wave_to_idx(targetWave, data):
    diffWaves = np.zeros(len(data[0]))
    for idx, wave in enumerate(data[0]):
        diffWaves[idx] = abs(wave-targetWave)
    nearestIdx = diffWaves.argmin()
    return nearestIdx

def get_middle_time(raw_image_path):
    fitsheader = fits.open(raw_image_path)[0].header
    ncomb = fitsheader.get('NCOMBINE',1)
    if ncomb == 1:
        start_time = Time(fitsheader.get('DATE-OBS', 0), format = 'isot')
        exp_time = TimeDelta(float(fitsheader['EXPOSURE']) * u.second, format = 'sec')
        middle_time = start_time + exp_time/2
    elif ncomb > 1:
        start_time_list = []
        exp_time_list = []
        for n in range(1, ncomb+1):
            fits_subheader = fits.open(raw_image_path[:-5]+f'_{n}.fits')[0].header
            start_time_list.append(Time(fits_subheader.get('DATE-OBS', 0), format = 'isot'))
            exp_time_list.append(TimeDelta(float(fits_subheader['EXPOSURE']) * u.second, format = 'sec'))
            #print(start_time_list)
            #print(exp_time_list)
            middle_time = start_time_list[0] + (start_time_list[-1]+exp_time_list[-1]-start_time_list[0])/2
    return middle_time




def lade_sd_spektrum(pfad: str) -> tuple[np.ndarray, np.ndarray]:
    """Extrahiert Wellenlänge (in Å) und Fluss (in erg/cm^2/s/Å) aus der Datei."""
    # np.loadtxt ignoriert Zeilen mit '#' und leere Zeilen standardmäßig
    daten = np.loadtxt(pfad, comments="#")

    wellenlange = daten[:, 0]  # Spalte 1: Wavelength [Å]
    fluss = daten[:, 1]  # Spalte 2: Flux [erg/cm^2/s/Å][cite: 2]
    return wellenlange, fluss

def calc_p(shifts, errors):
    N = len(shifts)
    weights = 1/np.array(errors)**2
    weighted_mean_shift = np.average(shifts, weights = weights)

    chi_squared = np.sum(((shifts-weighted_mean_shift)**2)/(errors**2))
    
    dof = N-1

    p = chi2.sf(chi_squared, dof)

    return p

def make_latex_tabel(t, rv, rverr):
    
    unsortierte_daten = zip(t, rv, rverr)
    sortierte_daten = sorted(unsortierte_daten, key=lambda x: x[0])
    t_sort, rv_sort, rverr_sort = zip(*sortierte_daten)
    
    zeilen = [f"{np.round(x,4)} & {np.round(y,1):.1f} & $\pm$ {np.round(z,1)} \\\\" for x, y, z in zip(t_sort, rv_sort, rverr_sort)]

    latex_table = "\n".join([
        '\\rowcolors{2}{gray!15}{white}',
        "\\begin{tabular}{c c c}",
        "\\hline",
        '\\rowcolor{gray!20}',
        "Zeit in BJD & RV [Km/s] & Fehler [km/s] \\\\",
        "\\hline",
        *zeilen,
        "\\hline",
        "\\end{tabular}",
    ])
    
    print(latex_table)


def plot_synth(plotrange, data, synthdata, plot = False):
    
    rangeindizes_spec = (wave_to_idx(plotrange[0], data), wave_to_idx(plotrange[1], data))
    rangeindizes_synth = (wave_to_idx(plotrange[0], synthdata), wave_to_idx(plotrange[1], synthdata))
    
    synth_continuum = medfilt(
        np.asarray(synthdata[1], dtype = np.float64),
        kernel_size= 7001
)
    flux_synth = synthdata[1] / synth_continuum
    
    x_synth = synthdata[0][rangeindizes_synth[0]:rangeindizes_synth[1]]
    y_synth = np.array(flux_synth[rangeindizes_synth[0]:rangeindizes_synth[1]])
    x_data = data[0][rangeindizes_spec[0]:rangeindizes_spec[1]]
    y_data = data[1][rangeindizes_spec[0]:rangeindizes_spec[1]] 
    
    if plot == True:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.grid()
        ax.plot(x_data,y_data,color = 'dimgrey', label = 'Gemessene Flusswerte')
        #plt.plot(synthdata[0][rangeindizes_synth[0]:rangeindizes_synth[1]], np.array(flux_synth[rangeindizes_synth[0]:rangeindizes_synth[1]]), color = 'orange', label = r'Synthetisches Spektrum für $T_\text{eff} = 6.000$ K')
        ax.plot(x_synth, y_synth, color = 'red', label = r'Synthetisches Subdwaf Spektrum')
        ax.set_ylim(0.4, 1.3)
        ax.set_aspect("auto")
        ax.tick_params(axis="both", labelsize=9)
        ax.set_xlabel(r'$\lambda_\text{vac}$ [$\AA$]')
        ax.set_ylabel(r'Fluss (auf Kontinuumsniveu normierter)')
        ax.legend()
    
    return x_data, y_data, x_synth, y_synth




def sinusoidal(x, K, P, x_0, phi, gamma):
    return K * np.sin(2 * np.pi / P * (x - x_0) + phi) + gamma

def calc_period(t, y, yerr, tguess):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    t_start = np.min(t)
    t_rel = t - t_start

    p0 = [30, tguess, 1, 0, 20]
    arg, corr = curve_fit(sinusoidal, t_rel, y, sigma=yerr, p0=p0)
    perr = np.sqrt(np.diag(corr))

    P_fit = arg[1]
    x_grid = np.linspace(np.min(t_rel), np.max(t_rel), 1000)
    res = y - sinusoidal(t_rel, *arg)

    # 1. Plot: Zeitreihe + Residuen
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(18, 12), gridspec_kw={'height_ratios': [2, 1]}
    )

    ax1.errorbar(
        t_rel, y, yerr=yerr, marker='o', linestyle='none',
        capsize=10, markersize=10, lw=2.5,
        label='RV result with error', color='orange'
    )
    ax1.plot(
        x_grid, sinusoidal(x_grid, *arg), color='blue',lw=3,
        label=rf'Sinusoidal fit: P = {np.round(P_fit, 1)} $\pm$ {np.round(perr[1], 1)} d'
    )
    ax1.set_ylabel('RV [km/s]', fontsize=20)
    ax1.set_xticklabels([])
    ax1.tick_params(axis='both', labelsize=22)
    ax1.legend(loc='upper right', fontsize=18, markerscale=1)
    ax1.grid()

    ax2.axhline(0, color='blue', linestyle='--')
    ax2.errorbar(
        t_rel, res, yerr=yerr, marker='o', linestyle='none',
        capsize=10, markersize=10, lw=2.5, color='orange'
    )
    ax2.set_xlabel(f'BJD Zeit seit {round(t_start, 2)} [d]', labelpad=25, fontsize=20)
    ax2.set_ylabel('Residuen [km/s]', fontsize=20)
    ax2.tick_params(axis='both', labelsize=22)
    ax2.grid()

    plt.show()

    # 2. Plot: Phasenplot + Residuen im selben Stil (x-Positionen exakt gekoppelt)
    phase = (t_rel % P_fit) / P_fit
    
    # Modellkurve konsistent zur gefalteten Phase (0 bis 1)
    phase_grid = np.linspace(0, 1, 1000)
    model_phase = sinusoidal(phase_grid * P_fit, *arg)
    
    fig_p, (axp1, axp2) = plt.subplots(
        2, 1, figsize=(18, 12), sharex=True, gridspec_kw={'height_ratios': [2, 1]}
    )
    
    axp1.errorbar(
        phase, y, yerr=yerr, marker='o', linestyle='none',
        capsize=10, markersize=10, lw=3,
        label='RV Ergebniss mit Fehler', color='orange'
    )
    axp1.plot(
        phase_grid, model_phase, color='blue', lw=3,
        label=rf'Phasen-gefalteter fit: P = {np.round(P_fit, 5)} $\pm$ {np.round(perr[1], 5)} d'
    )
    axp1.set_ylabel('RV [km/s]', fontsize=20)
    axp1.set_xlim(-0.03, 1.03)  # Puffer links & rechts, damit Punkte nicht an der y-Achse kleben
    axp1.tick_params(axis='both', labelsize=22)
    axp1.legend(loc='upper left', fontsize=24, markerscale=1)
    axp1.grid()
    
    axp2.axhline(0, color='blue', linestyle='--', lw=3)
    axp2.errorbar(
        phase, res, yerr=yerr, marker='o', linestyle='none',
        capsize=10, markersize=10, lw=3, color='orange'
    )
    axp2.set_xlabel('Phase', labelpad=25, fontsize=20)
    axp2.set_ylabel('Residuen [km/s]', fontsize=20)
    axp2.tick_params(axis='both', labelsize=22)
    axp2.grid()
    
    plt.tight_layout()
    plt.show()

    return P_fit, perr[1], arg[0], perr[0], arg[4], perr[4]


def kepler_E(M, e, tol=1e-12, maxiter=100):
    M = np.asarray(M, dtype=float)
    E = M + e*np.sin(M)
    for _ in range(maxiter):
        dE = (E - e*np.sin(E) - M) / (1 - e*np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def keplerian(x, K, P, e, omega, T_peri, gamma):
    M = 2*np.pi*(((x - T_peri)/P) % 1.0)
    E = kepler_E(M, e)
    nu = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2))
    return K*(np.cos(nu + omega) + e*np.cos(omega)) + gamma


from scipy.signal import find_peaks
from astropy.timeseries import LombScargle


def _pad_limits(lo, hi, frac_bottom=0.06, frac_top=0.06):
    """Erweitert [lo, hi] um relative Ränder."""
    span = hi - lo if hi > lo else 1.0
    return lo - frac_bottom*span, hi + frac_top*span


def _set_ylim_with_legend(ax, lo, hi, legend_frac=0.22, pad=0.06):
    """
    Setzt y-Grenzen so, dass die Daten (inkl. Fehlerbalken) im unteren Teil
    liegen und oben ein freier Streifen (legend_frac der Achsenhöhe) für die
    Legende bleibt.
    """
    span = hi - lo if hi > lo else 1.0
    lo = lo - pad*span
    hi = hi + pad*span
    span = hi - lo
    # Daten sollen nur (1 - legend_frac) der Achsenhöhe belegen
    ax.set_ylim(lo, lo + span/(1.0 - legend_frac))


def calc_period_kepler(t, y, yerr, tguess, plot=True, phase_plot=True, two_cycles=False):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    t_start = min(t)
    t = t - t_start

    K0 = 0.5*(max(y) - min(y))
    gamma0 = np.mean(y)

    lower = [0,      0.8*tguess, 0.0,  -np.pi, -tguess, -np.inf]
    upper = [np.inf, 1.2*tguess, 0.95,  np.pi,  tguess,  np.inf]

    best = None
    for e0 in (0.05, 0.3, 0.6):
        for w0 in (-np.pi/2, 0, np.pi/2):
            for tp0 in np.linspace(0, tguess, 4, endpoint=False):
                p0 = [K0, tguess, e0, w0, tp0, gamma0]
                try:
                    arg_i, corr_i = curve_fit(keplerian, t, y, sigma=yerr, p0=p0,
                                              bounds=(lower, upper),
                                              absolute_sigma=True, maxfev=20000)
                except RuntimeError:
                    continue
                chi2 = np.sum(((y - keplerian(t, *arg_i))/yerr)**2)
                if best is None or chi2 < best[0]:
                    best = (chi2, arg_i, corr_i)

    if best is None:
        raise RuntimeError("Kein Fit konvergiert – Startwerte/Grenzen prüfen.")

    chi2, arg, corr = best
    err = np.sqrt(np.diag(corr))
    K, P, e, omega, T_peri, gamma = arg
    dof = len(t) - len(arg)
    print(f"chi2/dof = {chi2:.2f}/{dof} = {chi2/dof:.2f}")

    res = y - keplerian(t, *arg)

    # ---------- Zeitreihe ----------
    if plot:
        x = np.linspace(min(t), max(t), 1000)
        model_x = keplerian(x, *arg)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12),
                                       gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
        ax1.errorbar(t, y, yerr=yerr, marker='o', linestyle='none', capsize=10,
                     markersize=10, lw=2.5, label='RV result with error', color='orange')
        ax1.plot(x, model_x,lw = 3, color='blue',
                 label=rf'Kepler fit: P = {P:.2f} $\pm$ {err[1]:.2f} d, '
                       rf'e = {e:.2f} $\pm$ {err[2]:.2f}')

        # Datenbereich inkl. Fehlerbalken und Modell, dann Platz für Legende
        lo = min((y - yerr).min(), model_x.min())
        hi = max((y + yerr).max(), model_x.max())
        _set_ylim_with_legend(ax1, lo, hi, legend_frac=0.22)

        ax1.set_ylabel('RV [km/s]', fontsize=20)
        ax1.tick_params(axis='both', labelsize=22)
        ax1.legend(loc='upper center', fontsize=25)
        ax1.grid()

        ax2.axhline(0, color='blue', linestyle='--', lw = 3)
        ax2.errorbar(t, res, yerr=yerr, marker='o', linestyle='none',
                     capsize=10, markersize=10, lw=2.5, color='orange')
        # Residuen: symmetrisch um 0, Fehlerbalken komplett sichtbar
        rmax = np.max(np.abs(res) + yerr)
        rmax = rmax if rmax > 0 else 1.0
        ax2.set_ylim(-1.08*rmax, 1.08*rmax)
        ax2.set_xlabel(f'BJD Zeit seit {round(t_start, 2)} [d]', labelpad=25, fontsize=20)
        ax2.set_ylabel('Residuen [km/s]', fontsize=20)
        ax2.tick_params(axis='both', labelsize=22)
        ax2.grid()

        # x-Ränder, damit Fehlerbalken/Punkte am Rand nicht abgeschnitten werden
        dx = 0.03*(t.max() - t.min()) if t.max() > t.min() else 1.0
        ax2.set_xlim(t.min() - dx, t.max() + dx)

        fig.tight_layout()
        plt.show()

    # ---------- Phasenplot ----------
    if phase_plot:
        phase = ((t - T_peri)/P) % 1.0           # 0 = Periastron
        cycle = np.floor((t - T_peri)/P).astype(int)

        ph_grid = np.linspace(0, 1, 1000)
        model = keplerian(T_peri + ph_grid*P, *arg)

        shifts = (0, 1) if two_cycles else (0,)
        cmap = plt.cm.viridis
        ucycles = np.unique(cycle)
        colors = {c: cmap(i/max(len(ucycles)-1, 1)) for i, c in enumerate(ucycles)}

        fig2, (a1, a2) = plt.subplots(2, 1, figsize=(20, 12),
                                      gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
        for s in shifts:
            a1.plot(ph_grid + s, model, color='blue', zorder=1,
                    label='Keplerian fit' if s == 0 else None)
            for c in ucycles:
                m = cycle == c
                a1.errorbar(phase[m] + s, y[m], yerr=yerr[m], marker='o', linestyle='none',
                            capsize=8, markersize=10, lw=2.5, color=colors[c], zorder=2,
                            label=f'Zyklus {c}' if s == 0 else None)
                a2.errorbar(phase[m] + s, res[m], yerr=yerr[m], marker='o', linestyle='none',
                            capsize=8, markersize=10, lw=2.5, color=colors[c])

        # Platz für Legende: Zeilenzahl bei ncol=2 bestimmt den nötigen Streifen
        n_entries = len(ucycles) + 1
        n_rows = int(np.ceil(n_entries/2))
        legend_frac = min(0.12 + 0.07*n_rows, 0.5)

        lo = min((y - yerr).min(), model.min())
        hi = max((y + yerr).max(), model.max())
        _set_ylim_with_legend(a1, lo, hi, legend_frac=legend_frac)

        a1.set_ylabel('RV [km/s]', fontsize=20)
        a1.tick_params(axis='both', labelsize=22)
        a1.legend(loc='upper center', fontsize=16, ncol=2)
        a1.grid()
        a1.set_title(rf'Phasengefaltet bei P = {P:.2f} d (Phase 0 = Periastron)', fontsize=22)

        a2.axhline(0, color='blue', linestyle='--')
        a2.set_ylim(-1.08*rmax, 1.08*rmax)
        a2.set_xlim(-0.03, (2 if two_cycles else 1) + 0.03)
        a2.set_xlabel('Orbitalphase', fontsize=20, labelpad=15)
        a2.set_ylabel('Residuen [km/s]', fontsize=20)
        a2.tick_params(axis='both', labelsize=22)
        a2.grid()

        fig2.tight_layout()
        plt.show()

    return P, err[1], K, err[0], gamma, err[5], e, err[2], omega, err[3]

    
    

def analyze_star(data_source, starnumber, spec_index_list, show_bg = 'sd', half_window = 20, rv_max = 2000, usePeak = False, show_ccf_fits = 'sd', synt_spec_inx = 0, sd_windows = 'custom', plotindex = 0):
    if data_source == 'chile':
        directory = f"/home/lenny/Study/Bachelorarbeit/subdwarfs/platoobject_{starnumber}"
        fitsheader = fits.open(directory+"/raw_spektrum_2d_1.fits")[0].header 
        object_name = fitsheader.get('OBJECT')
        add_bary_corr = np.zeros(len(spec_index_list))
        
    if data_source == 'tautenburg':
        directory = f"/home/lenny/Study/Bachelorarbeit/subdwarfs/object_{starnumber}"
        fitsheader = fits.open(directory+"/raw_image1.fits")[0].header
        object_name = fitsheader.get('OBJECT')
        add_bary_corr = np.zeros(len(spec_index_list))

    print(object_name)
    print('')
    #Kreuzkorrelation:
    local_dir = "/home/lenny/Study/Bachelorarbeit/modell_gitter/"
    os.makedirs(local_dir, exist_ok=True)

    flux_path = os.path.join(local_dir, "lte06000-4.50-0.0.fits")
    wave_path = os.path.join(local_dir, "WAVE_PHOENIX.fits")

    # 2. Einlesen der FITS-Dateien
    with fits.open(flux_path) as hdul:
        flux_synth = hdul[0].data
    with fits.open(wave_path) as hdul:
        wave_synth = hdul[0].data


    # 2. Exakter Dateiname des gewünschten Modells im Archiv (z.B. aus dem Grid)
    target_filename = "BG30000g300v10CN.vis.7.gz" 
    

    # Öffnen des Tar-Archivs
    with tarfile.open(local_dir+'BGvispec_v10.1.tar', "r:*") as tar:
        # Suchen und Extrahieren der spezifischen Datei als Datenstrom (Stream)
        try:
            member = tar.getmember(target_filename)
            file_obj = tar.extractfile(member)

            with gzip.open(file_obj, "rt") as f:
                data = np.loadtxt(f)
        
        # Einlesen der ASCII-Daten in ein Numpy-Array
        # skiprows=... falls die Datei Header-Zeilen enthält (sonst weglassen oder anpassen)
        #data = np.loadtxt(file_obj)
        
        except KeyError:
            print(f"Die Datei {target_filename} wurde im Archiv nicht gefunden!")
        # Hilfreich: tar.getnames() auflisten lassen, um alle verfügbaren Dateinamen zu sehen

    # 3. Spalten zuordnen
    # Standardmäßig bei Synspec/TLUSTY: 
        # Spalte 0 = Wellenlänge (meist in Angström)
        # Spalte 1 = Fluss (Flux)
        wave_synth2 = data[:, 0]
        flux_synth2 = data[:, 1]
      
    ordner = Path('/home/lenny/Study/Bachelorarbeit/modell_gitter/models_pacheco/')
    sd_synth_spektren = sorted(eintrag.name for eintrag in ordner.iterdir() if eintrag.is_file() and eintrag.name[-3:] == 'txt')
    sd_waves_and_fluxes = []
    
    for sd_synth_spektrum in sd_synth_spektren:
        sd_waves_and_fluxes.append(lade_sd_spektrum(Path(ordner, sd_synth_spektrum)))
    print(sd_synth_spektren)
    wave_synth_sdo, flux_synth_sdo = sd_waves_and_fluxes[synt_spec_inx]
    synthdata = wave_synth_sdo, flux_synth_sdo
    
    
    #show_ccf_fits = 'sd'

    UV_wave = []
    UV_flux = []
    x_values_jd = []
    bary_corr = []
    UV_middletimes = []
    rv_list_ccf = []
    rv_err_list_ccf = []
    rv_list_begleiter = []
    rv_err_list_begleiter = []
    
    show_windows = [ #Wird für ein spektrum angzeigt, um Überblick über das Spektrum zu erhalten
        (4070.0, 4110.0),  # H_delta
        (4320.0, 4360.0),  # H_gamma
        (4455.0, 4485.0),  # He I
        (4670.0, 4700.0),#(4670, 4674),  # He II (falls sdO) oder Kontinuum-Anker
        (4840.0, 4880.0),  # H_beta
        (5860.0, 5890.0),  # He I (WICHTIG: Vor Na D bei 5890 stoppen!)
        (6545.0, 6580.0),   # H_alpha
        (4700, 5022),
        (5160.0, 5190.0),  # Mg I b-Triplet (Hervorragender Indikator!)
        (5320.0, 5450.0),  # Dichter Eisen- und Metall-Linienwald
        (5885.0, 5905.0),  # Na I D-Dublett (Natrium)
        (6150.0, 6250.0),  # Weitere starke Metall-Linien (Fe I)
    ]
    
    
    ccf_maske = [(4320, 4400), (4466, 4480), (4530, 4560), (4680, 4720), (4850, 4870), (4916, 4935), (5010, 5030), (5400, 5430), (5870, 5890), (6560, 6570)]
    subdwarf_windows = [    #Diese werden neben dem CCF-Plot angezeigt
        (4070.0, 4110.0),  # H_delta
        (4320.0, 4360.0),  # H_gamma
        (4455.0, 4485.0),  # He I
        (4670.0, 4700.0),#(4670, 4674),  # He II (falls sdO) oder Kontinuum-Anker
        (4840.0, 4880.0),  # H_beta
        (5870.0, 5885.0),  # He I (WICHTIG: Vor Na D bei 5890 stoppen!)
        (6545.0, 6580.0)   # H_alpha
    ]
    
    subdwarf_windows_show = [    #Diese werden neben dem End-Plot angezeigt
        #(4325.0, 4355.0),  # H_gamma
        (4840.0, 4880.0),  # H_beta
        (6550.0, 6575.0),  # H_alpha
        #(4460.0, 4480.0),  # HeI
        #(4675.0, 4695.0),   # HeII
        (5865.0, 5885.0)   # HeI 2
       
    ]
    
    subdwarf_windows_used = [   #Diese gehen in die angezeigte CCF über
        #(4093.0, 4120.0),  # H_delta
        #(4332.0, 4360.0),  # H_gamma
        #(4466.5, 4485.0),  # He I
        #(4682.0, 4693.0),#(4670, 4674),  # He II (falls sdO) oder Kontinuum-Anker
        (4852.0, 4875.0),  # H_beta
        (5860.0, 5890.0),  # He I (WICHTIG: Vor Na D bei 5890 stoppen!)
        (6550.0, 6575.0)   # H_alpha
    ]
    
    if sd_windows == 'default':
        subdwarf_windows_used = subdwarf_windows
    
    
    fg_star_windows = [
       # (4280.0, 4320.0),  # G-Bande (CH-Molekül, extrem stark bei G-Sternen)
        #(4840.0, 4880.0),  # H_beta (moderat)
        (4700, 5022),
        (5160.0, 5190.0),  # Mg I b-Triplet (Hervorragender Indikator!)
        (5320.0, 5450.0),  # Dichter Eisen- und Metall-Linienwald
        (5885.0, 5905.0),  # Na I D-Dublett (Natrium)
        (6150.0, 6250.0),  # Weitere starke Metall-Linien (Fe I)
        #(6545.0, 6580.0),   # H_alpha
    ]
    complete_window = [(4000, 6000)]
    mask_for_synthrange = (wave_synth_sdo >= 3100.0) & (wave_synth_sdo <= 7000)#16800.0)
    
    new_spectrum_index = 0
    for spectrum_index in spec_index_list:
        if data_source == 'chile':
            idx, wave, flux = np.loadtxt(directory+f"/spektrum_2d_{spectrum_index+1}_.txt")
            flux = remove_cosmic_rays_1d(np.array(flux))[0]
            
            with fits.open(directory+f'/raw_spektrum_2d_{spectrum_index+1}.fits') as hdul:
              header = hdul[0].header
              
            x_values_jd.append(header['BJD_TDB'])
            bary_corr.append(header['BARYCOR']/1000)
            
            rv_b, rv_err_b, x_b, y_b, popt_b = calculate_rv_with_ccf(wave, flux, wave_synth, flux_synth, windows = fg_star_windows, fit = 'voigt', set_half_window = 20, bary1 =  header['BARYCOR']/1000, rv_max=rv_max)
            rv_sdo, rv_err_sdo, x_sdo, y_sdo, popt_sdo = calculate_rv_with_ccf(wave, flux, pyasl.airtovac2(np.array(wave_synth_sdo[mask_for_synthrange])), flux_synth_sdo[mask_for_synthrange], windows = subdwarf_windows_used, fit = 'voigt', set_half_window = half_window, bary1 = header['BARYCOR']/1000, rv_max = rv_max, usePeak = usePeak)
            
            
        if data_source == 'tautenburg':
            idx, wave, flux = np.loadtxt(directory+f"/blazekorrigiert_spektren/out_final{spectrum_index+1}.txt")
            UV_middletimes.append(Time(datetime.fromisoformat(str(get_middle_time(directory+f"/raw_image{spectrum_index+1}.fits")))))
        
        UV_wave.append(wave)
        UV_flux.append(flux)
            
    
       
        data = idx, wave, flux
        
        
        
        rv, rv_err, x, y, popt = rv_sdo, rv_err_sdo, x_sdo, y_sdo, popt_sdo
        used_synth = 'sdB2'
        print(used_synth)
        
        xfit = np.linspace(rv-header['BARYCOR']/1000-100, rv-header['BARYCOR']/1000+100, 1000)
        xfit_b = np.linspace(min(x_b), max(x_b), 1000)
        
        
        if new_spectrum_index == plotindex:
            data = wave, flux
            #synthdata = pyasl.airtovac2(np.array(wave_synth_sdo[mask_for_synthrange])), flux_synth_sdo[mask_for_synthrange]
            #synthdata =  wave_synth, flux_synth
            
            #plotrange = (4840, 4880)
            
            combined_xdata = []
            combined_ydata = []
            
            combined_xsynthdata = []
            combined_ysynthdata = []
            
            for plotrange in show_windows:
                combined_xdata.append(plot_synth(plotrange, data, synthdata)[0])
                combined_ydata.append(plot_synth(plotrange, data, synthdata)[1])
                
                combined_xsynthdata.append(plot_synth(plotrange, data, synthdata)[2])
                combined_ysynthdata.append(plot_synth(plotrange, data, synthdata)[3])
        
            mosaic = [
                [r"H$\delta$", r"H$\alpha$"],
                [r"H$\gamma$", "2r"],
                ["HeI", "MgI b-Triplet"],
                ["HeII", "Eisen und Metalllinien"],
                [r"H$\beta$", "Na I D-Dublett"],
                ["HeI 2", "weitere Metallinien"],
                ]
            
            
            fig, axes = plt.subplot_mosaic(
                mosaic,
                figsize=(10, 10),
                width_ratios=[1, 1], 
                constrained_layout=True,
                )
            
            
            synth_plot_farbe = 'blue'
            plot_farbe = 'darkgrey'
            
            
            for idx, position in enumerate(mosaic):
                axes[position[0]].grid()
                axes[position[0]].set_ylim(0.4, 1.4)
                axes[position[0]].plot(combined_xdata[idx],combined_ydata[idx], color = plot_farbe)
                axes[position[0]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe, label = r'Synthetisches Subdwaf Spektrum')
                axes[position[0]].set_title(position[0])
                axes[position[0]].legend(fontsize = 7)
                
            for idx, position in enumerate(mosaic):
                axes[position[1]].grid()
                axes[position[1]].set_ylim(0.4, 1.4)
                axes[position[1]].plot(combined_xdata[idx+6],combined_ydata[idx+6], color = plot_farbe)
                axes[position[1]].plot(combined_xsynthdata[idx+6],combined_ysynthdata[idx+6] , color = synth_plot_farbe, label = r'Synthetisches Subdwaf Spektrum')
                axes[position[1]].set_title(position[1])
                axes[position[1]].legend(fontsize = 7)
            
           
            plt.tick_params(axis="both", labelsize=11)
            plt.show()
        
            
        
       
    
        if show_ccf_fits == 'sd':
            # print('RV_ccf: '+f'{np.round(rv,2)}','Error: '+f'{np.round(rv_err,2)}')
            # plt.figure()
            # plt.plot(x, y, label = 'CCF Hot Subdwarf', color = 'black')
            # plt.vlines(x=rv -header['BARYCOR']/1000, ymin = plt.ylim()[0],  ymax= y.max(),  linestyle="--", color = 'black', label = f'RV-Peak: {round(rv -header['BARYCOR']/1000, 2)} Km/s')
            # plt.xlabel(r'RV [km/s]')
            # plt.ylabel(r'Intensität [a.u.]')
            # plt.grid()
            # plt.plot(xfit, voigt_pro(xfit, *popt), color = 'red', label = f'Voigt-Fit') #, 
            # print(f'Synth_Spektrum: {used_synth}')
            # plt.tick_params(axis="both", labelsize=11)
            # plt.legend(fontsize=10)
            # plt.show()
            
            
            data = wave, flux
            synthdata = pyasl.airtovac2(np.array(wave_synth_sdo[mask_for_synthrange])), flux_synth_sdo[mask_for_synthrange]
            #synthdata =  wave_synth, flux_synth
            #synthdata = wave_synth2, flux_synth2
            #plotrange = (4840, 4880)
            
            combined_xdata = []
            combined_ydata = []
            
            combined_xsynthdata = []
            combined_ysynthdata = []
            
            for plotrange in subdwarf_windows: 
                combined_xdata.append(plot_synth(plotrange, data, synthdata)[0])
                combined_ydata.append(plot_synth(plotrange, data, synthdata)[1])
                
                combined_xsynthdata.append(plot_synth(plotrange, data, synthdata)[2])
                combined_ysynthdata.append(plot_synth(plotrange, data, synthdata)[3])
        
            mosaic = [
                #["gross", "oben"],
                #["gross", "mitte"],
                #["gross", "unten"]
                 ["gross", "unten2"],
                 ["gross", "unten3"],
                 ["gross", "unten4"]
                ]
            fig, axes = plt.subplot_mosaic(
                mosaic,
                figsize=(10, 5),
                width_ratios=[1, 1],  # linker Plot doppelt so breit wie die rechte Spalte
                constrained_layout=True,
                )
            
            
            synth_plot_farbe = 'blue'
            plot_farbe = 'darkgrey'
            
            axes["gross"].plot()
            axes['gross'].plot(x, y, label = 'CCF Hot Subdwarf', color = 'black')
            axes['gross'].vlines(x=rv -header['BARYCOR']/1000, ymin = axes['gross'].get_ylim()[0],  ymax= y.max(),  linestyle="--", color = 'black', label = f'RV-Peak: {round(rv -header['BARYCOR']/1000, 2)} Km/s')
            axes['gross'].set_ylim()
            axes['gross'].set_xlabel(r'RV [km/s]')
            axes['gross'].set_ylabel(r'Intensität [a.u.]')
            axes['gross'].grid()
            axes['gross'].plot(xfit, voigt_pro(xfit, *popt), color = 'blueviolet', label = f'Voigt-Fit') #, 
            axes['gross'].legend()
            #axes["gross"].set_title("CCF")
            
            # axes['oben'].grid()
            # axes['oben'].set_ylim(0.4, 1.4)
            # axes["oben"].plot(combined_xdata[0],combined_ydata[0], color = plot_farbe)
            # axes["oben"].plot(combined_xsynthdata[0],combined_ysynthdata[0] , color = synth_plot_farbe, label = r'Synthetisches Subdwaf Spektrum')
            # axes["oben"].set_title(r"H$\delta$")
            # axes["oben"].legend(fontsize = 7)
            
            # axes['mitte'].grid()
            # axes['mitte'].set_ylim(0.4, 1.4)
            # axes["mitte"].plot(combined_xdata[1],combined_ydata[1], color = plot_farbe)
            # axes["mitte"].plot(combined_xsynthdata[1],combined_ysynthdata[1] , color = synth_plot_farbe)
            # axes["mitte"].set_title(r"H$\gamma$")
            
            # axes['unten'].grid()
            # axes['unten'].set_ylim(0.4, 1.4)
            # axes["unten"].plot(combined_xdata[2],combined_ydata[2], color = plot_farbe)
            # axes["unten"].plot(combined_xsynthdata[2],combined_ysynthdata[2] , color = synth_plot_farbe)
            # axes["unten"].set_title(r"HeI")
            
            axes['unten2'].grid()
            axes['unten2'].set_ylim(0.4, 1.4)
            axes["unten2"].plot(combined_xdata[3],combined_ydata[3], color = plot_farbe)
            axes["unten2"].plot(combined_xsynthdata[3],combined_ysynthdata[3] , color = synth_plot_farbe)
            axes["unten2"].set_title(r"HeII")
            
            axes['unten3'].grid()
            axes['unten3'].set_ylim(0.4, 1.4)
            axes['unten3'].set_ylabel('Fluss (auf Kontinuumsniveau normiert)')
            axes["unten3"].plot(combined_xdata[4],combined_ydata[4], color = plot_farbe)
            axes["unten3"].plot(combined_xsynthdata[4],combined_ysynthdata[4] , color = synth_plot_farbe)
            axes["unten3"].set_title(r"H$\beta$")
            
            axes['unten4'].grid()
            axes['unten4'].set_ylim(0.4, 1.4)
            axes['unten4'].set_xlabel(r'Wellenlänge $\lambda_\text{vac}$ [$\AA$]')
            axes["unten4"].plot(combined_xdata[5],combined_ydata[5], color = plot_farbe)
            axes["unten4"].plot(combined_xsynthdata[5],combined_ysynthdata[5] , color = synth_plot_farbe)
            axes["unten4"].set_title(r"HeI")
            axes["unten4"].legend()


            plt.tick_params(axis="both", labelsize=11)
            plt.show()
            
            
        if show_ccf_fits == 'bg':
            data = wave, flux
            print('RV_Begleiter: '+f'{np.round(rv_b,2)}','Error: '+f'{np.round(rv_err_b,2)}')
            
            #(5160.0, 5190.0),  # Mg I b-Triplet (Hervorragender Indikator!)
            #(5320.0, 5450.0),  # Dichter Eisen- und Metall-Linienwald
            #(5885.0, 5905.0),  # Na I D-Dublett (Natrium)
            
            
            combined_xdata = []
            combined_ydata = []
            
            combined_xsynthdata = []
            combined_ysynthdata = []
            
            for plotrange in [(5165.0, 5190.0), (5887.0, 5901.5), (6150.0, 6200.0)]: 
                combined_xdata.append(plot_synth(plotrange, data, [wave_synth, flux_synth])[0])
                combined_ydata.append(plot_synth(plotrange, data, [wave_synth, flux_synth])[1])
                
                combined_xsynthdata.append(plot_synth(plotrange, data, [wave_synth, flux_synth])[2])
                combined_ysynthdata.append(plot_synth(plotrange, data, [wave_synth, flux_synth])[3])
                
            
            mosaic = [
                ['l', r'MgI b-Triplet'],
                ['l', 'NaI D-Dublett'],
                ['l', 'Fe und weitere Metalllinien'] 
                ]
            
            fig, axes = plt.subplot_mosaic(
                mosaic,
                figsize=(10, 5),
                width_ratios=[1, 1], 
                constrained_layout=True,
                )
            
            synth_plot_farbe = 'orange'
            
            axes['l'].plot(x_b, y_b,label = 'CCF kühler Begleiter', color = 'black')
            axes['l'].vlines(x=rv_b -header['BARYCOR']/1000, ymin = axes['l'].get_ylim()[0],  ymax= max(voigt_pro(xfit_b, *popt_b)),  linestyle="--", color = 'black', label = f'RV-Peak: {round(rv_b -header['BARYCOR']/1000, 2)} Km/s')
            axes['l'].set_xlabel(r'RV [km/s]')
            axes['l'].set_ylabel(r'Intensität [a.u.]')
            axes['l'].grid()
            axes['l'].plot(xfit_b, voigt_pro(xfit_b, *popt_b), color = 'red', label = 'Voigt-Fit')
            axes['l'].legend()
            
            for idx, position in enumerate(mosaic):
                if idx == 0:
                    axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe, label = r'Synthetisches F/G-Stern Spektrum')
                if idx ==1:
                    axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe)
                    axes[position[1]].set_ylabel('Fluss (auf Kontinuumsniveau normiert)')
                if idx ==2:
                    axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe)
                    axes[position[1]].set_xlabel(r'Wellenlänge $\lambda_\text{vac}$ [$\AA$]')
                axes[position[1]].grid()
                axes[position[1]].set_ylim(0.1, 1.4)
                axes[position[1]].plot(combined_xdata[idx],combined_ydata[idx], color = plot_farbe)
                axes[position[1]].set_title(position[1])
                axes[position[1]].legend(fontsize = 7)
            
            plt.tick_params(axis="both", labelsize=11)
            plt.show()
        
        rv_list_ccf.append(rv)
        rv_err_list_ccf.append(rv_err)
        
        rv_list_begleiter.append(rv_b)
        rv_err_list_begleiter.append(rv_err_b)
        
        new_spectrum_index = new_spectrum_index + 1
        
    rv_test, rv_test_err = make_rel_rv_array(UV_wave, UV_flux, halfwindow = 15, showplot = False, bary = bary_corr) # , bary = bary_corr
  
    
    x_values_birger = []
    x_values_jd = np.append(x_values_jd, x_values_birger)
    x_values_jd_ges = x_values_jd - min(x_values_jd)
    
    velocitys_ccf = np.array(rv_list_ccf) 
    rv_test = np.array(rv_test) 
    
    
    offset = np.mean(velocitys_ccf)
    
    
    
    t, rv_lines, rverr_lines = np.loadtxt("linefit_data_objekt1.txt", delimiter=";", unpack=True)
   
    
    #offset = np.mean(rv_lines)
    
    rv_final = rv_test + offset
    
    
    mosaic = [
        ['l', r'HeI'],
        ['l', 'HeII'],
        ['l', 'HeI '] #'HeII'
        ]
    fig, axes = plt.subplot_mosaic(
        mosaic,
        figsize=(10, 5),
        width_ratios=[2, 1], 
        constrained_layout=True,
        )
    
    combined_xdata = []
    combined_ydata = []
    
    combined_xsynthdata = []
    combined_ysynthdata = []
    
    for plotrange in subdwarf_windows_show:
        combined_xdata.append(plot_synth(plotrange, [UV_wave[plotindex], UV_flux[plotindex]], synthdata)[0])
        combined_ydata.append(plot_synth(plotrange, [UV_wave[plotindex], UV_flux[plotindex]], synthdata)[1])
        
        combined_xsynthdata.append(plot_synth(plotrange, [UV_wave[plotindex], UV_flux[plotindex]], synthdata)[2])
        combined_ysynthdata.append(plot_synth(plotrange, [UV_wave[plotindex], UV_flux[plotindex]], synthdata)[3])
    
    synth_plot_farbe = 'blue'
    plot_farbe = 'darkgrey'
    
    for idx, position in enumerate(mosaic):
        axes[position[1]].grid()
        axes[position[1]].set_ylim(0.4, 1.4)
        axes[position[1]].plot(combined_xdata[idx],combined_ydata[idx], color = plot_farbe)
        if idx == 2:
            axes[position[1]].set_xlabel(r'Wellenlänge $\lambda_\text{vac}$ [$\AA$]')
            axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe)
        if idx == 1:
            axes[position[1]].set_ylabel('Fluss (auf Kontinuumsniveau normiert)')
            axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe)
        if idx == 0:
            axes[position[1]].plot(combined_xsynthdata[idx],combined_ysynthdata[idx] , color = synth_plot_farbe, label = r'Synthetisches SD Spektrum')
        
        axes[position[1]].set_title(position[1])
        axes[position[1]].legend(fontsize = 7)
    
    
    #axes['l'].errorbar(t-min(t), rv_lines, yerr = rverr_lines,marker='o', linestyle='none', capsize=5, label = 'Radialgeschwindigkeiten aus Linienfitts')
    
    if len(velocitys_ccf) > 1:
        p_synth = calc_p(np.array(velocitys_ccf), np.array(rv_err_list_ccf)*10)
        axes['l'].errorbar(x_values_jd_ges, velocitys_ccf, yerr = np.array(rv_err_list_ccf)*10, marker='o', linestyle='none', capsize=5, color = 'red', label = fr'Kreuz-Korrelation (vgl. zu Synth): log(p) $\approx$ {np.round(np.log10(p_synth), 2)}')
        
        from scipy.stats import t
        
        niveau = 0.95
        N = len(velocitys_ccf)
        t_wert = t.ppf((1 + niveau) / 2, df=N - 1)
        
        print(offset, (np.std(velocitys_ccf, ddof=1)*t_wert)/np.sqrt(N))
        print(f'Synth: log(p) = {np.log10(p_synth)}')
        print('')
    else:
        print('nur ein Spektrum!')
        print('')
        axes['l'].errorbar(x_values_jd_ges, velocitys_ccf, yerr = np.array(rv_err_list_ccf)*10, marker='o', linestyle='none', capsize=5, color = 'red', label = 'Kreuz-Korrelation (vgl. zu Synth)')
        #rv_final, rv_test_err = None, None
    
    if len(spec_index_list) > 2:
        p_cons = calc_p(np.array(rv_final), np.array(rv_test_err))
        #axes['l'].errorbar(x_values_jd_ges, rv_final, yerr = rv_test_err, marker='o', linestyle='none', capsize=5, color = 'orange', label = fr'Kreuz-Korrelation (zw. Einzelspektren): log(p) $\approx$ {np.round(np.log10(p_cons), 2)}')
        print(f'Consist: log(p) = {np.log10(p_cons)}')
        print('')
    if show_bg == 1:
        axes['l'].errorbar(x_values_jd_ges, rv_list_begleiter, yerr = np.array(rv_err_list_begleiter)*10, marker="D", linestyle='none', capsize=5, color = 'green', label = 'Begleiter')
    
    axes['l'].scatter(x_values_jd_ges[plotindex], velocitys_ccf[plotindex], s=150, facecolors='none', edgecolors= 'black', linewidths=2 ,label = 'Beispielspektrum')
    axes['l'].grid()
    axes['l'].set_xlabel(f'BJD Zeit seit {round(min(x_values_jd), 2)} [d]')
    axes['l'].set_ylabel('RV [km/s]')
    #plt.title(f'{object_name} ({starnumber})')
    axes['l'].set_title(f'RV-Verlauf von {object_name}')
    axes['l'].legend() #loc="lower right"
    
    plt.show()
    
    return x_values_jd_ges + min(x_values_jd), velocitys_ccf, np.array(rv_err_list_ccf)*10, rv_final, rv_test_err, rv_list_begleiter, np.array(rv_err_list_begleiter)*10
    

def main():
    
    spec_index_lists = [[0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                        list(range(1)), #komplet von Begleiterlinien überlagert
                        list(range(3)), #syntidx: 3
                        list(range(1)), #krass überlagert von Begleiterlinien, synthidx: 3
                        list(range(2)), #synthidx: 9
                        list(range(1)), #krass überlagert von Begleiterlinien + Linienverbreiterung durch rotation
                        list(range(1)), #krass überlagert von Begleiterlinien, synthidx: 4
                        list(range(3)), #synthidx: 3
                        list(range(4))+list(range(5,6)),  #vorletztes Spektrum weggelassen
                        list(range(1)),  #synthidx: 2
                        list(range(1)),  #praktisch nur begleiterlinien sichtbar, synthidx: 2
                        [0, 1, 2, 3, 5, 6, 7, 8],   #He1 Linie manchmal da, manchmal nicht
                        list(range(4)),   #sehr unsichere Ergebnisse
                        [0, 1, 3],        #praktisch nur begleiterlinien sichtbar
                        list(range(1)),   #specidx: 6, schlechtes SNR
                        list(range(2)),   #praktisch nur begleiterlinien sichtbar, specidx: 3
                        list(range(2)),   #synthidx: 0, leichte rotation
                        list(range(2,6)), #gut
                        list(range(2)),   #praktisch nur begleiterlinien sichtbar
                        list(range(1)),   #starke abweichung von Linienfit, synthidx: 2
                        list(range(1)),   #praktisch nur begleiterlinien sichtbar,  synthidx: 1
                        list(range(1)),   #praktisch nur begleiterlinien sichtbar,  synthidx: 1
                        list(range(1)),   #synthidx: 1, starke rotation?
                        list(range(13)),  #gut
                        list(range(1)),   #synthidx: 1
                        [1, 2, 3],        #synthidx: 7, nur nr. 1 gut, der Rest mit schlechtem SNR
                        list(range(2)),   #synthidx: 7
                        [0, 1, 2, 4],   #gut (sdB) +Begleiter (nicht ganz so gut), vermutlich Rotationsverbreiterung
                        list(range(1,3)),#praktisch nur begleiterlinien sichtbar
                        list(range(4)), #sichtbar: balmer, heI(4470->breit, 5875->schmaler), HeII leicht 
                        list(range(2)), #praktisch nur begleiterlinien sichtbar
                        list(range(1)), #praktisch nur begleiterlinien sichtbar
                        list(range(2)), #save kein sd, weggelassen
                        [1, 3, 4, 5, 6, 7, 8, 9, 10, 11],#list(13),#letzes Spektrum herausgenommen
                        list(range(5)), #gut
                        [0, 3], #erstes und vorletztes weg, half_window 9,  #praktisch nur begleiterlinien sichtbar
                        list(range(1)), #praktisch nur begleiterlinien sichtbar, synthids: 2
                        list(range(2)), #praktisch nur begleiterlinien sichtbar, synthids: 2
                        list(range(2)), #praktisch nur begleiterlinien sichtbar, synthids: 2
                        list(range(4)), #gut
                        list(range(34)),
                        list(range(1))+list(range(3, 6)) #sehr guter Fit
                             ]
    
    show_bg = [0,1,0,1,0,
               1,1,1,1,1,
               1,0,1,1,0,
               1,1,0,1,1,
               1,1,1,0,0,
               1,0,1,1,1,
               1,1,1,0,0,
               1,1,1,1,0,
               0,0
        ]
    
    half_windows = [20 for _ in range(42)]
    
    
    starnumber = 30
    t, rv, rv_err, rv2, rv_err2, rv_b, rv_err_b = analyze_star('chile', starnumber, spec_index_lists[starnumber-1], show_bg[starnumber-1], 25, rv_max = 250, usePeak = False, show_ccf_fits = 'bg', synt_spec_inx = -6, plotindex = 0)

    #t_lines, rv_lines, rverr_lines = np.loadtxt("linefit_data_objekt1.txt", delimiter=";", unpack=True)
   
    #make_latex_tabel(t_lines, rv_lines, rverr_lines)
    make_latex_tabel(t, rv, rv_err)
    make_latex_tabel(t, rv2, rv_err2)
    make_latex_tabel(t, rv_b, rv_err_b)
    
    #print('T = ',calc_period(t, rv_lines, rverr_lines, 400))
    
    drucke(finde_perioden(t, rv, rv_err, n_kandidaten=25))
    drucke(finde_perioden(t, rv2, rv_err2, n_kandidaten=25))
    
    T_test = 500
    
    #print('T = ',calc_period(t, rv2, rv_err2,T_test))
    print('T = ',calc_period_kepler(t, rv2, rv_err2, T_test))
    
    
    #print('T = ',calc_period(t, rv, rv_err, T_test))
    print('T = ',calc_period_kepler(t, rv, rv_err, T_test))
    
    #print('T = ',calc_period_kepler(t_lines, rv_lines, rverr_lines, T_test))
    
    #print('T = ',calc_period(t, rv2, rv_err2,6.2193))
    #print('T = ',calc_period(t, rv2, rv_err2, 3.7239))
    #print('T = ',calc_period(t, rv, rv_err, 5.7615))
    
    #print('T = ',calc_period(t, rv2, rv_err2, 1.45))
    
  
    
    # spec_index_list = list(range(2))+list(range(3,13))
    # for starnumber in list(range(1,41))+list(range(42,43)):
    #    if len(spec_index_lists[starnumber-1]) > 2:
    #        analyze_star(starnumber, spec_index_lists[starnumber-1], show_bg[starnumber-1], half_windows[starnumber-1], rv_max = 250)
   
    
    
main()