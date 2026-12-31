import numpy as np
from scipy.signal import correlate, medfilt
from scipy.signal import correlation_lags
from scipy.interpolate import interp1d
from scipy.special import voigt_profile, wofz
from scipy.optimize import curve_fit
from PyAstronomy.pyasl import crosscorrRV
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from self_improvement_alorithen import rvs_from_self_improved, self_improve





def remove_cosmic_rays_1d(flux, threshold=2.5, window=3):
    """
    Entfernt Cosmic-Ray-Spikes aus einem einzelnen 1D-Spektrum 
    mittels Gradienten-Analyse und robustem MAD-Schwellenwert.
    
    Parameter:
    - flux: 1D-Array der Flusswerte des Spektrums
    - threshold: Empfindlichkeit (Standard: 5.0). Höher = weniger aggressiv.
    - window: Anzahl der Nachbarpixel, die um den Spike herum mit entfernt werden.
    
    Rückgabe:
    - cleaned_flux: Das bereinigte Spektrum
    - cosmic_mask: Boolesches Array der erkannten Cosmic-Ray-Pixel
    """
    cleaned_flux = flux.copy()
    
    # 1. Erste Ableitung berechnen (erkennt abrupte Sprünge)
    diff = np.diff(flux)
    
    # 2. Robustes Rauschen über Median Absolute Deviation (MAD) der Ableitung bestimmen
    median_diff = np.median(diff)
    mad = np.median(np.abs(diff - median_diff))
    sigma_diff = 1.4826 * mad  # Skalierungsfaktor für Normalverteilung
    
    if sigma_diff == 0:
        return cleaned_flux, np.zeros_like(flux, dtype=bool)
        
    # 3. Modified Z-Scores auf die Ableitung anwenden
    mod_z_scores = 0.6745 * (diff - median_diff) / sigma_diff
    
    # Cosmic Rays erzeugen einen extrem hohen Z-Score in der Ableitung
    spike_indices = np.where(np.abs(mod_z_scores) > threshold)[0]
    
    # 4. Maske für die betroffenen Pixel erstellen (inklusive Randpixel des Spikes)
    mask = np.zeros_like(flux, dtype=bool)
    for idx in spike_indices:
        start = max(0, idx - window)
        end = min(len(flux), idx + window + 2)
        mask[start:end] = True
        
    # 5. Ersetzen der schadhaften Pixel durch lineare Interpolation der Nachbarn
    bad_indices = np.where(mask)[0]
    good_indices = np.where(~mask)[0]
    
    if len(good_indices) > 1:
        cleaned_flux[bad_indices] = np.interp(bad_indices, good_indices, flux[good_indices])
        
    return cleaned_flux, mask

def gauss(x, a, x0, sigma, c):
  """Hilfsfunktion für den Gauß-Fit an den CCF-Peak."""
  return a * np.exp(-((x - x0) ** 2) / (2 * sigma**2)) + c
    
def voigt_pro(x, mu, sigma, gamma, F, A):
    return -F*voigt_profile(x-mu, sigma, gamma) + A


def voigt_fwhm_from_params(sigma, gamma):
    """Berechnet die Voigt-FWHM nach Olivero & Longbothum (1977) aus sigma und gamma."""
    f_g = 2.0 * sigma * np.sqrt(2.0 * np.log(2.0))
    f_l = 2.0 * gamma
    return 0.5346 * f_l + np.sqrt(0.2166 * (f_l**2) + (f_g**2))


def calculate_rv_with_ccf(
    wave_obs, flux_obs, wave_synth, flux_synth, rv_max=250, windows=None, fit = 'voigt', set_half_window = 90, bary1 = 0, bary2 = 0, synth = True, usePeak = False):
    """Berechnet die Radialgeschwindigkeit durch Kreuzkorrelation.
    Parameters:
    -----------
    wave_obs, flux_obs : ndarray
        Beobachtetes Spektrum.
    wave_synth, flux_synth : ndarray
        Synthetisches Spektrum.
    rv_max : float
        Maximaler Suchbereich in km/s.
    windows : liste von tuples, optional
        Liste von Wellenlängen-Intervallen [(min1, max1), (min2, max2), ...], 
        in denen die Kreuzkorrelation stattfinden soll.
    """
    c_light = 299792.458  # Lichtgeschwindigkeit in km/s

    # Schritt A: Gemeinsamen Wellenlängenbereich finden
    w_min = max(wave_obs.min(), wave_synth.min())
    w_max = min(wave_obs.max(), wave_synth.max())

    if w_min >= w_max:
        raise ValueError(
            "Keine Überschneidung im Wellenlängenbereich! Bitte Einheiten prüfen."
        )

    # Schritt B: Logarithmisches Rebinning
    npix = 60000
    log_wave = np.linspace(np.log(w_min), np.log(w_max), npix)
    d_ln_lambda = log_wave[1] - log_wave[0]
    velocity_step = c_light * d_ln_lambda

    # Interpolation
    flux_obs_interp = np.interp(
        np.exp(log_wave), wave_obs, flux_obs, left=1.0, right=1.0
    )
    flux_synth_interp = np.interp(
        np.exp(log_wave), wave_synth, flux_synth, left=1.0, right=1.0
    )

    # Schritt C: Kontinuum normalisieren
    f_obs_n = flux_obs_interp - 1.0

    window_size = 7101

    if synth == True:
        synth_continuum = medfilt(
            flux_synth_interp,
            kernel_size=window_size if window_size < len(flux_synth_interp) else 3,
    )
        flux_synth_norm = flux_synth_interp / synth_continuum
        f_synth_n = flux_synth_norm - 1.0

    else: f_synth_n = flux_synth_interp - 1.0 
        
    # Maskierung für getrennte Bereiche anwenden
    if windows is not None:
        # Erstelle ein Boolesches Array für das logarithmische Gitter
        valid_mask = np.zeros_like(log_wave, dtype=bool)
        current_wavelengths = np.exp(log_wave)
        
        for w_start, w_end in windows:
            valid_mask |= (current_wavelengths >= w_start) & (current_wavelengths <= w_end)
            
        # Bereiche außerhalb der Fenster auf 0.0 setzen (nach Mittelwert-Subtraktion ist das neutral)
        f_obs_n[~valid_mask] = 0.0
        f_synth_n[~valid_mask] = 0.0

    # NaN-Sicherheit
    f_obs_n = np.nan_to_num(f_obs_n, nan=0.0, posinf=0.0, neginf=0.0)
    f_synth_n = np.nan_to_num(f_synth_n, nan=0.0, posinf=0.0, neginf=0.0)

    # Schritt D: Kreuzkorrelation berechnen
    ccf = correlate(f_obs_n, f_synth_n, mode="full", method="auto")
    lags = correlation_lags(len(f_obs_n), len(f_synth_n), mode="full")
    shifts_km_s = lags * velocity_step
    # Auf Suchbereich begrenzen
    mask = np.abs(shifts_km_s) <= rv_max
    shifts_filtered = shifts_km_s[mask]
    ccf_filtered = ccf[mask]
    ccf_filtered = np.nan_to_num(ccf_filtered, nan=0.0, posinf=0.0, neginf=0.0)

    # Schritt E: Sub-Pixel-Genauigkeit durch Voigt/Gauß-Fit
    peak_idx = np.argmax(ccf_filtered)
    half_window = set_half_window
    start_idx = max(0, peak_idx - half_window)
    end_idx = min(len(ccf_filtered), peak_idx + half_window + 1)
    
    popt = None
    if end_idx - start_idx >= 4:
        c_guess = np.median(ccf_filtered)
        p0_gauss = [
            ccf_filtered[peak_idx] - np.median(ccf_filtered),
            shifts_filtered[peak_idx],
            velocity_step,
            c_guess,
        ]

        p0_voigt = [
            
            shifts_filtered[peak_idx],
            velocity_step,
            velocity_step * 0.1,
            -(ccf_filtered[peak_idx] - np.median(ccf_filtered)),
            c_guess,
        ]
        
        lower_bounds = [0.0, shifts_filtered[start_idx], 0.1 * velocity_step, c_guess - 5]
        upper_bounds = [np.inf, shifts_filtered[end_idx - 1], 30.0 * velocity_step, c_guess+5 ]
        
        lower_bounds_voigt = [shifts_filtered[start_idx], 0.05 * velocity_step, 0.0, -np.inf, c_guess - 20]
        upper_bounds_voigt = [shifts_filtered[end_idx - 1], 30 * velocity_step, np.inf, 0,  c_guess+30]
        

        
        try:
            popt_gauss, pcov_gauss = curve_fit(
                gauss,
                shifts_filtered[start_idx:end_idx],
                ccf_filtered[start_idx:end_idx],
                p0=p0_gauss,
                bounds=(lower_bounds, upper_bounds)
            )
            popt_voigt, pcov_voigt = curve_fit(
                voigt_pro,
                shifts_filtered[start_idx:end_idx],
                ccf_filtered[start_idx:end_idx],
                p0=p0_voigt,
                bounds=(lower_bounds_voigt, upper_bounds_voigt)
            )

            if fit == 'gauss':            
                popt = popt_gauss
                pcov = pcov_gauss
                rv_measured = popt[1]
                perr = np.sqrt(np.diag(pcov))
                rv_error = perr[1]
            elif fit == 'voigt':
                popt = popt_voigt
                pcov = pcov_voigt
                rv_measured = popt[0]
                if usePeak == True:
                    rv_measured = shifts_filtered[peak_idx]
                perr = np.sqrt(np.diag(pcov))
                #print(perr)
                rv_error = perr[0]
        except RuntimeError:
            rv_measured = shifts_filtered[peak_idx]
            rv_error = velocity_step
    else:
        rv_measured = shifts_filtered[peak_idx]
        rv_error = velocity_step
        
    return rv_measured + (bary1-bary2), rv_error, shifts_filtered, ccf_filtered, popt


def analyze_rv_period(times, rvs, rv_errors=None, top_n=5):
    """
    Berechnet das Lomb-Scargle-Periodogramm und gibt die Top-N Perioden aus.
    
    Parameters:
    -----------
    times : ndarray
        Beobachtungszeiten.
    rvs : ndarray
        Radialgeschwindigkeiten.
    rv_errors : ndarray, optional
        Fehler der Radialgeschwindigkeiten.
    top_n : int, optional
        Anzahl der besten Perioden, die ausgegeben werden sollen (Standard: 5).
    """
    
    # 1. Frequenzbereich definieren
    time_span = np.ptp(times)
    min_freq = 1.0 / (time_span * 2.0)
    
    min_dt = np.min(np.diff(np.sort(times)))
    max_freq = 0.5 / min_dt 

    # Frequenzgitter und Lomb-Scargle Leistung berechnen
    frequencies = np.linspace(min_freq, max_freq, 50000)
    power = LombScargle(times, rvs, rv_errors).power(frequencies)
    periods = 1.0 / frequencies

    # 2. Peaks (lokale Maxima) im Power-Spektrum finden
    peak_indices, _ = find_peaks(power)
    
    # Falls keine Peaks gefunden werden (Sicherheitsnetz), globale Maxima nehmen
    if len(peak_indices) == 0:
        peak_indices = np.argsort(power)[-top_n:][::-1]
    else:
        # Nach Leistung (Power) absteigend sortieren und die besten top_n auswählen
        sorted_peak_idx = np.argsort(power[peak_indices])[::-1]
        peak_indices = peak_indices[sorted_peak_idx[:top_n]]

    top_periods = periods[peak_indices]
    top_powers = power[peak_indices]

    # 3. Ergebnisse ausgeben
    print(f"--- Top {top_n} Perioden ---")
    for i, (p, pow_val) in enumerate(zip(top_periods, top_powers), 1):
        print(f"{i}. Periode: {p:.4f} Tage (Leistung/Power: {pow_val:.4f})")

    # 4. Visualisierung
    plt.figure(figsize=(12, 6))
    plt.plot(periods, power, color='b', lw=1, label="Lomb-Scargle Spektrum")
    
    # Die Top-N Perioden im Diagramm markieren
    for i, (p, pow_val) in enumerate(zip(top_periods, top_powers), 1):
        plt.axvline(p, color='r', linestyle='--', alpha=0.7, 
                    label=f'#{i}: {p:.2f} d (Power: {pow_val:.2f})')
        
    plt.xlabel("Periode [Tage]")
    plt.ylabel("Lomb-Scargle Leistung (Power)")
    plt.title(f"Top {top_n} Perioden im Radialgeschwindigkeits-Periodogramm")
    plt.xscale('log')
    plt.xlim(periods.min(), periods.max())
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    return top_periods, top_powers, periods, power


def correct_blaze(wave, flux, poly_order=4, n_iter=5, sigma_clip=2.5):
    """
    Korrigiert die Blaze-Funktion (Kontinuum) eines Spektrums mit starken Emissionslinien.
    
    Parameter:
    - wave: Wellenlängen-Array
    - flux: Fluss-Array
    - poly_order: Grad des Polynoms für die Blaze-Funktion (typisch 3 bis 5)
    - n_iter: Anzahl der Iterationen für das Ausreißer-Clipping
    - sigma_clip: Schwellenwert in Vielfachen des Rauschens für positive Ausreißer
    
    Rückgabe:
    - norm_flux: Das normierte Spektrum (flux / blaze)
    - blaze: Die gefittete Blaze-Funktion
    """
    # Start mit allen Punkten als gültig für das Kontinuum
    mask = np.ones_like(flux, dtype=bool)
    
    for _ in range(n_iter):
        # 1. Polynom-Fit an die aktuell als Kontinuum eingestuften Punkte
        coeffs = np.polyfit(wave[mask], flux[mask], deg=poly_order)
        blaze = np.polyval(coeffs, wave)
        
        # 2. Residuen berechnen (Abweichung vom Fit)
        residuals = flux - blaze
        
        # 3. Rauschen (Standardabweichung) nur aus negativen oder moderaten Residuen schätzen,
        # damit die Emissionslinie (stark positive Residuen) die Rauschschätzung nicht verfälscht.
        negative_residuals = residuals[residuals <= 0]
        if len(negative_residuals) > 0:
            noise = np.std(negative_residuals) * np.sqrt(2) # Symmetrie-Abschätzung
        else:
            noise = np.std(residuals)
            
        if noise == 0:
            noise = 1e-6
            
        # 4. Asymmetrisches Maskieren: 
        # Wir entfernen alles, was deutlich WEIT ÜBER dem Fit liegt (Emissionslinien).
        # Absorptionslinien (negative Residuen) dürfen das Kontinuum nicht stören, 
        # aber wir kappen sie nicht nach oben, um den Peak zu schützen.
        mask = residuals < (sigma_clip * noise)
        
    # Finalen Fit mit der letzten Maske berechnen
    coeffs_final = np.polyfit(wave[mask], flux[mask], deg=poly_order)
    blaze = np.polyval(coeffs_final, wave)
    
    # Normierung
    norm_flux = flux / blaze
    
    return norm_flux, blaze




# def solve_relative_rvs2(D, S):
#     """D[i,j] = v_i - v_j. Nebenbedingung: sum(v) = 0, alle Punkte bekommen Fehler."""
#     n = D.shape[0]
#     A, y, sig = [], [], []
#     for i in range(n):
#         for j in range(i + 1, n):
#             d = 0.5 * (D[i, j] - D[j, i])
#             s = 0.5 * np.hypot(S[i, j], S[j, i])
#             if not np.isfinite(d) or not np.isfinite(s) or s <= 0:
#                 continue
#             row = np.zeros(n); row[i] = 1.0; row[j] = -1.0
#             A.append(row); y.append(d); sig.append(s)

#     # Nebenbedingung sum(v) = 0 als sehr genaue "Messung"
#     A.append(np.ones(n)); y.append(0.0); sig.append(1e-6)

#     A, y, sig = np.array(A), np.array(y), np.array(sig)
#     Aw, yw = A / sig[:, None], y / sig
#     cov = np.linalg.inv(Aw.T @ Aw)
#     v = cov @ Aw.T @ yw
#     dof = max(len(y) - 1 - (n - 1), 1)          # Nebenbedingung zählt nicht als Messung
#     chi2_red = np.sum((yw - Aw @ v)[:-1] ** 2) / dof
#     err = np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2_red))
#     return v, err, chi2_red

def solve_relative_rvs(D, S):
    """D[i,j] = v_i - v_j. Lösung mit minimaler Norm, d.h. sum(v) = 0."""
    n = D.shape[0]
    A, y, sig = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = 0.5 * (D[i, j] - D[j, i])
            s = 0.5 * np.hypot(S[i, j], S[j, i])
            if not np.isfinite(d) or not np.isfinite(s) or s <= 0:
                continue
            row = np.zeros(n); row[i] = 1.0; row[j] = -1.0
            A.append(row); y.append(d); sig.append(s)

    A, y, sig = np.array(A), np.array(y), np.array(sig)
    Aw, yw = A / sig[:, None], y / sig

    # Lösung mit kleinster Norm (hat automatisch sum(v) = 0)
    v = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    v -= v.mean()          # Sicherheitsnetz gegen Rundungsfehler

    # Kovarianz: Pseudoinverse, weil AwᵀAw singulär ist
    cov = np.linalg.pinv(Aw.T @ Aw)

    # Freiheitsgrade: m Messungen, n-1 freie Parameter
    dof = max(len(y) - (n - 1), 1)
    chi2_red = np.sum((yw - Aw @ v) ** 2) / dof
    err = np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2_red))
    return v, err, chi2_red


    
def make_rel_rv_array(waves, fluxes, halfwindow = 20, showplot = True, bary = np.zeros(100), synth = False):

    n = len(waves)
    half_window = halfwindow


    subdwarf_windows_default = [
    (4085.0, 4120.0),  # H_delta
    (4320.0, 4360.0),  # H_gamma
    (4455.0, 4485.0),  # He I
    (4670.0, 4700.0),  # He II (falls sdO) oder Kontinuum-Anker
    (4840.0, 4880.0),  # H_beta
    (5860.0, 5890.0),  # He I (WICHTIG: Vor Na D bei 5890 stoppen!)
    (6545.0, 6580.0)   # H_alpha
]
    
    subdwarf_windows_test = [   #Diese gehen in die angezeigte CCF über (chile)
        #(4093.0, 4120.0),  # H_delta
        #(4332.0, 4360.0),  # H_gamma
        #(4466.5, 4485.0),  # He I
        (4682.0, 4693.0),#(4670, 4674),  # He II (falls sdO) oder Kontinuum-Anker
        #(4852.0, 4875.0)  # H_beta
        #(5860.0, 5890.0),  # He I (WICHTIG: Vor Na D bei 5890 stoppen!)
        #(6550.0, 6575.0)   # H_alpha
    ]
    subdwarf_windows_test2 = [   #Diese gehen in die angezeigte CCF über (tautenburg)
        #(4093.0, 4120.0),  # H_delta
        (4332.0, 4360.0),  # H_gamma
        (4466.5, 4485.0),  # He I
        (4682.0, 4693.0),#(4670, 4674),  # He II (falls sdO) oder Kontinuum-Anker
        (4852.0, 4875.0),  # H_beta
        #(4550, 4555) # SiIII
    
    ]
    
    
    subdwarf_windows = subdwarf_windows_test
    
    rv = [[0 for _ in range(len(waves))] for _ in range(len(waves))]
    err = [[0 for _ in range(len(waves))] for _ in range(len(waves))]
    
    
    
    for i in range(n):
        for j in range(n):
            rv[i][j], err[i][j], x, y, popt = calculate_rv_with_ccf(
    waves[i], fluxes[i], waves[j], fluxes[j], windows= subdwarf_windows,
    fit='voigt', set_half_window=half_window,
    bary1=bary[i], bary2=bary[j], synth = synth) 

            xfit = np.linspace(min(x), max(x), 1000)
            
            if showplot == True:
                print(rv[i][j])
                plt.figure()
                plt.plot(x, y)
                plt.grid()
                plt.plot(xfit, voigt_pro(xfit, *popt), color = 'red', label = 'Voigt-Fit')
                plt.show()

    #Vp, Sp = self_improve(rv, err, scale_errors = True)
    rv_test, rv_test_err, chi2_red = solve_relative_rvs(np.array(rv), S = np.array(err))
    # Variante A: relativ zum Mittelwert aller Spektren (alle Punkte haben Fehler)
    #rv_test, rv_test_err = rvs_from_self_improved(Vp, Sp)


#compute_relative_rvs(np.array(all_rv_deltas), S = np.array(all_rv_deltas_err))
    
    return rv_test, rv_test_err