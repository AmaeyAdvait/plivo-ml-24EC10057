"""Feature engineering for EOT detection. All features computed ONLY from
audio[0:pause_start] plus prior-pause metadata already known to a live agent
at feature time (earlier pauses in the same turn have already ended).
"""
import sys, os
sys.path.insert(0, '/home/claude/eot/eot_handout/starter/starter')
import numpy as np
from features import load_wav, speech_before, frame_energy_db, f0_contour, frames, HOP_MS, FRAME_MS

WINDOW_S = 1.8  # context window before pause_start


def fix_octave_jumps(f0, max_ratio=1.6):
    """Cheap octave-jump cleanup: if a voiced frame jumps >max_ratio from the
    previous voiced frame and jumping back down/up by ~2x fixes it, correct it."""
    f0 = f0.copy()
    last_voiced = None
    for i in range(len(f0)):
        if f0[i] <= 0:
            continue
        if last_voiced is not None and last_voiced > 0:
            ratio = f0[i] / last_voiced
            if ratio > max_ratio:
                # candidate octave-up error
                halved = f0[i] / 2
                if abs(halved - last_voiced) < abs(f0[i] - last_voiced):
                    f0[i] = halved
            elif ratio < 1 / max_ratio:
                doubled = f0[i] * 2
                if abs(doubled - last_voiced) < abs(f0[i] - last_voiced):
                    f0[i] = doubled
        last_voiced = f0[i]
    return f0


def median_smooth(f0, k=5):
    out = f0.copy()
    n = len(f0)
    for i in range(n):
        lo, hi = max(0, i - k // 2), min(n, i + k // 2 + 1)
        w = f0[lo:hi]
        vw = w[w > 0]
        if f0[i] > 0 and len(vw) > 0:
            out[i] = np.median(vw)
    return out


from scipy.signal import butter, sosfiltfilt, hilbert

OSC_WINDOW_S = 3.0  # longer causal look-back specifically for oscillatory analysis
FRAME_HZ = 1000.0 / HOP_MS  # 100 Hz, frame-level "sample rate" for the energy envelope


def oscillatory_band_features(env_linear, fs=FRAME_HZ):
    """Delta (1-3Hz) / theta (3-8Hz) bandpass-filtered envelope features,
    motivated by Giraud & Poeppel (2012): cortical delta/theta oscillations
    track the multi-timescale rhythmic structure of speech (phrasal /
    syllabic). Zero-phase (filtfilt) so no causality violation is introduced
    by filter group delay -- the filter only ever sees audio already in the
    causal window, and filtfilt's non-causal artifact is confined to
    smoothing WITHIN that already-causal window, not reaching into the future.
    """
    n = len(env_linear)
    out = {'delta_amp_last': 0.0, 'delta_amp_slope': 0.0, 'delta_phase_sin': 0.0, 'delta_phase_cos': 0.0,
           'theta_amp_last': 0.0, 'theta_amp_slope': 0.0, 'theta_phase_sin': 0.0, 'theta_phase_cos': 0.0}
    min_len = int(fs * 1.2)  # need enough samples for a low-order low-freq filter to be meaningful
    if n < min_len:
        return out

    x = env_linear - env_linear.mean()
    nyq = fs / 2.0

    for band, lo, hi in [('delta', 1.0, 3.0), ('theta', 3.0, 8.0)]:
        try:
            sos = butter(2, [lo / nyq, min(hi / nyq, 0.99)], btype='band', output='sos')
            filtered = sosfiltfilt(sos, x)
            analytic = hilbert(filtered)
            amp = np.abs(analytic)
            phase = np.angle(analytic)
            last_amp = float(amp[-int(fs * 0.3):].mean()) if n >= int(fs * 0.3) else float(amp.mean())
            half = n // 2
            amp_slope = float(amp[half:].mean() - amp[:half].mean())
            last_phase = float(phase[-1])
            out[f'{band}_amp_last'] = last_amp
            out[f'{band}_amp_slope'] = amp_slope
            out[f'{band}_phase_sin'] = float(np.sin(last_phase))
            out[f'{band}_phase_cos'] = float(np.cos(last_phase))
        except Exception:
            pass  # keep zeros if filter design fails on a pathological window

    return out


from scipy.signal import lfilter, butter as _butter_sos_helper

ADAPT_WINDOW_S = 3.0  # same long causal look-back as the oscillatory features
ADAPT_TAU_S = 0.3      # leaky-integrator time constant (design choice, ~SSA-plausible range)


def band_energy_envelope(x, sr, lo, hi, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    """RMS energy envelope (linear) of x bandpass-filtered to [lo, hi] Hz."""
    nyq = sr / 2.0
    try:
        sos = butter(4, [max(lo, 1) / nyq, min(hi, nyq - 1) / nyq], btype='band', output='sos')
        xf = sosfiltfilt(sos, x)
    except Exception:
        xf = x
    fr = frames(xf, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([])
    return np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)


def adaptation_features(env, fs=FRAME_HZ, tau=ADAPT_TAU_S):
    """Stimulus-specific-adaptation-style leaky-integrator habituation model:
    baseline(t) tracks a slowly-adapting expectation of the envelope level
    (a single-pole IIR low-pass -- the simplest model of neural response
    habituation to a sustained/repeated stimulus, cf. Ulanovsky et al. 2003).
    'undershoot' = how far the ACTUAL envelope falls below what the adapted
    baseline would predict (silence as a deviant event against an established
    rhythm); 'baseline_last' = how strongly a rhythm/level was established
    right before the pause (SSA predicts bigger deviance contrast when the
    standard was well-established)."""
    n = len(env)
    if n < int(fs * 0.5):
        return {'baseline_last': 0.0, 'undershoot_last': 0.0, 'residual_var': 0.0}
    alpha = float(np.exp(-1.0 / (fs * tau)))
    baseline = lfilter([1 - alpha], [1, -alpha], env)
    residual = env - baseline
    undershoot = np.maximum(0.0, -residual)
    tail = max(1, int(fs * 0.3))
    return {
        'baseline_last': float(baseline[-tail:].mean()),
        'undershoot_last': float(undershoot[-tail:].mean()),
        'residual_var': float(np.var(residual)),
    }


def spike_encode(env, threshold_frac=0.08):
    """Send-on-delta / asynchronous delta-modulation spike encoding, the
    standard scheme used in neuromorphic audio front-ends (silicon cochlea /
    AER sensors) and a simplified analog of ON/OFF retinal-ganglion-style
    event coding. A spike (+1 ON / -1 OFF) is emitted whenever the envelope
    moves more than `threshold_frac` of its own dynamic range away from the
    last reference level; the reference then resets to the crossing point.
    Deterministic, no training. Returns (spike_times_idx, spike_polarity)."""
    n = len(env)
    if n < 3:
        return np.array([], dtype=int), np.array([], dtype=int)
    rng = env.max() - env.min()
    if rng < 1e-9:
        return np.array([], dtype=int), np.array([], dtype=int)
    thresh = threshold_frac * rng
    ref = env[0]
    times, polarity = [], []
    for i in range(1, n):
        diff = env[i] - ref
        if diff >= thresh:
            times.append(i); polarity.append(1)
            ref = env[i]
        elif diff <= -thresh:
            times.append(i); polarity.append(-1)
            ref = env[i]
    return np.array(times, dtype=int), np.array(polarity, dtype=int)


def spike_timing_features(spike_times, n_total, fs=FRAME_HZ, tail_s=0.5):
    """Genuine timing-based (not rate-histogram) features from one band's
    spike train: time-since-last-spike at window end (a 'latency since last
    event' code), mean inter-spike-interval in the tail window, and spike
    count in the tail window (rate, kept as a simple complementary stat)."""
    tail_frames = int(fs * tail_s)
    if len(spike_times) == 0:
        return {'time_since_last': tail_s, 'mean_isi_tail': tail_s, 'count_tail': 0.0}
    time_since_last = float((n_total - 1 - spike_times[-1]) / fs)
    tail_spikes = spike_times[spike_times >= max(0, n_total - tail_frames)]
    if len(tail_spikes) >= 2:
        isis = np.diff(tail_spikes) / fs
        mean_isi = float(isis.mean())
    else:
        mean_isi = tail_s
    return {'time_since_last': time_since_last, 'mean_isi_tail': mean_isi,
            'count_tail': float(len(tail_spikes))}


def cross_band_coincidence(spike_time_lists, n_total, fs=FRAME_HZ, coincidence_ms=30, tail_s=0.5):
    """Jeffress-style coincidence detection: count timestamps (within a
    `coincidence_ms` window) where spikes occur in 2+ of the given bands'
    spike trains, in the final `tail_s` seconds -- a broadband-synchronized
    event (e.g. a genuine acoustic offset) vs. an asynchronous single-band
    event (e.g. a formant transition within ongoing speech)."""
    tail_frames = int(fs * tail_s)
    win = max(1, int(fs * coincidence_ms / 1000.0))
    cutoff = max(0, n_total - tail_frames)
    all_times = []
    for band_idx, times in enumerate(spike_time_lists):
        for t in times:
            if t >= cutoff:
                all_times.append((t, band_idx))
    if len(all_times) < 2:
        return 0.0
    all_times.sort()
    coincidences = 0
    for i in range(len(all_times)):
        t_i, b_i = all_times[i]
        for j in range(i + 1, len(all_times)):
            t_j, b_j = all_times[j]
            if t_j - t_i > win:
                break
            if b_j != b_i:
                coincidences += 1
                break
    return float(coincidences)


def linreg_slope(y, x=None):
    """OLS slope of y vs x (or index)."""
    n = len(y)
    if n < 2:
        return 0.0
    if x is None:
        x = np.arange(n, dtype=np.float64)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    if denom < 1e-9:
        return 0.0
    return float(np.sum(x * (y - y.mean())) / denom)


def longest_voiced_run(f0):
    """Length (in frames) of the last contiguous voiced run, and its mean before that."""
    voiced = f0 > 0
    if not voiced.any():
        return 0, []
    runs = []
    cur = 0
    for v in voiced:
        if v:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    last_run = runs[-1] if voiced[-1] else 0
    return last_run, runs


def ar1_predict_error(e, n_context=None):
    """(kept for backward compat, unused in v2 — see rolling_surprisal below)"""
    n = len(e)
    if n < 8:
        return 0.0
    split = max(4, int(n * 0.6))
    train = e[:split]
    test = e[split:]
    prev = train[:-1]
    nxt = train[1:]
    if len(prev) < 2 or np.std(prev) < 1e-6:
        return 0.0
    a, b = np.polyfit(prev, nxt, 1)
    preds = a * e[split - 1:-1] + b
    actual = e[split:]
    err = np.mean(np.abs(preds - actual))
    return float(err)


def rolling_surprisal(v, order=2, min_hist=6):
    """Causal, walk-forward one-step-ahead prediction error at every frame i,
    predicted from an AR(1)-style local-linear model fit on ONLY v[0:i]
    (refit every few steps for speed). Returns (per_frame_resid, mean_resid,
    late_mean, trend). trend<0 = surprisal SHRINKING toward the pause
    (trajectory settling / becoming predictable = plausible completion cue);
    trend>0 = growing (destabilizing = plausible continuation cue)."""
    n = len(v)
    if n < min_hist + order + 2:
        return np.array([]), 0.0, 0.0, 0.0

    global_std = np.std(v) + 1e-6
    resid = []
    refit_every = 3
    a, b, center = 1.0, 0.0, float(v[0])
    for i in range(min_hist, n):
        hist = v[:i]
        if (i - min_hist) % refit_every == 0:
            prev = hist[:-1] - center
            nxt = hist[1:] - center
            if len(prev) >= 3 and np.std(prev) > 1e-6:
                try:
                    a, b = np.polyfit(prev, nxt, 1)
                except np.linalg.LinAlgError:
                    a, b = 1.0, 0.0
        pred = a * (v[i - 1] - center) + b + center
        running_std = np.std(hist[-10:]) if len(hist) >= 10 else np.std(hist)
        denom = max(running_std, 0.05 * global_std, 1e-3)
        z = abs(v[i] - pred) / denom
        resid.append(min(z, 10.0))  # clip pathological outliers
    resid = np.array(resid)
    if len(resid) < 4:
        return resid, float(resid.mean()) if len(resid) else 0.0, 0.0, 0.0
    half = len(resid) // 2
    early_mean = float(resid[:half].mean())
    late_mean = float(resid[half:].mean())
    trend = late_mean - early_mean
    return resid, float(resid.mean()), late_mean, trend


def extract_features(x, sr, pause_start, prior_pause_durs=None, pause_index=0):
    seg = speech_before(x, sr, pause_start, window_s=WINDOW_S)
    feat = {}

    if len(seg) < sr // 10:
        # not enough context; return zeros but keep turn-context features real
        base = {k: 0.0 for k in FEATURE_NAMES}
        base['pause_index'] = float(pause_index)
        base['prior_pause_mean'] = float(np.mean(prior_pause_durs)) if prior_pause_durs else 0.0
        return base

    e = frame_energy_db(seg, sr)
    f0_raw = f0_contour(seg, sr, frame_ms=40, hop_ms=HOP_MS)
    f0_clean = fix_octave_jumps(f0_raw)
    f0_smooth = median_smooth(f0_clean, k=5)
    voiced = f0_smooth[f0_smooth > 0]

    # --- energy features ---
    feat['e_last_200ms'] = float(e[-20:].mean()) if len(e) >= 20 else float(e.mean())
    feat['e_slope_last_500ms'] = linreg_slope(e[-50:]) if len(e) >= 50 else linreg_slope(e)
    feat['e_slope_full'] = linreg_slope(e)
    feat['e_range'] = float(e.max() - e.min()) if len(e) else 0.0
    _, e_surp_mean, e_surp_late, e_surp_trend = rolling_surprisal(e)
    feat['e_surprisal_mean'] = e_surp_mean
    feat['e_surprisal_late'] = e_surp_late
    feat['e_surprisal_trend'] = e_surp_trend

    # --- pitch features ---
    feat['f0_last_3'] = float(voiced[-3:].mean()) if len(voiced) >= 3 else 0.0
    feat['f0_slope_voiced'] = linreg_slope(voiced[-10:]) if len(voiced) >= 4 else 0.0
    feat['voiced_frac'] = float((f0_smooth > 0).mean())
    feat['voiced_frac_last_500ms'] = float((f0_smooth[-12:] > 0).mean()) if len(f0_smooth) >= 12 else feat['voiced_frac']
    if len(voiced) >= 8:
        _, f0_surp_mean, f0_surp_late, f0_surp_trend = rolling_surprisal(voiced)
    else:
        f0_surp_mean = f0_surp_late = f0_surp_trend = 0.0
    feat['f0_surprisal_mean'] = f0_surp_mean
    feat['f0_surprisal_trend'] = f0_surp_trend

    # --- final lengthening ---
    last_run, all_runs = longest_voiced_run(f0_smooth)
    prior_runs = all_runs[:-1] if len(all_runs) > 1 else []
    mean_prior_run = np.mean(prior_runs) if prior_runs else (last_run if last_run else 1.0)
    feat['final_run_len'] = float(last_run) * HOP_MS / 1000.0
    feat['final_run_ratio'] = float(last_run / mean_prior_run) if mean_prior_run > 0 else 1.0

    # --- speaking rate proxy: energy-envelope peak count (rough syllable nuclei) ---
    if len(e) >= 5:
        peaks = 0
        thresh = np.percentile(e, 60)
        for i in range(1, len(e) - 1):
            if e[i] > e[i - 1] and e[i] > e[i + 1] and e[i] > thresh:
                peaks += 1
        feat['speak_rate_peaks_per_s'] = float(peaks / (len(seg) / sr))
    else:
        feat['speak_rate_peaks_per_s'] = 0.0

    # --- context available before this pause ---
    feat['pause_index'] = float(pause_index)
    feat['prior_pause_mean'] = float(np.mean(prior_pause_durs)) if prior_pause_durs else 0.0

    # --- oscillatory delta/theta envelope features (longer causal look-back) ---
    osc_seg = speech_before(x, sr, pause_start, window_s=OSC_WINDOW_S)
    if len(osc_seg) >= sr // 4:
        e_osc_db = frame_energy_db(osc_seg, sr)
        e_osc_linear = 10 ** (e_osc_db / 20.0)
        osc_feats = oscillatory_band_features(e_osc_linear)
    else:
        osc_feats = oscillatory_band_features(np.array([]))
    feat.update(osc_feats)

    # --- stimulus-specific-adaptation / habituation features, 3 rough bands ---
    if len(osc_seg) >= sr // 4:
        band_envs = {}
        for band_name, lo, hi in [('low', 80, 500), ('mid', 500, 2000), ('high', 2000, 4000)]:
            env = band_energy_envelope(osc_seg, sr, lo, hi)
            band_envs[band_name] = env
            af = adaptation_features(env)
            for k, v in af.items():
                feat[f'{band_name}_{k}'] = v

        # --- spike-timing features: deterministic send-on-delta encoding per band ---
        spike_lists = []
        for band_name in ['low', 'mid', 'high']:
            env = band_envs[band_name]
            s_times, _ = spike_encode(env)
            spike_lists.append(s_times)
            stf = spike_timing_features(s_times, len(env))
            for k, v in stf.items():
                feat[f'{band_name}_spk_{k}'] = v
        n_total = max((len(v) for v in band_envs.values()), default=0)
        feat['spk_coincidence'] = cross_band_coincidence(spike_lists, n_total)
    else:
        for band_name in ['low', 'mid', 'high']:
            for k in ['baseline_last', 'undershoot_last', 'residual_var']:
                feat[f'{band_name}_{k}'] = 0.0
            for k in ['time_since_last', 'mean_isi_tail', 'count_tail']:
                feat[f'{band_name}_spk_{k}'] = 0.0
        feat['spk_coincidence'] = 0.0

    return feat


FEATURE_NAMES = [
    'e_last_200ms', 'e_slope_last_500ms', 'e_slope_full', 'e_range',
    'e_surprisal_mean', 'e_surprisal_late', 'e_surprisal_trend',
    'f0_last_3', 'f0_slope_voiced', 'voiced_frac', 'voiced_frac_last_500ms',
    'f0_surprisal_mean', 'f0_surprisal_trend',
    'final_run_len', 'final_run_ratio', 'speak_rate_peaks_per_s',
    'pause_index', 'prior_pause_mean',
    'delta_amp_last', 'delta_amp_slope', 'delta_phase_sin', 'delta_phase_cos',
    'theta_amp_last', 'theta_amp_slope', 'theta_phase_sin', 'theta_phase_cos',
    'low_baseline_last', 'low_undershoot_last', 'low_residual_var',
    'mid_baseline_last', 'mid_undershoot_last', 'mid_residual_var',
    'high_baseline_last', 'high_undershoot_last', 'high_residual_var',
    'low_spk_time_since_last', 'low_spk_mean_isi_tail', 'low_spk_count_tail',
    'mid_spk_time_since_last', 'mid_spk_mean_isi_tail', 'mid_spk_count_tail',
    'high_spk_time_since_last', 'high_spk_mean_isi_tail', 'high_spk_count_tail',
    'spk_coincidence',
]


def featurize_dataset(data_dir):
    import csv
    rows = list(csv.DictReader(open(os.path.join(data_dir, 'labels.csv'))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    turn_prior = {}
    for r in rows:
        path = os.path.join(data_dir, r['audio_file'])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        tid = r['turn_id']
        prior_durs = turn_prior.get(tid, [])
        f = extract_features(x, sr, float(r['pause_start']), prior_pause_durs=prior_durs,
                              pause_index=int(r['pause_index']))
        X.append([f[name] for name in FEATURE_NAMES])
        y.append(1 if r['label'] == 'eot' else 0)
        groups.append(tid)
        keys.append((tid, r['pause_index']))
        # after processing this pause, its duration becomes known for FUTURE pauses in this turn
        dur = float(r['pause_end']) - float(r['pause_start'])
        turn_prior.setdefault(tid, []).append(dur)
    return np.array(X, dtype=np.float64), np.array(y), groups, keys
