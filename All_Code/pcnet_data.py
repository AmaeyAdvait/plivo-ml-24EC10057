import sys, os, csv
sys.path.insert(0, '/home/claude/eot/eot_handout/starter/starter')
sys.path.insert(0, '/home/claude/eot/work')
import numpy as np
import torch
from features import load_wav, frame_energy_db, HOP_MS
from features_ext import fix_octave_jumps, median_smooth

# fixed-scale normalization constants (NOT computed from any file's own
# statistics, so using them at inference on a truncated (audio up to
# pause_start) clip is exactly as causal as using them during pretraining
# on a full turn -- no per-file future information leaks into the scale).
E_MIN, E_MAX = -100.0, 0.0
F0_MIN, F0_MAX = 60.0, 400.0


def turn_to_frame_features(x, sr):
    """Full-turn (no windowing) frame-level feature sequence: (T,3) numpy
    array of [energy_norm, f0_norm, voiced_flag], plus frame center times
    (seconds) aligned to the energy frames (10ms hop for both)."""
    e = frame_energy_db(x, sr)  # 25ms frame / 10ms hop
    f0_raw = _f0_contour_full(x, sr)  # 40ms frame / 10ms hop
    f0_clean = fix_octave_jumps(f0_raw)
    f0_smooth = median_smooth(f0_clean, k=5)

    n = min(len(e), len(f0_smooth))
    e, f0_smooth = e[:n], f0_smooth[:n]

    e_norm = np.clip((e - E_MIN) / (E_MAX - E_MIN), 0.0, 1.0)
    voiced = f0_smooth > 0
    f0_norm = np.where(voiced, np.clip((f0_smooth - F0_MIN) / (F0_MAX - F0_MIN), 0.0, 1.0), 0.0)

    feats = np.stack([e_norm, f0_norm, voiced.astype(np.float32)], axis=1).astype(np.float32)
    frame_times = np.arange(n) * (HOP_MS / 1000.0) + 0.0125  # frame center, seconds
    return feats, frame_times


def _f0_contour_full(x, sr, frame_ms=40, hop_ms=HOP_MS):
    from features import frames, autocorr_f0
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    return np.array([autocorr_f0(f, sr) for f in fr], dtype=np.float32)


def load_all_turns(data_dir):
    """Returns dict turn_id -> (feats (T,3) tensor, frame_times np.array)."""
    audio_dir = os.path.join(data_dir, 'audio')
    out = {}
    for fname in sorted(os.listdir(audio_dir)):
        if not fname.endswith('.wav'):
            continue
        turn_id = fname[:-4]
        x, sr = load_wav(os.path.join(audio_dir, fname))
        feats, ftimes = turn_to_frame_features(x, sr)
        out[turn_id] = (torch.from_numpy(feats), ftimes)
    return out


def slice_causal(feats, frame_times, pause_start):
    """Frames with center time strictly before pause_start."""
    mask = frame_times < pause_start
    return feats[mask]
