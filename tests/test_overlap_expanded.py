import numpy as np

from speaker_id.overlap import prefix_sha256
from speaker_id.overlap_expanded import measure_windows, model_input_sha256, rules_for, screen_arrays


def _noise(seed: int, scale: float = 0.2) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, scale, size=32000).astype(np.float32)


def test_gain_change_matches_by_correlation_and_not_by_hash():
    wave = _noise(0)
    gained = (wave * 0.35).astype(np.float32)
    windows = measure_windows(wave, gained)
    exact = model_input_sha256(wave) == model_input_sha256(gained)
    rules = rules_for(windows, exact_hash=exact)
    assert "short_lag" in rules
    assert "broad_offset" in rules
    assert exact is False
    assert abs(windows["short"]["fitted_gain"] - (1.0 / 0.35)) < 0.05


def test_short_shift_flags_and_a_larger_shift_uses_the_broad_window():
    wave = _noise(1)
    short = np.concatenate([np.zeros(160, dtype=np.float32), wave[:-160]])
    short_rules = rules_for(measure_windows(wave, short))
    assert "short_lag" in short_rules
    delayed = np.concatenate([np.zeros(6400, dtype=np.float32), wave[:-6400]])
    windows = measure_windows(wave, delayed)
    rules = rules_for(windows)
    assert "short_lag" not in rules
    assert "broad_offset" in rules
    assert abs(abs(windows["broad"]["lag_sec"]) - 0.4) < 0.02
    assert windows["broad"]["overlap_sec"] >= 1.0


def test_unrelated_signals_are_not_flagged():
    rules = rules_for(measure_windows(_noise(2), _noise(3)))
    assert rules == []


def test_model_input_hash_does_not_clip():
    wave = np.zeros(32, dtype=np.float32)
    wave[0] = 1.5
    assert model_input_sha256(wave) != prefix_sha256(wave)


def test_identical_inputs_match_without_a_file_size():
    wave = _noise(4, scale=0.1)
    digest = model_input_sha256(wave)
    flagged, counts = screen_arrays({}, {"a": wave, "b": wave.copy()}, {"a": digest, "b": digest})
    assert len(flagged) == 1
    assert bool(flagged.iloc[0]["exact_hash"]) is True
    assert counts["n_exact_pairs_within_loaded"] == 1
