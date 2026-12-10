import numpy as np

from speaker_id.audio import active_rms, load_audio, probe_audio, resample_audio, rms
from speaker_id.audit import count_track_frames, inventory_tree
from speaker_id.noise import measure_snr_db, mix_at_snr
from tests.support import write_wav


def test_resample_and_probe_round_trip(tmp_path):
    sample_rate = 8000
    time = np.arange(sample_rate) / sample_rate
    waveform = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    path = tmp_path / "s1" / "video" / "00001.wav"
    write_wav(path, waveform, sample_rate)
    probed = probe_audio(path)
    assert probed["audio_status"] == "present"
    assert probed["sample_rate"] == 8000
    loaded = load_audio(path, 16000)
    assert abs(len(loaded) - 16000) <= 2
    direct = resample_audio(waveform, 8000, 16000)
    assert abs(len(direct) - 16000) <= 2


def test_track_inventory_uses_frame_rate(tmp_path):
    metadata = tmp_path / "txt" / "s1" / "video"
    metadata.mkdir(parents=True)
    lines = ["Identity : s1\n", "FRAME X Y W H\n"]
    lines.extend(f"{index:06d} 1 1 1 1\n" for index in range(50))
    track = metadata / "00001.txt"
    track.write_text("".join(lines), encoding="utf-8")
    assert count_track_frames(track) == 50
    audio = tmp_path / "wav" / "s1" / "video" / "00001.wav"
    write_wav(audio, np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32), 16000)
    frame = inventory_tree(tmp_path / "txt", tmp_path / "wav", 25)
    row = frame.iloc[0]
    assert row["utterance_id"] == "s1/video/00001"
    assert row["duration_meta_sec"] == 2.0
    assert row["audio_status"] == "present"
    assert row["sha256"]


def test_snr_uses_active_speech_level_not_file_rms():
    sample_rate = 16000
    time = np.arange(sample_rate) / sample_rate
    sine = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    speech = np.concatenate([np.zeros(sample_rate, dtype=np.float32), sine])
    assert active_rms(speech, sample_rate) > rms(speech) * 1.3
    noise = np.random.default_rng(0).normal(0.0, 1.0, size=speech.size * 3).astype(np.float32)
    mixture = mix_at_snr(speech, noise, 10.0, np.random.default_rng(1), sample_rate)
    measured = measure_snr_db(speech, mixture, sample_rate)
    assert abs(measured - 10.0) < 0.5
