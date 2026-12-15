from functools import lru_cache
from pathlib import Path
from random import Random

import soundfile
import torch
from torchaudio.functional import resample


SAMPLE_RATE = 16_000
TRAIN_NOISE_PROBABILITY = 0.5


@lru_cache(maxsize=16)
def read_noise(path: Path) -> torch.Tensor:
    audio, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    if sample_rate != SAMPLE_RATE:
        waveform = resample(waveform, sample_rate, SAMPLE_RATE)
    return waveform


class WaveformNoise:
    def __init__(
        self, root: Path, split: str, seed: int, *,
        snr_db: float | None = None, probability: float = TRAIN_NOISE_PROBABILITY,
    ):
        directory = root / ("train" if split == "dev" else split)
        self.paths = [
            path for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".ogg"}
        ]
        self.seed = seed
        self.snr_db = snr_db
        self.probability = probability

    def source(self, utterance_id: str, epoch: int = 0) -> Path:
        return Random(f"{self.seed}/{epoch}/{utterance_id}/file").choice(self.paths)

    def mix(self, waveform: torch.Tensor, utterance_id: str, epoch: int = 0) -> torch.Tensor:
        rng = Random(f"{self.seed}/{epoch}/{utterance_id}/mix")
        snr_db = self.snr_db
        if snr_db is None:
            if rng.random() >= self.probability:
                return waveform
            snr_db = rng.uniform(0.0, 20.0)

        path = self.source(utterance_id, epoch)
        noise = read_noise(path)
        count = waveform.numel()
        if noise.numel() < count:
            noise = noise.repeat((count + noise.numel() - 1) // noise.numel() + 1)
        start = rng.randrange(noise.numel() - count + 1)
        segment = noise[start:start + count]
        noise_rms = segment.square().mean().sqrt()
        if noise_rms == 0:
            peak = int(noise.abs().argmax())
            start = max(0, min(peak - count // 2, noise.numel() - count))
            segment = noise[start:start + count]
            noise_rms = segment.square().mean().sqrt().clamp_min(1e-10)
        speech_rms = waveform.square().mean().sqrt()
        return waveform + segment * (speech_rms / (noise_rms * 10 ** (snr_db / 20)))
