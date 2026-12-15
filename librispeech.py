from pathlib import Path
from typing import Literal

import soundfile
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchaudio.transforms import MelSpectrogram

from conformer_ctc import SYMBOLS, encode_text
from noise import WaveformNoise


DATA_ROOT = Path(__file__).resolve().parent / "data" / "LibriSpeech"
SAMPLE_RATE = 16_000

Purpose = Literal["train", "checkpoint_selection", "final_evaluation"]
_SPLITS: dict[Purpose, str] = {
    "train": "train-clean-360",
    "checkpoint_selection": "dev-clean",
    "final_evaluation": "test-clean",
}


class LogMelFeatures(MelSpectrogram):
    def __init__(self):
        super().__init__(
            sample_rate=SAMPLE_RATE,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=80,
            pad_mode="constant",
        )

    def forward(self, waveform: Tensor) -> Tensor:
        return super().forward(waveform).clamp_min(1e-10).log().transpose(0, 1)


class LibriSpeechDataset(Dataset[tuple[Tensor, str]]):
    """load speech on demand"""

    def __init__(self, split_dir: Path, noise: WaveformNoise | None = None):
        self.noise = noise
        self.epoch = 0
        self.recordings: list[tuple[Path, str]] = []
        for transcript_path in sorted(split_dir.glob("*/*/*.trans.txt")):
            with transcript_path.open(encoding="utf-8") as file:
                for line in file:
                    utterance_id, transcript = line.rstrip("\n").split(" ", 1)
                    audio_path = transcript_path.with_name(f"{utterance_id}.flac")
                    text = "".join(SYMBOLS[token] for token in encode_text(transcript))
                    self.recordings.append((audio_path, text))

        self.features = LogMelFeatures()

    def __len__(self) -> int:
        return len(self.recordings)

    def __getitem__(self, index: int) -> tuple[Tensor, str]:
        audio_path, transcript = self.recordings[index]
        waveform, _ = soundfile.read(audio_path, dtype="float32")
        audio = torch.from_numpy(waveform)
        if self.noise is not None:
            audio = self.noise.mix(audio, audio_path.stem, self.epoch)
        return self.features(audio), transcript


def collate_speech(samples: list[tuple[Tensor, str]]) -> tuple[Tensor, Tensor, tuple[str, ...]]:
    features, transcripts = zip(*samples)
    lengths = torch.tensor([feature.size(0) for feature in features], dtype=torch.long)
    return pad_sequence(features, batch_first=True), lengths, transcripts


def make_dataloader(
    purpose: Purpose,
    *,
    root: str | Path = DATA_ROOT,
    batch_size: int = 16,
    num_workers: int = 0,
    dataset: Dataset[tuple[Tensor, str]] | None = None,
) -> DataLoader[tuple[Tensor, Tensor, tuple[str, ...]]]:
    """batch and pad frames"""
    if dataset is None:
        dataset = LibriSpeechDataset(Path(root) / _SPLITS[purpose])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=purpose == "train",
        num_workers=num_workers,
        collate_fn=collate_speech,
    )
