import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SignVideoDataset(Dataset):
    """
    Loads pre-extracted pose landmarks and their corresponding
    sentence labels from a manifest CSV.

    Each sample returns:
        landmarks:    (max_frames, 225)  padded/truncated
        padding_mask: (max_frames,)      1=real, 0=padding
        text:         str                target sentence
    """

    def __init__(self, manifest_path, max_frames=180):
        self.manifest = pd.read_csv(manifest_path)
        self.max_frames = max_frames

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        row = self.manifest.iloc[index]

        # load the numpy feature file
        landmarks = np.load(row["feature_path"])  # (T, 225)
        T, D = landmarks.shape

        # truncate or pad to fixed length
        if T >= self.max_frames:
            landmarks = landmarks[:self.max_frames]
            mask = np.ones(self.max_frames, dtype=np.float32)
        else:
            pad_len = self.max_frames - T
            landmarks = np.concatenate(
                [landmarks, np.zeros((pad_len, D), dtype=np.float32)]
            )
            mask = np.concatenate(
                [np.ones(T, dtype=np.float32),
                 np.zeros(pad_len, dtype=np.float32)]
            )

        return {
            "landmarks": torch.from_numpy(landmarks).float(),
            "padding_mask": torch.from_numpy(mask).float(),
            "text": row["translation"],
        }
