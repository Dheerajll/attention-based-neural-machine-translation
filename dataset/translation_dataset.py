
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import Dataset
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "models"
    / "english_nepali_bpe.model"
)


class TranslationDataset(Dataset):

    def __init__(self, split="train"):

        self.dataset = load_dataset(
            "Titung/nepali-english-parallel"
        )[split]

        self.tokenizer = spm.SentencePieceProcessor(
            model_file=str(TOKENIZER_PATH)
        )

        self.bos_id = self.tokenizer.bos_id()
        self.eos_id = self.tokenizer.eos_id()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        english = sample["en"].strip()
        nepali = sample["ne"].strip()

        # Tokenize English source
        source_ids = self.tokenizer.encode(
            english,
            out_type=int
        )

        # Tokenize Nepali target
        target_ids = self.tokenizer.encode(
            nepali,
            out_type=int
        )

        # Encoder input
        source_ids = source_ids + [self.eos_id]

        # Decoder input
        decoder_input = [self.bos_id] + target_ids

        # Decoder expected output
        decoder_target = target_ids + [self.eos_id]

        return {
            "source": torch.tensor(
                source_ids, dtype=torch.long
            ),
            "decoder_input": torch.tensor(
                decoder_input, dtype=torch.long
            ),
            "decoder_target": torch.tensor(
                decoder_target, dtype=torch.long
            )
        }