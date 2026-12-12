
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


from torch.nn.utils.rnn import pad_sequence



#this function is used to pad the batch samples  with uneven sequences
#we use the util function of torch pad_sequence for this
def collate_fn(batch):

    source_sequences = [
        sample["source"] for sample in batch
    ]

    decoder_inputs = [
        sample["decoder_input"] for sample in batch
    ]

    decoder_targets = [
        sample["decoder_target"] for sample in batch
    ]

    PAD_ID = 3

    #source lengths are used to prevent the encoer GRU/RNN/LSTM from treating the paddings as normal tokens and 
    #processing them creating unnecessary hidden state.
    source_lengths = torch.tensor(
    [len(seq) for seq in source_sequences],
    dtype=torch.long
)

    source_padded = pad_sequence(
        source_sequences,
        batch_first=True,
        padding_value=PAD_ID
    )

    decoder_input_padded = pad_sequence(
        decoder_inputs,
        batch_first=True,
        padding_value=PAD_ID
    )

    decoder_target_padded = pad_sequence(
        decoder_targets,
        batch_first=True,
        padding_value=PAD_ID
    )

    #this is padding mask which will prevent the attention layer from paying attention to the paddings
    #like normal tokens
    source_mask = source_padded != PAD_ID

    return {
        "source": source_padded,
        "source_lengths": source_lengths,
        "decoder_input": decoder_input_padded,
        "decoder_target": decoder_target_padded,
        "source_mask": source_mask
    }
