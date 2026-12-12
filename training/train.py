from torch.utils.data import DataLoader
import sentencepiece as spm
from dataset.translation_dataset import (
    TranslationDataset,
    collate_fn
)
from models.seq2seq import Seq2Seq
import torch
import torch.nn as nn
import time

train_dataset = TranslationDataset(split="train")
val_dataset = TranslationDataset(split="validation")


BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)



tokenizer = spm.SentencePieceProcessor(
    model_file="tokenizer/models/english_nepali_bpe.model"
)

vocab_size = tokenizer.get_piece_size()

model = Seq2Seq(
    vocab_size=vocab_size,
    embedding_dim=256,
    encoder_hidden_size=512,
    decoder_hidden_size=512,
    num_layers=2,
    attention_dim=512,
    padding_idx=3
)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

model = model.to(device)



PAD_ID = 3

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_tokens = 0

    for batch in train_loader:

        source = batch["source"].to(device)
        decoder_input = batch["decoder_input"].to(device)
        decoder_target = batch["decoder_target"].to(device)
        source_mask = batch["source_mask"].to(device)

        source_lengths = batch["source_lengths"]

        #clearing gradients
        optimizer.zero_grad()

        #forward pass
        logits, attention_weights = model(
            source,
            source_lengths,
            source_mask,
            decoder_input
        )

        #calculating loss
        loss = criterion(
        logits.reshape(-1, logits.size(-1)),
        decoder_target.reshape(-1))

        #initiating backpropagation
        loss.backward()

        #gradient clipping to avoid  exploding gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        #updating model parameters
        optimizer.step()

        num_tokens = (decoder_target != PAD_ID).sum().item()

        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens


    average_loss = total_loss / total_tokens
    return average_loss


start_time = time.time()

train_loss = train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device
)

end_time = time.time()

epoch_duration = end_time - start_time

print(f"Training Loss: {train_loss:.4f}")
print(f"Epoch Duration: {epoch_duration:.2f} seconds")
print(f"Epoch Duration: {epoch_duration / 60:.2f} minutes")