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

#skip training sentecnces  with over 60 words
MAX_WORDS = 60


def is_short(sample):
    return (len(sample["en"].split()) <= MAX_WORDS
            and len(sample["ne"].split()) <= MAX_WORDS)

train_dataset.dataset = train_dataset.dataset.filter(is_short)

BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 2 # stop if val loss doesn't improve for 2 epochs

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


#NEW: mixed precision (only used on GPU)
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_tokens = 0

    for step , batch in enumerate(train_loader):

        source = batch["source"].to(device)
        decoder_input = batch["decoder_input"].to(device)
        decoder_target = batch["decoder_target"].to(device)
        source_mask = batch["source_mask"].to(device)

        source_lengths = batch["source_lengths"]

        #clearing gradients
        optimizer.zero_grad()

        #NEW: autocast does the forward pass in 16-bit where it is safe
        with torch.autocast(device.type, enabled=use_amp):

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
        scaler.scale(loss).backward()  #NEW: scale loss before backward

        #NEW: bring gradients back to normal size before clipping
        scaler.unscale_(optimizer)

        #gradient clipping to avoid  exploding gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        #updating model parameters
        scaler.step(optimizer)  #NEW
        scaler.update()         #NEW

        num_tokens = (decoder_target != PAD_ID).sum().item()

        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        #NEW: show progress so we know it is not stuck
        if step % 500 == 0:
            print(f"step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)


    average_loss = total_loss / total_tokens
    return average_loss

#NEW: same as training but without updating the model
def evaluate(model, val_loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in val_loader:

            source = batch["source"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            decoder_target = batch["decoder_target"].to(device)
            source_mask = batch["source_mask"].to(device)

            logits, attention_weights = model(
                source,
                batch["source_lengths"],
                source_mask,
                decoder_input
            )

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                decoder_target.reshape(-1))

            num_tokens = (decoder_target != PAD_ID).sum().item()

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens

#NEW: epoch loop with model saving and early stopping
best_val_loss = float("inf")
bad_epochs = 0
epoch_train_loss = []
epoch_val_loss = []
for epoch in range(EPOCHS):

    start_time = time.time()

    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device
    )
    val_loss = evaluate(model, val_loader, criterion, device)

    epoch_train_loss.append(train_loss)
    epoch_train_loss.append(val_loss)

    minutes = (time.time() - start_time) / 60

    print(f"Epoch {epoch + 1}: train loss {train_loss:.4f}, "
          f"val loss {val_loss:.4f}, time {minutes:.2f} minutes")

    if val_loss < best_val_loss:
        #model improved, so save it
        best_val_loss = val_loss
        bad_epochs = 0
        torch.save(model.state_dict(), "checkpoints/best_model.pt")
        print("Saved best model")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping")
            break