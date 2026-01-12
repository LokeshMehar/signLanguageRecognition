import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.optim import AdamW
from data_utils.loader import SignVideoDataset
from data_utils.collator import batch_collator
from models.encoder import SignLangEncoder
from tqdm import tqdm
import os


# -- config --
TRAIN_CSV = "data/manifests/train_manifest.csv"
VAL_CSV   = "data/manifests/dev_manifest.csv"

BATCH      = 8
MAX_FRAMES = 180
START_EP   = 21       # resuming from checkpoint
END_EP     = 30
LR         = 2e-5     # slightly lower for fine-tuning phase
MASK_RATIO = 0.12

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)


# -- data loading --
tokenizer = T5Tokenizer.from_pretrained("t5-small")

train_data = SignVideoDataset(TRAIN_CSV, max_frames=MAX_FRAMES)
val_data   = SignVideoDataset(VAL_CSV,   max_frames=MAX_FRAMES)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH,
    shuffle=True,
    collate_fn=lambda b: batch_collator(b, tokenizer),
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH,
    shuffle=False,
    collate_fn=lambda b: batch_collator(b, tokenizer),
)


# -- load model + resume --
encoder = SignLangEncoder().to(DEVICE)
decoder = T5ForConditionalGeneration.from_pretrained("t5-small").to(DEVICE)

saved = torch.load(f"{CKPT_DIR}/epoch_20.pt", map_location=DEVICE)
encoder.load_state_dict(saved["encoder"])
decoder.load_state_dict(saved["t5"])
print(f"Resumed from epoch 20 checkpoint")

optimizer = AdamW(
    list(encoder.parameters()) + list(decoder.parameters()),
    lr=LR,
)


# -- training / validation loop --
def run_one_epoch(loader, is_training=True):
    total_loss = 0.0

    if is_training:
        encoder.train()
        decoder.train()
    else:
        encoder.eval()
        decoder.eval()

    for batch in tqdm(loader):
        lm = batch["landmarks"].to(DEVICE)
        mask = batch["padding_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        with torch.set_grad_enabled(is_training):
            encoded = encoder(
                lm, mask,
                mask_ratio=(MASK_RATIO if is_training else 0.0),
            )

            out = decoder(
                encoder_outputs=(encoded,),
                labels=labels,
            )

            loss = out.loss

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# -- main training loop --
for epoch in range(START_EP, END_EP + 1):
    print(f"\n--- Epoch {epoch}/{END_EP} ---")

    train_loss = run_one_epoch(train_loader, is_training=True)
    val_loss   = run_one_epoch(val_loader,   is_training=False)

    print(f"Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    torch.save(
        {
            "encoder": encoder.state_dict(),
            "t5": decoder.state_dict(),
            "epoch": epoch,
        },
        f"{CKPT_DIR}/epoch_{epoch}.pt",
    )

print("\nDone — fine-tuning complete (epochs 21-30).")
