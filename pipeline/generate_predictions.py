import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from tqdm import tqdm
import pandas as pd

from data_utils.loader import SignVideoDataset
from data_utils.collator import batch_collator
from models.encoder import SignLangEncoder


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -- setup --
tokenizer = T5Tokenizer.from_pretrained("t5-small")

test_data = SignVideoDataset("data/manifests/test_manifest.csv", max_frames=180)
test_loader = DataLoader(
    test_data,
    batch_size=8,
    shuffle=False,
    collate_fn=lambda b: batch_collator(b, tokenizer),
)

# load trained model
encoder = SignLangEncoder().to(DEVICE)
decoder = T5ForConditionalGeneration.from_pretrained("t5-small").to(DEVICE)

checkpoint = torch.load("checkpoints/epoch_30.pt", map_location=DEVICE)
encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["t5"])

encoder.eval()
decoder.eval()

# -- generate predictions --
results = []
sample_idx = 0

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Generating"):
        lm = batch["landmarks"].to(DEVICE)
        mask = batch["padding_mask"].to(DEVICE)

        encoded = encoder(lm, mask, mask_ratio=0.0)
        wrapped = BaseModelOutput(last_hidden_state=encoded)

        token_ids = decoder.generate(
            encoder_outputs=wrapped,
            max_length=48,
            num_beams=3,
            repetition_penalty=1.3,
            early_stopping=True,
        )

        predictions = tokenizer.batch_decode(token_ids, skip_special_tokens=True)

        for pred in predictions:
            results.append({
                "prediction": pred,
                "ground_truth": test_data.manifest.iloc[sample_idx]["translation"],
            })
            sample_idx += 1

# save to csv
output_file = "results_test_predictions.csv"
pd.DataFrame(results).to_csv(output_file, index=False)
print(f"Saved {len(results)} predictions -> {output_file}")
