import torch


def batch_collator(batch, tokenizer, max_target_len=64):
    """
    Collates a list of dataset samples into a proper batch.
    Stacks landmarks/masks and tokenizes the text targets.
    """

    landmarks = torch.stack([s["landmarks"] for s in batch])
    padding_mask = torch.stack([s["padding_mask"] for s in batch])
    sentences = [s["text"] for s in batch]

    # tokenize target sentences
    encoded = tokenizer(
        sentences,
        padding=True,
        truncation=True,
        max_length=max_target_len,
        return_tensors="pt",
    )

    # replace pad tokens with -100 so they get ignored in loss
    target_ids = encoded["input_ids"]
    target_ids[target_ids == tokenizer.pad_token_id] = -100

    return {
        "landmarks": landmarks,
        "padding_mask": padding_mask,
        "labels": target_ids,
        "decoder_attention_mask": encoded["attention_mask"],
    }
