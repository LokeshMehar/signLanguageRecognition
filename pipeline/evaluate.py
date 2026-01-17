import pandas as pd
from jiwer import wer
import sacrebleu
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score


PREDICTIONS_CSV = "results_test_predictions.csv"


def split_words(text):
    """simple whitespace tokenizer"""
    return text.strip().split()


def run_evaluation():
    df = pd.read_csv(PREDICTIONS_CSV)

    preds = df["prediction"].astype(str).tolist()
    refs  = df["ground_truth"].astype(str).tolist()

    # -- BLEU --
    hyps_tokenized = [split_words(p) for p in preds]
    refs_tokenized = [[split_words(r)] for r in refs]
    bleu_score = corpus_bleu(refs_tokenized, hyps_tokenized) * 100

    # -- WER --
    wer_scores = [wer(r, p) for r, p in zip(refs, preds)]
    avg_wer = sum(wer_scores) / len(wer_scores)

    # -- exact match accuracy --
    exact_matches = sum(
        r.strip() == p.strip() for r, p in zip(refs, preds)
    )
    accuracy = exact_matches / len(preds)

    # -- METEOR --
    met_scores = [
        meteor_score([split_words(r)], split_words(p))
        for r, p in zip(refs, preds)
    ]
    avg_meteor = sum(met_scores) / len(met_scores)

    # -- chrF --
    chrf_score = sacrebleu.corpus_chrf(preds, [refs]).score

    # -- print everything --
    print("\n============ EVALUATION RESULTS ============")
    print(f"  Samples          : {len(df)}")
    print(f"  BLEU             : {bleu_score:.2f}")
    print(f"  chrF             : {chrf_score:.2f}")
    print(f"  WER              : {avg_wer:.3f}")
    print(f"  Exact Match      : {accuracy * 100:.2f}%")
    print(f"  METEOR           : {avg_meteor:.3f}")
    print("=============================================\n")


if __name__ == "__main__":
    run_evaluation()
