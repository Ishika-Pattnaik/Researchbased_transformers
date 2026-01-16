import torch
import torch.nn.functional as F

from model import SentenceEncoder, tokenizer

# ---------------- DEVICE ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- SIMILARITY FUNCTION ----------------
def get_similarity(model, sentence1, sentence2):
    """
    Computes cosine similarity between two sentences
    using the custom Transformer sentence encoder.
    """
    model.eval()
    with torch.no_grad():
        enc1 = tokenizer(
            sentence1,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        enc2 = tokenizer(
            sentence2,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        ids1 = enc1["input_ids"].to(DEVICE)
        mask1 = enc1["attention_mask"].to(DEVICE)

        ids2 = enc2["input_ids"].to(DEVICE)
        mask2 = enc2["attention_mask"].to(DEVICE)

        emb1 = model(ids1, mask1)
        emb2 = model(ids2, mask2)

        return F.cosine_similarity(emb1, emb2).item()

# ---------------- MAIN ----------------
if __name__ == "__main__":
    print("=" * 70)
    print("CUSTOM TRANSFORMER — SEMANTIC SIMILARITY ENGINE")
    print("=" * 70)

    model = SentenceEncoder()
    model.load_state_dict(
        torch.load("custom_transformer_sentence_encoder.pt", map_location=DEVICE)
    )
    model.to(DEVICE)

    print("✓ Model loaded successfully\n")

    test_cases = [
        ("How can I be a good programmer?", "How can I be a good programmer?"),
        ("How can I be a good programmer?", "How do I bake a cake?"),
        ("The movie was fantastic.", "I really enjoyed the film."),
        ("The movie was fantastic.", "The weather is cold today."),
    ]

    for s1, s2 in test_cases:
        score = get_similarity(model, s1, s2)
        status = "✅ MATCH" if score > 0.7 else "❌ DIFFERENT"

        print(f"Q1: {s1}")
        print(f"Q2: {s2}")
        print(f"Similarity: {score:.4f} → {status}\n")

    print("=" * 70)
