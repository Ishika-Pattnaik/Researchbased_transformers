import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm

from transformers import BertTokenizer
from e_transformer import Encoder

# ---------------- CONFIG ----------------
VOCAB_SIZE = 30522          # BERT tokenizer vocab size
D_MODEL = 512
N_LAYERS = 6
MAX_LEN = 128

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# ---------------- SENTENCE ENCODER ----------------
class SentenceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(
            vocab_size=VOCAB_SIZE,
            d_model=D_MODEL,
            N=N_LAYERS,
            max_len=MAX_LEN
        )

    def forward(self, input_ids, attention_mask):
        """
        input_ids: [B, L]
        attention_mask: [B, L]
        """

        # ---- MASK FIX  ----
        if attention_mask is not None:
            attn_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        else:
            attn_mask = None

        # Encoder output: [B, L, D]
        x = self.encoder(input_ids, attn_mask)

        # ---- MEAN POOLING ----
        mask = attention_mask.unsqueeze(-1)  # [B, L, 1]
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        # ---- NORMALIZATION ----
        return F.normalize(x, p=2, dim=1)  # [B, D]

# ---------------- DATASET ----------------
class QuoraDataset(Dataset):
    def __init__(self, hf_dataset):
        self.data = hf_dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        s1, s2 = item["sentence1"], item["sentence2"]
        label = 1.0 if item["label"] == 1 else -1.0

        enc1 = tokenizer(
            s1, padding="max_length", truncation=True,
            max_length=MAX_LEN, return_tensors="pt"
        )
        enc2 = tokenizer(
            s2, padding="max_length", truncation=True,
            max_length=MAX_LEN, return_tensors="pt"
        )

        return (
            (enc1["input_ids"].squeeze(0), enc1["attention_mask"].squeeze(0)),
            (enc2["input_ids"].squeeze(0), enc2["attention_mask"].squeeze(0)),
            torch.tensor(label, dtype=torch.float)
        )

# ---------------- TRAINING ----------------
def train_model(model, train_loader, epochs=5, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CosineEmbeddingLoss(margin=0.3)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for (ids1, mask1), (ids2, mask2), labels in tqdm(train_loader):
            ids1, mask1 = ids1.to(device), mask1.to(device)
            ids2, mask2 = ids2.to(device), mask2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            emb1 = model(ids1, mask1)
            emb2 = model(ids2, mask2)

            loss = loss_fn(emb1, emb2, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "custom_transformer_sentence_encoder.pt")
    print("✓ Model saved as custom_transformer_sentence_encoder.pt")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    print("Preparing dataset...")
    ds = load_dataset("sentence-transformers/quora-duplicates", split="train")

    pos = ds.filter(lambda x: x["label"] == 1).select(range(2000))
    neg = ds.filter(lambda x: x["label"] == 0).select(range(2000))
    ds = concatenate_datasets([pos, neg]).shuffle()

    loader = DataLoader(QuoraDataset(ds), batch_size=16, shuffle=True)

    model = SentenceEncoder()
    train_model(model, loader)
