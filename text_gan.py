"""
GAN-based Synthetic Text Generator for Telemedicine
"""

import torch, torch.nn as nn
import random

class Generator(nn.Module):
    def __init__(self, vocab, emb=128):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), emb)
        self.rnn = nn.GRU(emb, emb, batch_first=True)
        self.fc = nn.Linear(emb, len(vocab))

    def forward(self, x):
        x = self.emb(x)
        o, _ = self.rnn(x)
        return self.fc(o)

class Discriminator(nn.Module):
    def __init__(self, vocab, emb=128):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), emb)
        self.rnn = nn.GRU(emb, emb, batch_first=True)
        self.fc = nn.Linear(emb, 1)

    def forward(self, x):
        x = self.emb(x)
        _, h = self.rnn(x)
        return torch.sigmoid(self.fc(h[-1]))

def build_vocab(texts, min_freq=1):
    from collections import Counter
    toks = [t for s in texts for t in str(s).split()]
    c = Counter(toks)
    vocab = {w: i+2 for i, (w, cnt) in enumerate(c.items()) if cnt >= min_freq}
    vocab["<pad>"] = 0
    vocab["<unk>"] = 1
    return vocab


def texts_to_tensor(texts, vocab, max_len=20):
    import torch
    ids = []
    for s in texts:
        toks = str(s).split()[:max_len]
        row = [vocab.get(t, vocab.get("<unk>")) for t in toks]
        if len(row) < max_len:
            row = row + [vocab["<pad>"]] * (max_len - len(row))
        ids.append(row)
    return torch.tensor(ids, dtype=torch.long)


def train_generator(texts, epochs=3, emb=64, max_len=20, lr=1e-3, device=None):
    """Train the Generator with teacher forcing on the provided texts and return trained model and vocab."""
    import torch
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    vocab = build_vocab(texts)
    gen = Generator(vocab=list(vocab.keys()), emb=emb).to(device)
    data = texts_to_tensor(texts, vocab, max_len=max_len)
    opt = torch.optim.Adam(gen.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=vocab["<pad>"])

    seq_in = data[:, :-1].to(device)
    seq_target = data[:, 1:].to(device)

    for ep in range(epochs):
        gen.train()
        opt.zero_grad()
        logits = gen(seq_in)
        # logits: (B, L, V)
        B, L, V = logits.shape
        loss = loss_fn(logits.reshape(B*L, V), seq_target.reshape(B*L))
        loss.backward()
        opt.step()

    return gen, vocab


def generate_synthetic(gen, vocab, num=10, max_len=15, device=None):
    """Generate synthetic texts from a trained generator model."""
    import torch
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    inv = {i: w for w, i in vocab.items()}
    gen.to(device).eval()
    results = []
    for _ in range(num):
        # start with a random token (not pad)
        cur = torch.tensor([[random.choice(list(vocab.values()))]], dtype=torch.long).to(device)
        out = []
        for _ in range(max_len):
            logits = gen(cur)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            idx = int(probs.argmax(dim=-1).cpu().numpy()[0])
            tok = inv.get(idx, "<unk>")
            if tok == "<pad>":
                break
            out.append(tok)
            cur = torch.cat([cur, torch.tensor([[idx]], dtype=torch.long).to(device)], dim=1)
        results.append(" ".join(out))
    return results


# Used in precompute_artifacts.py