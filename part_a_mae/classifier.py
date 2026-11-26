"""A.3 / A.4 - Frozen-MAE linear probe on 160 labelled EuroSAT images."""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "starter"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from eurosat import CLASS_NAMES, few_label_indices, load_eurosat_split  # noqa: E402
from model import MAE  # noqa: E402

CHECKPOINT = REPO_ROOT / "part_a_mae" / "mae.pt"
HEAD_CHECKPOINT = REPO_ROOT / "part_a_mae" / "mae_classifier.pt"
CONFUSION = REPO_ROOT / "results" / "mae_confusion.png"

EPOCHS = 200
LR = 1e-3
FEATURE_DIM = 192
NUM_CLASSES = 10


def extract_features(mae, images, batch_size=256, device="cpu"):
    """Mean-pool the 64 encoder tokens -> ``(N, 192)`` features."""
    mae.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size].to(device)
            chunks.append(mae.encode(batch).mean(dim=1).cpu())
    return torch.cat(chunks, dim=0)


def train_linear_head(features, labels, epochs=EPOCHS, lr=LR, device="cpu"):
    """Train ``nn.Linear(192, 10)`` on the frozen features, 200 full-batch steps."""
    head = nn.Linear(FEATURE_DIM, NUM_CLASSES).to(device)
    features = features.to(device)
    labels = labels.to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        head.train()
        optimizer.zero_grad()
        loss = criterion(head(features), labels)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"epoch {epoch:3d}/{epochs}  loss {loss.item():.6f}")

    return head


def evaluate(head, features, labels, device="cpu"):
    """Accuracy + 10x10 confusion matrix, with the most confused pairs printed."""
    head.eval()
    features = features.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        pred = head(features).argmax(dim=1)

    acc = (pred == labels).float().mean().item()
    conf = torch.bincount(
        NUM_CLASSES * labels + pred, minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    return acc, conf.cpu()


def plot_confusion(conf, path=CONFUSION):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(conf.numpy(), cmap="Blues")

    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("MAE linear probe (16 labels/class) - confusion matrix")
    fig.colorbar(im, ax=ax)

    fig.tight_layout()
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mae = MAE().to(device)
    mae.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    mae.requires_grad_(False)
    mae.eval()

    x_tr, y_tr = load_eurosat_split("train")
    x_te, y_te = load_eurosat_split("test")

    few = few_label_indices(y_tr)
    print(f"few-label training images: {len(few)}")

    train_features = extract_features(mae, x_tr[few], device=device)
    test_features = extract_features(mae, x_te, device=device)

    head = train_linear_head(train_features, y_tr[few], device=device)
    acc, conf = evaluate(head, test_features, y_te, device=device)

    print(f"\ntest accuracy: {acc * 100:.2f}%  (chance = {100 / NUM_CLASSES:.1f}%)")
    print(conf)

    off_diagonal = conf.clone()
    off_diagonal.fill_diagonal_(0)
    flat = off_diagonal.flatten().topk(5)
    print("\nmost confused pairs:")
    for value, index in zip(flat.values.tolist(), flat.indices.tolist()):
        if value == 0:
            continue
        true, predicted = divmod(index, NUM_CLASSES)
        print(f"  {CLASS_NAMES[true]:>22s} -> {CLASS_NAMES[predicted]:<22s} {value}")

    torch.save(head.state_dict(), HEAD_CHECKPOINT)
    print(f"saved {HEAD_CHECKPOINT}")
    plot_confusion(conf)


if __name__ == "__main__":
    main()
