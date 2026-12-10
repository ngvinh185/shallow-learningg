"""Đánh giá checkpoint trên tập dev và test: accuracy, classification report,
confusion matrix (ảnh) và danh sách câu đoán sai / thiếu tự tin (CSV).

    python evaluate.py
    python evaluate.py --ckpt checkpoints/best.pth --alpha 0.9
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

import config
from dataset import get_dataloaders
from utils import load_checkpoint


@torch.no_grad()
def predict_loader(model, loader):
    y_true, y_pred, probs = [], [], []
    for x, y in loader:
        p = model(x.to(config.device)).softmax(dim=-1).cpu()
        y_true += y.tolist()
        y_pred += p.argmax(dim=1).tolist()
        probs += p.max(dim=1).values.tolist()
    return y_true, y_pred, probs


def plot_confusion_matrix(y_true, y_pred, name, path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=config.LABELS, yticklabels=config.LABELS, ax=axes[0])
    axes[0].set_title(f'Confusion Matrix ({name})')
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', xticklabels=config.LABELS, yticklabels=config.LABELS, ax=axes[1])
    axes[1].set_title(f'Normalized ({name})')
    for ax in axes:
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=config.DATA_PATH)
    parser.add_argument('--ckpt', default=config.CKPT_PATH)
    parser.add_argument('--alpha', type=float, default=0.9, help='ngưỡng xác suất để ghi câu thiếu tự tin')
    args = parser.parse_args()

    model, vocab, cfg, ckpt = load_checkpoint(args.ckpt)
    # Dùng vocab và block_size của checkpoint để token khớp với lúc train
    _, dev_loader, test_loader, _ = get_dataloaders(args.data, vocab=vocab, block_size=cfg['block_size'])
    print(f'Checkpoint epoch {ckpt.get("epoch")} | dev loss {ckpt.get("loss", float("nan")):.4f}')
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    for name, loader in (('Dev', dev_loader), ('Test', test_loader)):
        y_true, y_pred, probs = predict_loader(model, loader)
        acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        print(f'\n===== {name}: accuracy = {acc:.4f} ({len(y_true)} câu) =====')
        print(classification_report(y_true, y_pred, target_names=config.LABELS, digits=4))
        plot_confusion_matrix(y_true, y_pred, name, os.path.join(config.OUTPUT_DIR, f'confusion_matrix_{name.lower()}.png'))

        if name == 'Test':   # câu đoán sai hoặc xác suất < alpha
            texts = loader.dataset.texts
            rows = [(texts[i], config.LABELS[t], config.LABELS[p], f'{pr:.4f}', 'ĐÚNG' if t == p else 'SAI')
                    for i, (t, p, pr) in enumerate(zip(y_true, y_pred, probs)) if t != p or pr < args.alpha]
            path = os.path.join(config.OUTPUT_DIR, 'test_errors.csv')
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(['text', 'true', 'predict', 'probability', 'result'])
                w.writerows(rows)
            n_wrong = sum(r[4] == 'SAI' for r in rows)
            print(f'{n_wrong} câu sai, {len(rows) - n_wrong} câu đúng nhưng xác suất < {args.alpha} -> {path}')


if __name__ == '__main__':
    main()
