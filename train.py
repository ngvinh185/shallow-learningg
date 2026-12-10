"""Huấn luyện mô hình. Lưu checkpoint có dev loss thấp nhất vào config.CKPT_PATH.

    python train.py
    python train.py --epochs 30 --data data/data1.json
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import config
from dataset import get_dataloaders
from model import GPT
from utils import count_params, get_logger, get_lr, save_checkpoint, set_seed


def run_epoch(model, loader, cri, optimizer=None):
    """Một lượt qua loader. Có optimizer thì train, không có thì đánh giá. Trả về (loss, acc)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(config.device), y.to(config.device)
            output = model(x)
            loss = cri(output, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            correct += (output.argmax(dim=1) == y).sum().item()
            total_loss += loss.item() * x.shape[0]
            total += x.shape[0]
    return total_loss / total, correct / total


def plot_history(history, path):
    epochs = range(1, len(history['train_loss']) + 1)
    best = history['dev_loss'].index(min(history['dev_loss'])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, title in ((axes[0], 'loss', 'Loss theo epoch'), (axes[1], 'acc', 'Accuracy theo epoch')):
        ax.plot(epochs, history[f'train_{key}'], label='Train')
        ax.plot(epochs, history[f'dev_{key}'], label='Dev')
        ax.axvline(best, color='gray', linestyle='--', label=f'Best dev loss (epoch {best})')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=config.DATA_PATH)
    parser.add_argument('--epochs', type=int, default=config.max_epoch)
    parser.add_argument('--ckpt', default=config.CKPT_PATH)
    args = parser.parse_args()

    set_seed()
    train_loader, dev_loader, _, vocab = get_dataloaders(args.data)
    model = GPT(len(vocab)).to(config.device)
    cri = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = model.config_optimizer(weight_decay=config.weight_decay, lr=config.start_lr)
    logger = get_logger()
    logger.info(f'device={config.device} | vocab={len(vocab)} | params={count_params(model):,}')

    history = {'train_loss': [], 'dev_loss': [], 'train_acc': [], 'dev_acc': []}
    best_dev_loss = float('inf')
    for epoch in range(args.epochs):
        start = time.time()
        lr = get_lr(epoch, args.epochs)
        for group in optimizer.param_groups:
            group['lr'] = lr

        train_loss, train_acc = run_epoch(model, train_loader, cri, optimizer)
        dev_loss, dev_acc = run_epoch(model, dev_loader, cri)
        for k, v in zip(history, (train_loss, dev_loss, train_acc, dev_acc)):
            history[k].append(v)

        msg = (f'Epoch {epoch + 1}/{args.epochs} | lr={lr:.2e} | Train Loss = {train_loss:.4f}, '
               f'Dev Loss = {dev_loss:.4f}, Train Accuracy = {train_acc:.4f}, Dev Accuracy = {dev_acc:.4f} '
               f'| {time.time() - start:.1f}s')
        if dev_loss < best_dev_loss:   # chỉ lưu khi dev loss thấp nhất từ trước tới giờ
            best_dev_loss = dev_loss
            save_checkpoint(args.ckpt, model, vocab, epoch + 1, dev_loss, dev_acc)
            msg += '  >> saved best'
        logger.info(msg)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(config.OUTPUT_DIR, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f)
    plot_history(history, os.path.join(config.OUTPUT_DIR, 'training_curves.png'))
    best = history['dev_loss'].index(best_dev_loss)
    logger.info(f'Best epoch {best + 1}: dev loss {best_dev_loss:.4f}, dev acc {history["dev_acc"][best]:.4f} -> {args.ckpt}')


if __name__ == '__main__':
    main()
