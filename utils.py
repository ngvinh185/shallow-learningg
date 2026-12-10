import logging
import math
import os
import random

import torch

import config
from model import GPT


def get_logger(logs_dir=config.LOG_DIR):
    os.makedirs(logs_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(os.path.join(logs_dir, 'training.log'), encoding='utf-8'),
                  logging.StreamHandler()],
    )
    return logging.getLogger()


def get_lr(epoch, max_epoch=config.max_epoch):
    """Warmup tuyến tính base_epoch epoch đầu, sau đó giảm theo cosine về end_lr."""
    if epoch < config.base_epoch:
        return config.start_lr * (epoch + 1) / config.base_epoch
    if epoch < max_epoch:
        decay_ratio = (epoch - config.base_epoch) / (max_epoch - config.base_epoch)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return config.end_lr + coeff * (config.start_lr - config.end_lr)
    return config.end_lr


def set_seed(seed=config.SEED):
    random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, vocab, epoch, dev_loss, dev_accuracy):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'loss': dev_loss,
        'dev_accuracy': dev_accuracy,
        'vocab': vocab,
        'model_config': config.model_config(),
    }, path)


def _infer_config(state_dict):
    """Checkpoint cũ từ Colab không lưu config: suy ra từ kích thước trọng số.
    Riêng n_head không suy ra được nên lấy theo config.py."""
    cfg = config.model_config()
    cfg['n_embb'] = state_dict['transformer.wte.weight'].shape[1]
    cfg['block_size'] = state_dict['transformer.wpe.weight'].shape[0]
    cfg['num_class'] = state_dict['fc2.weight'].shape[0]
    cfg['n_layer'] = len({k.split('.')[2] for k in state_dict if k.startswith('transformer.h.')})
    return cfg


def load_checkpoint(path=config.CKPT_PATH, device=config.device):
    """Trả về (model ở chế độ eval, vocab, model_config, checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt['model_state_dict']
    cfg = ckpt.get('model_config') or _infer_config(state)
    model = GPT(len(ckpt['vocab']), **cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt['vocab'], cfg, ckpt
