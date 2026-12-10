import json
import random
import re
import unicodedata
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader

import config


def remove_accents(text):
    # "Phòng sạch sẽ, đáng yêu" -> "Phong sach se, dang yeu"
    text = text.replace('đ', 'd').replace('Đ', 'D')
    text = unicodedata.normalize('NFD', text)
    return ''.join(c for c in text if unicodedata.category(c) != 'Mn')


def normalize_input(text):
    """Đưa câu người dùng gõ về đúng định dạng của data: chữ thường, dấu câu tách rời.
    "Phòng đẹp, sạch sẽ!" -> "phòng đẹp , sạch sẽ !"  (chỉ dùng lúc suy luận)"""
    text = unicodedata.normalize('NFC', text.lower())
    text = re.sub(r'([,.;!?()"])', r' \1 ', text)
    return ' '.join(text.split())


def load_splits(path=config.DATA_PATH, seed=config.SEED):
    """Đọc data và chia 80/10/10 giống notebook (shuffle với seed cố định)."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    random.seed(seed)
    random.shuffle(data)
    n = len(data)
    val_idx, test_idx = int(n * 0.8), int(n * 0.9)
    return data[:val_idx], data[val_idx:test_idx], data[test_idx:]


def build_vocab(train_data, min_freq=config.MIN_FREQ):
    counter = Counter()
    for item in train_data:
        t = item['text']
        counter.update(t.split())
        no_acc = remove_accents(t)
        if no_acc != t:
            counter.update(no_acc.split())   # thêm cả dạng không dấu để câu augment không bị UNK
    words = [w for w, fre in counter.items() if fre > min_freq]
    vocab = {w: i for i, w in enumerate(words)}
    vocab['UNK'] = len(words)
    vocab['PAD'] = len(words) + 1
    return vocab


def encode(text, vocab, block_size=config.block_size):
    ids = [vocab.get(w, vocab['UNK']) for w in text.split()][:block_size]
    return ids + [vocab['PAD']] * (block_size - len(ids))


def decode(ids, vocab):
    idx2word = {i: w for w, i in vocab.items()}
    return ' '.join(idx2word[int(i)] for i in ids)


class TextDataset(Dataset):
    def __init__(self, items, vocab, block_size=config.block_size, aug_prob=0.0):
        self.texts = [x['text'] for x in items]
        self.labels = [x['label'] for x in items]
        self.vocab = vocab
        self.block_size = block_size
        self.aug_prob = aug_prob   # > 0 chỉ dùng cho tập train

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if self.aug_prob > 0 and random.random() < self.aug_prob:
            text = remove_accents(text)
        x = torch.tensor(encode(text, self.vocab, self.block_size), dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def get_dataloaders(path=config.DATA_PATH, vocab=None, batch_size=config.batch_size,
                    block_size=config.block_size):
    """Trả về (train_loader, dev_loader, test_loader, vocab).
    Truyền vocab (lấy từ checkpoint) khi đánh giá để token khớp với lúc train."""
    train_data, val_data, test_data = load_splits(path)
    if vocab is None:
        vocab = build_vocab(train_data)
    train = TextDataset(train_data, vocab, block_size, aug_prob=config.AUG_PROB)
    val = TextDataset(val_data, vocab, block_size)
    test = TextDataset(test_data, vocab, block_size)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True),
            DataLoader(val, batch_size=batch_size, shuffle=False),
            DataLoader(test, batch_size=batch_size, shuffle=False),
            vocab)
