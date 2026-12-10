"""Dự đoán cảm xúc cho câu bất kỳ.

    python infer.py "phòng sạch sẽ, nhân viên thân thiện"
    python infer.py            # nhập từng câu, gõ Enter trống để thoát
"""
import argparse

import torch

import config
from dataset import encode, normalize_input
from utils import load_checkpoint


class Predictor:
    def __init__(self, ckpt_path=config.CKPT_PATH, device=config.device):
        self.device = device
        self.model, self.vocab, self.cfg, self.ckpt = load_checkpoint(ckpt_path, device)

    @torch.no_grad()
    def predict(self, texts):
        """texts: str hoặc list[str]. Trả về list dict {text, label, confidence, probs}."""
        if isinstance(texts, str):
            texts = [texts]
        clean = [normalize_input(t) for t in texts]
        x = torch.tensor([encode(t, self.vocab, self.cfg['block_size']) for t in clean],
                         dtype=torch.long, device=self.device)
        probs = self.model(x).softmax(dim=-1).cpu()
        results = []
        for text, p in zip(texts, probs):
            i = int(p.argmax())
            results.append({'text': text, 'label': config.LABELS[i], 'confidence': float(p[i]),
                            'probs': {name: float(v) for name, v in zip(config.LABELS, p)}})
        return results

    def unknown_words(self, text):
        """Các từ không có trong vocab (bị coi là UNK) - hữu ích để giải thích dự đoán."""
        return [w for w in normalize_input(text).split() if w not in self.vocab]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('text', nargs='*', help='câu cần dự đoán')
    parser.add_argument('--ckpt', default=config.CKPT_PATH)
    args = parser.parse_args()

    predictor = Predictor(args.ckpt)
    show = lambda r: print(f"{r['label']:8s} ({r['confidence']:.2%})  {r['text']}")
    if args.text:
        show(predictor.predict(' '.join(args.text))[0])
        return
    while True:
        text = input('Nhập câu (Enter để thoát): ').strip()
        if not text:
            break
        show(predictor.predict(text)[0])


if __name__ == '__main__':
    main()
