"""Sequence-to-sequence ASL translation and checkpoint inference."""

import sentencepiece as spm
import torch
from torch import nn

from sentence_features import FEATURE_DIM, MAX_FRAMES, SCHEMA


PAD, BOS, EOS = 0, 1, 2
MAX_TOKENS = 100


class SentenceTranslator(nn.Module):
    def __init__(self, vocabulary, width=192):
        super().__init__()
        self.input = nn.Linear(FEATURE_DIM, width)
        self.encoder = nn.GRU(width, width // 2, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=.15)
        self.position = nn.Embedding(MAX_TOKENS, width)
        self.tokens = nn.Embedding(vocabulary, width, padding_idx=PAD)
        block = nn.TransformerDecoderLayer(width, 4, dim_feedforward=4 * width,
                                           dropout=.15, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(block, 2, norm=nn.LayerNorm(width))
        self.output = nn.Linear(width, vocabulary)

    def encode(self, frames, lengths):
        # Decimate after the recurrent layer to keep decoder attention lightweight.
        packed = nn.utils.rnn.pack_padded_sequence(
            self.input(frames), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        memory, _ = self.encoder(packed)
        decoded, _ = nn.utils.rnn.pad_packed_sequence(memory, batch_first=True)
        steps = torch.arange(0, decoded.shape[1], 2, device=frames.device)
        return decoded[:, ::2], steps[None, :] >= lengths[:, None]

    def decode(self, target, memory, memory_mask):
        positions = torch.arange(target.shape[1], device=target.device)
        causal = positions[None, :] > positions[:, None]
        hidden = self.decoder(self.tokens(target) + self.position(positions), memory,
                              tgt_mask=causal, tgt_key_padding_mask=target.eq(PAD),
                              memory_key_padding_mask=memory_mask)
        return self.output(hidden)

    def forward(self, frames, lengths, target):
        return self.decode(target, *self.encode(frames, lengths))

    @torch.inference_mode()
    def translate(self, frames, lengths, tokenizer, limit=64):
        memory, mask = self.encode(frames, lengths)
        result = torch.full((len(frames), 1), BOS, device=frames.device, dtype=torch.long)
        finished = torch.zeros(len(frames), device=frames.device, dtype=torch.bool)
        for step in range(min(limit, MAX_TOKENS - 1)):
            scores = self.decode(result, memory, mask)[:, -1]
            scores[:, [PAD, BOS]] = -torch.inf
            if step == 0:
                scores[:, EOS] = -torch.inf
            token = scores.argmax(dim=-1)
            token = torch.where(finished, EOS, token)
            result = torch.cat((result, token[:, None]), dim=1)
            finished |= token.eq(EOS)
            if finished.all():
                break
        output = []
        for row in result[:, 1:].cpu().tolist():
            if EOS in row:
                output.append(tokenizer.decode(row[:row.index(EOS)]).strip())
            else:
                output.append("")
        return output


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["schema"] != SCHEMA:
        raise ValueError("Sentence checkpoint uses another landmark schema")
    tokenizer = spm.SentencePieceProcessor(model_proto=checkpoint["tokenizer"])
    model = SentenceTranslator(tokenizer.vocab_size(), checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), tokenizer


def translate_clip(model, tokenizer, frames):
    values = torch.from_numpy(frames).unsqueeze(0).float()
    device = next(model.parameters()).device
    lengths = torch.tensor([len(frames)], device=device)
    return model.translate(values.to(device), lengths, tokenizer,
                           limit=min(80, max(16, len(frames))))[0]
