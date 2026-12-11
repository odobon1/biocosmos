"""Train-batch text-token stats (reporting.batch-diagnostics.text-toks): models.text_tok_counts'
per-text counts under each tokenizer family, VLMWrapper._text_toks' batch reduction, and
text_toks.log's line."""
from types import SimpleNamespace

import open_clip
import torch

from models import VLMWrapper, text_tok_counts
from utils.log import PrintLog


def _hf_tokenizer(pad, eos, unk, context_length=8):
    """An open_clip.HFTokenizer's shape, as far as text_tok_counts reads it."""
    return SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=pad, eos_token_id=eos, unk_token_id=unk),
                           context_length=context_length)


def test_counts_clip(tmp_path):
    tokenizer = open_clip.SimpleTokenizer()
    toks = tokenizer(["a photo of a butterfly", "x", "word " * 100])
    n_toks, n_unk = text_tok_counts(tokenizer, toks)
    assert n_toks.tolist() == [7, 3, 77]  # SOT + words + EOT; the last truncated to the context length
    assert n_unk is None  # byte-level BPE: no UNK token

    # ... so the batch's dict and its log line carry no UNK fields
    text_toks = VLMWrapper._text_toks(SimpleNamespace(tokenizer=tokenizer, world_size=1), toks)
    assert text_toks == dict(min_toks=3, max_toks=77, max_len=77)
    diag = {"emb-logit-grads": False, "grad-norm-model": False, "delta-norm-model": False, "sim-targ-stats": False,
            "text-toks": True}
    _log_batch(tmp_path, diag, text_toks)
    assert (tmp_path / "batch" / "text_toks.log").read_text().splitlines()[1] == "batch 4:   min_toks=3/77 max_toks=77/77"


def test_counts_siglip():
    # SigLIP: pad id == EOS id (1), UNK 2 -- the text's own EOS is counted, the padding behind it not
    toks = torch.tensor([[262, 497, 1, 1, 1, 1, 1, 1],
                         [262, 2, 262, 2, 99, 1, 1, 1],
                         [5, 6, 7, 8, 9, 10, 11, 1]])
    n_toks, n_unk = text_tok_counts(_hf_tokenizer(pad=1, eos=1, unk=2), toks)
    assert n_toks.tolist() == [3, 6, 8]
    assert n_unk.tolist() == [0, 2, 0]


def test_counts_siglip2():
    # SigLIP 2: a pad id of its own (0), EOS 1, UNK 3
    toks = torch.tensor([[235297, 1, 0, 0, 0, 0, 0, 0],
                         [3, 3, 3, 576, 1, 0, 0, 0],
                         [5, 6, 7, 8, 9, 10, 11, 1]])
    n_toks, n_unk = text_tok_counts(_hf_tokenizer(pad=0, eos=1, unk=3), toks)
    assert n_toks.tolist() == [2, 5, 8]
    assert n_unk.tolist() == [0, 3, 0]


def test_batch_stats_and_log_line(tmp_path):
    toks = torch.tensor([[262, 497, 1, 1, 1, 1, 1, 1],
                         [262, 2, 262, 2, 99, 1, 1, 1],
                         [2, 6, 7, 8, 9, 10, 11, 1]])
    wrapper = SimpleNamespace(tokenizer=_hf_tokenizer(pad=1, eos=1, unk=2), world_size=1)
    stats = VLMWrapper._text_toks(wrapper, toks)
    assert stats == dict(min_toks=3, max_toks=8, max_len=8, n_unk_examps=2, batch_size=3, min_unk_toks=0, max_unk_toks=2)

    diag = {"emb-logit-grads": False, "grad-norm-model": False, "delta-norm-model": False, "sim-targ-stats": False,
            "text-toks": True}
    _log_batch(tmp_path / "on", diag, stats)
    assert (tmp_path / "on" / "batch" / "text_toks.log").read_text() == (
        "#" * 32 + " Epoch 1/2 " + "#" * 32 + "\n"
        "batch 4:   min_toks=3/8 max_toks=8/8 n_unk_examps=2/3 min_unk_toks=0 max_unk_toks=2\n"
    )
    # only the logs something writes to exist: the other diagnostics are off, and so are their logs
    assert sorted(p.name for p in (tmp_path / "on" / "batch").iterdir()) == ["general.log", "scale_bias.log", "text_toks.log"]

    _log_batch(tmp_path / "off", {**diag, "text-toks": False}, None)
    assert sorted(p.name for p in (tmp_path / "off" / "batch").iterdir()) == ["general.log", "scale_bias.log"]


def _log_batch(dpath_logs, diag, text_toks):
    """One epoch header + one batch line through a fresh set of logs."""
    PrintLog.create_logs(dpath_logs, False, diag, False)
    try:
        PrintLog.batch_logs_epoch_header(1, 1, 2)
        PrintLog.batch(4, 1e-4, 0.5, None, None, None, {"s": 10.0}, None, None, None, text_toks, diag)
    finally:
        PrintLog.close_logs()
        PrintLog.logging = False
        for name in ("general", "grad_norm", "scale_bias", "similarity", "kl", "text_toks"):
            setattr(PrintLog, f"log_batch_{name}", None)
