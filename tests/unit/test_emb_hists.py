"""
python -m pytest tests/unit/test_emb_hists.py

The evals' per-dim embedding statistics: utils.eval._emb_hists (energy and variance) and the `emb` entry
EvaluationPipeline.loss_metrics builds from it (the learning curves' emb_energy.png / emb_var.png strips).
"""
from types import SimpleNamespace

import pytest
import torch

from utils.eval import EvaluationPipeline, _emb_hists


def test_emb_hists_average_each_dims_stat_over_the_embeddings_then_within_each_dim_group() -> None:
    # per dim over the embeddings, the mean of the elements squared (energy) and the population variance (var: over
    # B, not B - 1); per bin the mean over its group of consecutive dims -- the first dims in the first bin
    embs = torch.tensor([[1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                         [1.0, 2.0, 0.0, 0.0, 0.0, 4.0]])  # per-dim energies 1, 2, 0, 2, 0, 8; variances 0, 1, 0, 1, 0, 4

    assert _emb_hists(embs, 6) == {"energy": [1.0, 2.0, 0.0, 2.0, 0.0, 8.0], "var": [0.0, 1.0, 0.0, 1.0, 0.0, 4.0]}
    assert _emb_hists(embs, 3) == {"energy": [1.5, 1.0, 4.0], "var": [0.5, 0.5, 2.0]}
    assert _emb_hists(embs, 2) == {"energy": [1.0, pytest.approx(10.0 / 3.0)], "var": [pytest.approx(1.0 / 3.0), pytest.approx(5.0 / 3.0)]}
    # an eval's embeddings under mixed precision
    assert _emb_hists(embs.bfloat16(), 3) == {"energy": [1.5, 1.0, 4.0], "var": [0.5, 0.5, 2.0]}


def test_emb_hists_refuse_bins_that_do_not_divide_the_embedding_dim() -> None:
    with pytest.raises(AssertionError, match="hist-bins.emb"):
        _emb_hists(torch.ones(2, 6), 4)


def test_loss_metrics_reports_each_partitions_emb_stats_and_the_pooled_embeddings() -> None:
    # emb: per partition, the histograms of the image embeddings, of the paired text embeddings (one per image) and
    # of the class text embeddings (one per class), each over every embedding (no loss chunk needed: neither
    # partition has one here); as comb, over both partitions' embeddings pooled -- ID's 1 image against OOD's 3, so
    # not the mean of the two partitions' histograms, and the variance about the pooled mean: nonzero here for the
    # images and paired texts, where neither partition varies within itself; and the embedding dim the bins span
    pipe = EvaluationPipeline.__new__(EvaluationPipeline)  # bypass the split / dataloader setup
    pipe.partition_pipes = {partition: SimpleNamespace(chunked_loss=lambda modelw, inputs: (None, []))
                            for partition in ("id", "ood")}
    modelw = SimpleNamespace(model=SimpleNamespace(eval=lambda: None, train=lambda: None),
                             cfg=SimpleNamespace(reporting={"learning-curves": {"hist-bins": {"emb": 2}}}))
    loss_inputs = {
        # ID: 1 image, of the first of the partition's 2 classes
        "id": {"embs_img": torch.tensor([[1.0, 1.0, 0.0, 0.0]]), "embs_txt": torch.tensor([[0.0, 0.0, 2.0, 0.0]]),
               "embs_txt_class": torch.tensor([[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]])},
        # OOD: 3 images of one class, its 2 classes sharing a text embedding
        "ood": {"embs_img": torch.tensor([[0.0, 0.0, 1.0, 1.0]] * 3), "embs_txt": torch.tensor([[2.0, 0.0, 0.0, 0.0]] * 3),
                "embs_txt_class": torch.tensor([[2.0, 0.0, 0.0, 0.0]] * 2)},
    }

    emb = pipe.loss_metrics(modelw, loss_inputs)["emb"]

    still = [0.0, 0.0]  # every embedding the same
    assert emb == {
        "id": {"img": {"energy": [1.0, 0.0], "var": still}, "txt": {"energy": [0.0, 2.0], "var": still},
               "txt_class": {"energy": [0.0, 2.0], "var": [0.0, 1.0]}},
        "ood": {"img": {"energy": [0.0, 1.0], "var": still}, "txt": {"energy": [2.0, 0.0], "var": still},
                "txt_class": {"energy": [2.0, 0.0], "var": still}},
        # pooled, a dim holds its value in 1 of 4 images (ID's) or in 3 of 4 (OOD's): variance v^2 * 3 / 16 -- the
        # paired texts weighing a class in by its images, the class texts each class alike (2 ID, 2 OOD)
        "comb": {"img": {"energy": [0.25, 0.75], "var": [0.1875, 0.1875]},
                 "txt": {"energy": [1.5, 0.5], "var": [0.375, 0.375]},
                 "txt_class": {"energy": [1.0, 1.0], "var": [0.5, 0.75]}},
        "dim": 4,
    }
