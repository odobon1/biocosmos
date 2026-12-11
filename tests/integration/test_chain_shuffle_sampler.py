import pytest

from utils.data import ChainShuffleDistributedSampler, EpochEncodingDistributedSampler, shuffle_seed


@pytest.mark.integration
def test_chain_shuffle_windows_tile_one_continuous_stream() -> None:
    n = 50
    examps_per_pass = 140  # not a multiple of n: windows open and close mid-permutation

    sampler = ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=1, rank=0)
    epoch0 = list(iter(sampler))
    sampler.set_epoch(1)
    epoch1 = list(iter(sampler))

    assert len(epoch0) == len(epoch1) == len(sampler) == examps_per_pass
    # the 10 examples of perm 2 chopped off by epoch 0's window lead epoch 1 instead of being dropped
    assert [idx // n for idx in epoch0[-40:]] == [2] * 40
    assert [idx // n for idx in epoch1[:10]] == [2] * 10
    stream = epoch0 + epoch1  # consecutive epochs tile the stream with nothing dropped between
    perms = []
    for b in range(len(stream) // n):
        block = stream[b * n:(b + 1) * n]
        assert all(idx // n == b for idx in block)  # stream-encoded offset
        assert sorted(idx % n for idx in block) == list(range(n))  # each aligned block covers the dataset once
        perms.append(tuple(idx % n for idx in block))
    assert len(set(perms)) == len(perms)  # permutations independently shuffled, not one shuffle repeated


@pytest.mark.integration
def test_chain_shuffle_ranks_partition_the_window() -> None:
    n = 10
    examps_per_pass = 40

    r0 = list(iter(ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=2, rank=0)))
    r1 = list(iter(ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=2, rank=1)))

    assert len(r0) == len(r1) == examps_per_pass // 2
    assert not set(r0) & set(r1)
    # together the ranks cover every (perm, item) pair of the window exactly once
    assert sorted(r0 + r1) == list(range(examps_per_pass))
    # ranks take strided (interleaved) halves of the stream window, so each global batch of
    # world_size sub-batches reassembles a contiguous window of the stream
    full = list(iter(ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=1, rank=0)))
    assert r0 == full[0::2]
    assert r1 == full[1::2]


@pytest.mark.integration
def test_chain_shuffle_wraps_whole_permutations_when_batches_exceed_them() -> None:
    # batch_size > len(dataset): windows span several permutations, and an epoch boundary can wrap
    # more than a permutation's worth of examples to the front of the next window
    n = 10
    examps_per_pass = 25

    sampler = ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=1, rank=0)
    epoch0 = list(iter(sampler))
    sampler.set_epoch(1)
    epoch1 = list(iter(sampler))

    assert sorted(epoch0 + epoch1) == list(range(50))  # perms 0-4 consumed exactly once, nothing dropped
    assert [idx // n for idx in epoch1] == [2] * 5 + [3] * 10 + [4] * 10  # perm 2 finishes before perm 3 starts


@pytest.mark.integration
def test_chain_shuffle_epochs_deterministic_and_disjoint() -> None:
    n = 50
    examps_per_pass = 100

    sampler = ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, num_replicas=1, rank=0)
    epoch0 = list(iter(sampler))
    epoch0_again = list(iter(sampler))
    sampler.set_epoch(1)
    epoch1 = list(iter(sampler))

    assert epoch0 == epoch0_again
    # disjoint stream windows: encoded indexes never repeat across epochs, so augmentation seeds don't either
    assert not set(epoch0) & set(epoch1)
    assert [idx % n for idx in epoch0] != [idx % n for idx in epoch1]


def test_seed_decides_the_stream():
    # a trial's seed decides its train batch order: the same seed cuts the same stream, another seed another one
    n, examps_per_pass = 10, 8
    stream = lambda seed: list(iter(ChainShuffleDistributedSampler(list(range(n)), examps_per_pass=examps_per_pass, seed=seed,
                                                                   num_replicas=1, rank=0)))
    assert stream(3) == stream(3)
    assert stream(3) != stream(4)


def test_seed_decides_the_epoch_shuffle():
    order = lambda seed: list(iter(EpochEncodingDistributedSampler(list(range(50)), num_replicas=1, rank=0, shuffle=True,
                                                                   seed=seed)))
    assert order(3) == order(3)
    assert order(3) != order(4)


def test_shuffle_seed_sets_consecutive_trial_seeds_apart():
    # a sampler seeds its shuffle number i with base + i, and trial seeds are consecutive: no shuffle of one trial is
    # a shuffle of another, at any step
    seeds_trial, n_shuffles = range(42, 52), 1000
    assert [shuffle_seed(seed) for seed in seeds_trial] == [shuffle_seed(seed) for seed in seeds_trial]
    seeds_shuffle = {shuffle_seed(seed) + i for seed in seeds_trial for i in range(n_shuffles)}
    assert len(seeds_shuffle) == len(seeds_trial) * n_shuffles
