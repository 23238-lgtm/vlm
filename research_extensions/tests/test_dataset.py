"""Dataset tests: episode-level splits, index alignment and transition pairing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vla_wm.data.dataset import EpisodeStore, TransitionDataset, VLADataset, expand_to_samples

LENGTHS = [4, 3, 5, 2, 6, 3]


def make_store(tmp_path) -> EpisodeStore:
    starts = np.concatenate([[0], np.cumsum(LENGTHS)[:-1]]).astype(np.int32)
    n = int(sum(LENGTHS))
    rng = np.random.default_rng(0)
    # encode the episode id inside every feature so alignment mistakes are detectable
    owner = np.repeat(np.arange(len(LENGTHS)), LENGTHS)
    images = np.zeros((n, 4, 4, 3), np.uint8)
    images[..., 0] = owner[:, None, None]
    proprio = np.zeros((n, 8), np.float32)
    proprio[:, 0] = owner
    actions = np.zeros((n, 4), np.float32)
    actions[:, 0] = owner
    world = rng.normal(size=(n, 13)).astype(np.float32)
    world_next = world + 1.0
    np.savez_compressed(
        tmp_path / "episodes.npz",
        images=images, proprio=proprio, actions=actions,
        world_state=world, world_state_next=world_next,
        starts=starts, lengths=np.array(LENGTHS, np.int32),
        success=np.ones(len(LENGTHS), bool),
        collisions=np.zeros(len(LENGTHS), np.int32),
        target_color=np.zeros(len(LENGTHS), np.int8),
        destination_color=np.ones(len(LENGTHS), np.int8),
    )
    meta = {
        "instructions": ["put the red cube in the green bin"],
        "episode_instructions": [f"episode {i} instruction" for i in range(len(LENGTHS))],
        "seed": 0,
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return EpisodeStore(tmp_path)


def test_store_shapes(tmp_path) -> None:
    store = make_store(tmp_path)
    assert store.n_episodes == len(LENGTHS)
    assert store.n_samples == sum(LENGTHS)


def test_splits_are_disjoint_and_complete(tmp_path) -> None:
    store = make_store(tmp_path)
    splits = store.split(val_frac=0.2, test_frac=0.2, seed=1)
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    assert set(train) | set(val) | set(test) == set(range(store.n_episodes))


def test_split_is_reproducible(tmp_path) -> None:
    store = make_store(tmp_path)
    a = store.split(seed=7)
    b = store.split(seed=7)
    for key in a:
        assert np.array_equal(a[key], b[key])


def test_sample_indices_stay_inside_their_episode(tmp_path) -> None:
    store = make_store(tmp_path)
    for ep in range(store.n_episodes):
        idx = store.sample_indices(np.array([ep]))
        assert len(idx) == LENGTHS[ep]
        assert store.proprio[idx, 0].min() == ep
        assert store.proprio[idx, 0].max() == ep


def test_transitions_never_cross_episode_boundaries(tmp_path) -> None:
    store = make_store(tmp_path)
    # recorded next-state is always exactly current + 1 (see fixture); a cross-episode
    # splice would break that invariant
    assert np.allclose(store.world_state_next - store.world_state, 1.0)


def test_expand_to_samples_aligns(tmp_path) -> None:
    store = make_store(tmp_path)
    per_episode = np.arange(store.n_episodes, dtype=np.float32)[:, None]
    ids = np.array([2, 0])
    expanded = expand_to_samples(per_episode, store, ids)
    assert expanded.shape == (LENGTHS[2] + LENGTHS[0], 1)
    expected = [2.0] * LENGTHS[2] + [0.0] * LENGTHS[0]
    assert np.allclose(expanded[:, 0], expected)


def test_dataset_item_shapes(tmp_path) -> None:
    store = make_store(tmp_path)
    ds = VLADataset(np.zeros((store.n_samples, 512), np.float32),
                    np.zeros((store.n_samples, 384), np.float32),
                    store.proprio, store.actions)
    item = ds[0]
    assert item["vision"].shape == (512,)
    assert item["text"].shape == (384,)
    assert item["action"].shape == (4,)


def test_transition_dataset_item(tmp_path) -> None:
    store = make_store(tmp_path)
    ds = TransitionDataset(store.world_state, store.actions, store.world_state_next)
    item = ds[3]
    assert item["state"].shape == (13,)
    assert item["next_state"].shape == (13,)


def test_missing_instruction_metadata_raises(tmp_path) -> None:
    store = make_store(tmp_path)
    (tmp_path / "meta.json").write_text(json.dumps({"instructions": []}), encoding="utf-8")
    store = EpisodeStore(tmp_path)
    with pytest.raises(RuntimeError, match="per-episode instruction"):
        _ = store.episode_instructions


def test_invalid_split_fractions(tmp_path) -> None:
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.split(val_frac=0.6, test_frac=0.6)
