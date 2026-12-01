"""Check the invariants that make this adapter safe for registered vocabularies."""
import numpy as np
import torch

from clip_retention.bundle import Bundle, decode, encode
from clip_retention.core import Adapter, Features, Settings, Vocabulary, protected_basis, train
from clip_retention.evaluation import audit, boundary_drift


def test_two_old_vocabularies_keep_all_hybrid_scores_when_both_adapters_learn():
    torch.set_num_threads(2)
    rng = np.random.default_rng(16)
    dims = 16
    state = Adapter(np.eye(dims) + .03 * rng.normal(size=(dims, dims)),
                    np.eye(dims) + .03 * rng.normal(size=(dims, dims)))
    one = Vocabulary("registered A", ("a", "b", "c"), rng.normal(size=(3, dims)))
    two = Vocabulary("registered B", ("x", "y"), rng.normal(size=(2, dims)))
    new = Vocabulary("target", ("one", "two", "three"), rng.normal(size=(3, dims)))
    features = Features(rng.normal(size=(24, dims)), rng.integers(0, 3, size=24))
    fitted, meta = train(state, new, features, method="protected", old_tasks=(one, two),
                         settings=Settings(epochs=2, batch_size=12))
    assert meta["protected_rank"] == 3
    assert meta["free_dimensions"] == 13
    assert not np.array_equal(fitted.vision, state.vision)
    assert not np.array_equal(fitted.text, state.text)
    for vocab in (one, two):
        assert boundary_drift(vocab, state, fitted) < 1e-10
        old = Features(rng.normal(size=(50, dims)), rng.integers(0, len(vocab.classes), size=50))
        result = audit(old, vocab, state, fitted)
        assert result["max_centered_logit_change"] < 1e-10
        assert all(changes == 0 for changes in result["changed_predictions"].values())
        assert result["signed_pp"] == 0


def test_exhausted_capacity_leaves_the_state_untouched():
    identity = Adapter.identity(2)
    vocab = Vocabulary("old", ("one", "two", "three"), np.array([[0., 0.], [1., 0.], [0., 1.]]))
    assert protected_basis((vocab,), identity).shape == (2, 2)
    data = Features(np.ones((3, 2)), np.arange(3))
    candidate, preview = train(identity, vocab, data, method="protected", old_tasks=(vocab,))
    assert candidate is identity
    assert preview["free_dimensions"] == 0


def test_bundle_roundtrip_preserves_float64_transform_and_vocab_order():
    identity = Adapter.identity(512)
    dict_one = Vocabulary("objects", ("table", "chair"), np.eye(512, dtype=np.float32)[:2])
    dict_two = Vocabulary("places", ("city", "garden"), np.eye(512, dtype=np.float32)[2:4])
    saved = decode(encode(Bundle(identity, (dict_one, dict_two), 20.0)))
    assert saved.state.vision.dtype == np.float64
    assert np.array_equal(saved.state.vision, identity.vision)
    assert [v.name for v in saved.vocabularies] == ["objects", "places"]
    assert np.array_equal(saved.vocabularies[1].text_features, dict_two.text_features)
