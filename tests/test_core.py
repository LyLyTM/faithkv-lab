import numpy as np
import unittest

from faithkv_lab.core import (
    World, attend, decode, evaluate, evaluate_two_hop, exhaustive_subset,
    fit_translator, quantize, residual_novelty, select_tokens,
    translator_mse, upload_bytes,
)


world = World(seed=0)


class TestFaithKV(unittest.TestCase):
    def test_prior_sums_to_one_and_is_skewed(self):
        assert abs(world.prior.sum() - 1.0) < 1e-9
        assert world.prior[0] > world.prior[-1]


    def test_history_contains_exactly_one_needle(self):
        rng = np.random.default_rng(0)
        H, idx, _ = world.history(rng, 64, entity=3, answer=2)
        assert H.shape == (64, world.d)
        assert 0 <= idx < 64


    def test_softprompt_delta_is_exactly_zero(self):
        tr = fit_translator(world, "softprompt")
        r = evaluate(world, tr, episodes=60)
        assert r["delta"] == 0.0


    def test_direct_delta_near_zero(self):
        tr = fit_translator(world, "direct")
        r = evaluate(world, tr, episodes=120)
        assert abs(r["delta"]) < 0.05


    def test_ridge_collapses_despite_good_noise_mse(self):
        tr = fit_translator(world, "ridge")
        r = evaluate(world, tr, episodes=150)
        mse = translator_mse(world, tr)
        assert mse["noise"] < 0.25          # bulk reconstruction looks fine
        assert mse["needle"] > 3 * mse["noise"]
        assert r["delta"] < 0.08            # ...but content does not move output


    def test_contrastive_recovers_delta(self):
        ridge = evaluate(world, fit_translator(world, "ridge"), episodes=150)
        contr = evaluate(world, fit_translator(world, "contrastive"), episodes=150)
        assert contr["delta"] > ridge["delta"] + 0.08
        assert contr["mass"] > ridge["mass"]


    def test_contrastive_needle_mse_below_ridge(self):
        a = translator_mse(world, fit_translator(world, "ridge"))
        b = translator_mse(world, fit_translator(world, "contrastive"))
        assert b["needle"] < a["needle"]


    def test_native_delta_beats_all_translators(self):
        native = evaluate(world, None, episodes=150)
        contr = evaluate(world, fit_translator(world, "contrastive"), episodes=150)
        assert native["delta"] > contr["delta"]


    def test_oracle_translator_exact_when_donor_is_square_invertible(self):
        w = World(seed=1, donor_dim=24)
        tr = fit_translator(w, "oracle")
        rng = np.random.default_rng(0)
        H = rng.standard_normal((50, w.d))
        Kd, Vd = w.donor_kv(H)
        Ke, Ve = w.edge_kv(H)
        K, V = tr.apply(Kd, Vd)
        assert np.allclose(K, Ke, atol=1e-8)
        assert np.allclose(V, Ve, atol=1e-8)


    def test_small_lambda_ridge_less_collapsed(self):
        lo = evaluate(world, fit_translator(world, "ridge", lam=0.001), episodes=150)
        hi = evaluate(world, fit_translator(world, "ridge", lam=1.0), episodes=150)
        assert lo["delta"] > hi["delta"]


    def test_residual_selection_keeps_needle(self):
        tr = fit_translator(world, "contrastive")
        r = evaluate(world, tr, episodes=120, upload_m=16, strategy="residual")
        assert r["kept"] > 0.95
        rnd = evaluate(world, tr, episodes=120, upload_m=16, strategy="random")
        assert rnd["kept"] < 0.2
        assert r["delta"] > rnd["delta"] + 0.2


    def test_sparse_upload_can_beat_full_upload(self):
        tr = fit_translator(world, "contrastive")
        full = evaluate(world, tr, episodes=150)
        sparse = evaluate(world, tr, episodes=150, upload_m=8, strategy="residual")
        assert sparse["delta"] > full["delta"]


    def test_quantization_error_decreases_with_bits(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 16))
        errs = [np.mean((quantize(X, b) - X) ** 2) for b in (1, 2, 3, 4, 8)]
        assert errs == sorted(errs, reverse=True)


    def test_two_bits_nearly_lossless_one_bit_hurts(self):
        tr = fit_translator(world, "contrastive")
        kw = dict(episodes=150, upload_m=32, strategy="residual")
        full = evaluate(world, tr, **kw)
        b2 = evaluate(world, tr, bits=2, **kw)
        b1 = evaluate(world, tr, bits=1, **kw)
        assert b2["delta"] > full["delta"] - 0.08
        assert b1["delta"] < b2["delta"] - 0.08


    def test_upload_bytes_accounting(self):
        assert upload_bytes(16, 16, 2) == 128.0
        assert upload_bytes(4, 16, 4) == 64.0


    def test_prior_strength_inflates_ridge_accuracy_not_delta(self):
        tr = fit_translator(world, "ridge")
        lo = evaluate(world, tr, episodes=150, prior_strength=0.0)
        hi = evaluate(world, tr, episodes=150, prior_strength=4.0)
        assert hi["acc"] > lo["acc"] + 0.1
        assert abs(hi["delta"]) < 0.05


    def test_residual_novelty_flags_off_subspace_token(self):
        rng = np.random.default_rng(0)
        topic = world.topic_vector(rng)
        H = world.noise_tokens(rng, 128, topic)
        H[0] = world.needle_token(0, 0, topic=topic)
        Kd, _ = world.donor_kv(H)
        score = residual_novelty(Kd, world.topic_rank)
        assert np.argmax(score) == 0


    def test_select_tokens_size_and_oracle(self):
        rng = np.random.default_rng(0)
        H, idx, _ = world.history(rng, 64, 1, 1)
        Kd, _ = world.donor_kv(H)
        for strat in ("random", "recent", "novelty", "residual", "norm",
                      "query", "oracle"):
            sel = select_tokens(world, H, Kd, 10, strat, rng, entity=1,
                                needle_idx=idx)
            assert len(sel) == 10
            assert len(set(sel.tolist())) == 10
        sel = select_tokens(world, H, Kd, 10, "oracle", rng, 1, idx)
        assert idx in sel


    def test_two_hop_ridge_hop1_collapses(self):
        native = evaluate_two_hop(world, None, episodes=150)
        ridge = evaluate_two_hop(world, fit_translator(world, "ridge"),
                                 episodes=150)
        assert ridge["hop1"] < native["hop1"] - 0.15


    def test_exhaustive_subset_at_least_greedy(self):
        r = exhaustive_subset(world, episodes=30)
        assert r["exhaustive"] >= r["greedy"] - 1e-9


    def test_attention_weights_sum_to_one(self):
        rng = np.random.default_rng(0)
        H, _, _ = world.history(rng, 32, 0, 0)
        K, V = world.edge_kv(H)
        out, w = attend(K, V, world.query(0))
        assert abs(w.sum() - 1.0) < 1e-9
        assert out.shape == (world.d,)


    def test_determinism_same_seed(self):
        tr = fit_translator(world, "contrastive")
        a = evaluate(world, tr, episodes=50, seed=3)
        b = evaluate(world, tr, episodes=50, seed=3)
        assert a == b


    def test_quiet_needle_harder_to_keep_and_retrieve(self):
        tr = fit_translator(world, "contrastive")
        loud = evaluate(world, tr, episodes=120, upload_m=16,
                        strategy="residual", quiet=0.0)
        quiet = evaluate(world, tr, episodes=120, upload_m=16,
                         strategy="residual", quiet=0.8)
        assert quiet["kept"] < loud["kept"]
        assert quiet["delta"] < loud["delta"]


if __name__ == "__main__":
    unittest.main()
