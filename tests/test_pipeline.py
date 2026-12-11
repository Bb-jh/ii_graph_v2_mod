"""Regression tests for paths the real-data smoke test can leave inactive."""
import unittest
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from recommender.train import validation_sample
from scripts._stage import config
from teacher.build import candidate_splits, edges, holm, matrix
from tokenizer.model import alignment

CONFIG = config(Path(__file__).resolve().parents[1] / "configs" / "industrial.yaml")


class TeacherTests(unittest.TestCase):
    def test_behavior_split_with_independent_item_validation(self):
        fit = np.arange(80)
        val = np.arange(80, 100)
        # Each user group independently co-purchases items within two disjoint classes.
        classes = np.r_[np.repeat([0, 1], 40), np.repeat([0, 1], 10)]
        interactions = [(user, int(item), 0) for user in range(12)
                        for item in np.flatnonzero(classes == user % 2)]
        u1 = matrix(interactions, range(6), len(classes))
        u2 = matrix(interactions, range(6, 12), len(classes))
        features = np.eye(2)[classes] * 4
        settings = dict(CONFIG["teacher"], max_clusters=2, lambdas=[0.0])
        with threadpool_limits(limits=1):
            candidates = candidate_splits(fit, val, u1, u2, features, settings,
                                          np.random.default_rng(42), edges(u1[:, fit]))
        holm(candidates)
        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(candidates[0]["p_holm"], settings["alpha"])
        self.assertGreater(candidates[0]["R"], 0)


class ValidationTests(unittest.TestCase):
    def test_validation_sample_is_fixed_and_excludes_cold_targets(self):
        rows = [(user, user % 5, user) for user in range(100)]
        sample = validation_sample(rows, {0}, 12, 42)
        self.assertEqual(sample, validation_sample(rows, {0}, 12, 42))
        self.assertEqual(len({u for u, _, _ in sample}), 12)
        self.assertTrue(all(item != 0 for _, item, _ in sample))

    def test_permutation_budget_supports_worst_case_holm_threshold(self):
        cfg = CONFIG["teacher"]
        max_candidates = cfg["max_clusters"] ** (cfg["depth"] - 1) * len(cfg["lambdas"])
        self.assertLessEqual(1 / (cfg["permutations"] + 1), cfg["alpha"] / max_candidates)


class AlignmentTests(unittest.TestCase):
    def test_residual_loss_has_finite_gradient_and_excludes_wrong_prefix(self):
        paths = torch.tensor([[0, 0, -1], [0, 0, -1], [0, 1, -1], [0, 1, -1], [0, 1, -1]])
        hard = torch.tensor([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]])
        torch.manual_seed(1)
        residuals = [torch.randn(5, 3, requires_grad=True) for _ in range(3)]
        loss, anchors = alignment(residuals, hard, paths, CONFIG["tokenizer"])
        self.assertEqual(anchors.tolist(), [0, 4, 0])
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(residuals[1].grad).all())
        self.assertTrue(torch.equal(residuals[1].grad[4], torch.zeros(3)))
        self.assertGreater(residuals[1].grad[:4].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
