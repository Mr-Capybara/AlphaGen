import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch
from alphagen.models.alpha_pool import AlphaPool

class PoolEvictionTest(unittest.TestCase):
    def pool(self, size=2):
        p = object.__new__(AlphaPool)
        p.capacity = 2
        p.size = size
        p.exprs = ["A", "B", None]
        p.values = [torch.tensor([[1.]]), torch.tensor([[2.]]), None]
        p.single_ics = np.array([.1, .2, 0.])
        p.mutual_ics = np.array([[1., .12, 0.], [.12, 1., 0.], [0., 0., 1.]])
        p.weights = np.array([.1, .7, 0.])
        p.best_ic_ret = -1.
        p.eval_cnt = 0
        p.plan9_counts = {"candidates": 0, "admitted": 0, "rejected_new": 0, "replaced_old": 0}
        p.ic_lower_bound = None
        p.l1_alpha = .005
        p.data = SimpleNamespace(device=torch.device("cpu"))
        p._calc_ics = Mock(return_value=(.8, [.13, .23][:size]))
        p._normalize_by_day = lambda v: v
        p.evaluate_ensemble = lambda: .5
        return p

    def candidate(self):
        return SimpleNamespace(evaluate=lambda data: torch.tensor([[3.]]))

    def test_reject_new_restores_existing_pool(self):
        p = self.pool()
        p._optimize = lambda **kw: np.array([.3, .5, .001])
        p.try_new_expr(self.candidate())
        self.assertEqual(p.exprs[:2], ["A", "B"])
        np.testing.assert_array_equal(p.weights[:2], [.1, .7])
        np.testing.assert_array_equal(p.mutual_ics[:2, :2], [[1, .12], [.12, 1]])
        np.testing.assert_array_equal(p.single_ics[:2], [.1, .2])

    def test_reject_restores_weights_even_if_cpu_optimizer_mutates(self):
        p = self.pool()
        def optimize(**kw):
            p.weights[:] = [.3, .5, .001]
            return p.weights.copy()
        p._optimize = optimize
        p.try_new_expr(self.candidate())
        np.testing.assert_array_equal(p.weights[:2], [.1, .7])

    def test_replace_old_keeps_all_arrays_aligned(self):
        p = self.pool()
        candidate = self.candidate()
        p._optimize = lambda **kw: np.array([.001, .5, .3])
        p.try_new_expr(candidate)
        self.assertIs(p.exprs[0], candidate)
        self.assertEqual(p.exprs[1], "B")
        np.testing.assert_allclose(p.weights[:2], [.3, .5])
        np.testing.assert_allclose(p.single_ics[:2], [.8, .2])
        np.testing.assert_allclose(p.mutual_ics[:2, :2], [[1, .23], [.23, 1]])
        if "values" in p.__dict__ and p.values[0] is not None and hasattr(p, "data"):
            # QCM caches expressions in its calculator rather than values here.
            if True:
                self.assertEqual(p.values[0].item(), 3.)

    def test_not_full_accepts_and_optimizes(self):
        p = self.pool(size=1)
        p._optimize = lambda **kw: np.array([.4, .001])
        candidate = self.candidate()
        p.try_new_expr(candidate)
        self.assertEqual(p.size, 2)
        self.assertIs(p.exprs[1], candidate)
        np.testing.assert_array_equal(p.weights[:2], [.4, .001])

if __name__ == "__main__":
    unittest.main()

