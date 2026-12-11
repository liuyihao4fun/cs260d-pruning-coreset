"""Weight ablations: capped weights, and a Random subset with CRAIG cluster-size weights."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from src import finetune
from src.audit import experiment_identity, identity_key, run_key
from src.models import resnet18
from src.selection import SelectionContext, cap_weights, select
from src.selection.random_sel import select_random


def context(n_per_class=30, num_classes=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(num_classes).repeat_interleave(n_per_class)
    probs = torch.rand(len(y), num_classes, generator=g).softmax(1)
    feats = torch.randn(len(y), 8, generator=g)
    return SelectionContext(y=y, num_classes=num_classes, loss=torch.rand(len(y), generator=g),
                            probs=probs, feats=feats, generator=torch.Generator().manual_seed(seed))


class CapWeightsTests(unittest.TestCase):
    def test_cap_bounds_max_keeps_mean_and_order(self):
        w = torch.tensor([300., 50., 5., 1., 1., 1., 1., 1., 1., 1.])
        for cap in [1.5, 2., 5., 9.]:
            with self.subTest(cap=cap):
                out = cap_weights(w, cap)
                self.assertAlmostEqual(float(out.mean()), 1., places=5)
                self.assertLessEqual(float(out.max()), cap + 1e-5)
                # ranks are kept (ties may appear only among capped weights)
                self.assertTrue(torch.all(out[:-1] >= out[1:] - 1e-6))

    def test_cap_one_is_uniform_and_no_cap_only_normalises(self):
        w = torch.tensor([10., 2., 1., 1.])
        self.assertTrue(torch.equal(cap_weights(w, 1.), torch.ones(4)))
        self.assertTrue(torch.allclose(cap_weights(w, 0.), w * 4 / w.sum()))
        self.assertTrue(torch.allclose(cap_weights(w, 100.), w * 4 / w.sum()))

    def test_cap_below_one_is_rejected(self):
        with self.assertRaises(ValueError):
            cap_weights(torch.ones(3), 0.5)


class RandomClusterWeightTests(unittest.TestCase):
    def test_same_subset_as_random_with_cluster_size_weights(self):
        ctx_a, ctx_b = context(seed=3), context(seed=3)
        idx_r, w_r = select_random(ctx_a, .2)
        idx_cw, w_cw = select('random_cw', ctx_b, .2)
        self.assertTrue(torch.equal(idx_r, idx_cw))
        self.assertTrue(torch.equal(w_r, torch.ones(len(idx_r))))
        self.assertAlmostEqual(float(w_cw.mean()), 1., places=5)
        self.assertGreater(float(w_cw.max()), 1.)            # weights are not uniform

    def test_raw_weights_count_every_class_member(self):
        from src.selection.craig import select_random_cw
        ctx = context(n_per_class=40, seed=1)
        idx, gamma = select_random_cw(ctx, .25)
        for c in range(ctx.num_classes):
            mine = ctx.y[idx] == c
            # each class member is assigned to exactly one pick; empty clusters count 1
            self.assertGreaterEqual(float(gamma[mine].sum()), 40)
            self.assertLessEqual(float(gamma[mine].sum()), 40 + int(mine.sum()))
        self.assertTrue(torch.all(gamma >= 1))


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        ckpt = Path(self.tmp.name) / 'dense.pt'
        ckpt.write_bytes(b'checkpoint')
        self.a = argparse.Namespace(ckpt=str(ckpt), dataset='cifar10', sparsity=.3,
            method='craig', frac=.1, epochs=30, lr=.01, batch_size=128, wd=.0005,
            seed=0, reselect_every=0, no_weights=False, damage_alpha=1., limit_train=None,
            tag='', results='r.jsonl', data_root='./data')

    def test_weight_cap_changes_identity_and_missing_means_no_cap(self):
        missing = run_key(self.a)
        self.a.weight_cap = 0.0
        self.assertEqual(missing, run_key(self.a))
        self.a.weight_cap = 20.0
        self.assertNotEqual(missing, run_key(self.a))
        self.assertEqual(experiment_identity(self.a)['weight_cap'], 20.0)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patcher = mock.patch.object(finetune, 'get_device', return_value='cpu')
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(123)
        self.ckpt = self.root / 'dense.pt'
        torch.save({'state_dict': resnet18().state_dict(), 'dataset': 'cifar10'}, self.ckpt)
        self.data = (torch.randint(0, 256, (40, 3, 32, 32), dtype=torch.uint8),
                     torch.arange(10).repeat(4),
                     torch.randint(0, 256, (10, 3, 32, 32), dtype=torch.uint8), torch.arange(10))

    def run_one(self, method, *extra):
        a = finetune.build_parser().parse_args(['--ckpt', str(self.ckpt), '--epochs', '1',
            '--method', method, '--frac', '.5', '--batch_size', '8',
            '--results', str(self.root / f'{method}.jsonl'), *extra])
        return finetune.run(a, data=self.data, verbose=False)

    def test_capped_and_random_cw_runs_complete_and_log_skew(self):
        capped = self.run_one('craig', '--weight_cap', '1.5')
        stats = capped['sel_stats'][0]
        self.assertLessEqual(stats['w_max_over_mean'], 1.5)
        self.assertIn('w_ess_frac', stats)
        self.assertEqual(capped['identity']['weight_cap'], 1.5)
        rcw = self.run_one('random_cw')
        self.assertEqual(rcw['status'], 'completed')
        self.assertGreater(rcw['scoring_time'], 0.)          # needs the gradient proxy
        self.assertLessEqual(rcw['sel_stats'][0]['w_ess_frac'], 1.)


if __name__ == '__main__':
    unittest.main()
