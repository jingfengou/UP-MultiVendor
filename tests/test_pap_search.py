import unittest

import torch

from up.tasks.det.plugins.pap.search.codec import (
    THETA_DIMS,
    decode_theta,
    encode_parameters,
)
from up.tasks.det.plugins.pap.search.policy import TruncatedNormalPolicy


class TestPAPSearch(unittest.TestCase):
    def test_82_dim_round_trip(self):
        theta = [((index % 9) + 1) / 10 for index in range(THETA_DIMS)]
        decoded = decode_theta(theta)
        recovered = encode_parameters(decoded)
        torch.testing.assert_close(
            torch.tensor(recovered), torch.tensor(theta), atol=1e-6, rtol=1e-6
        )
        for curve in decoded["rpn_ctrl_points"] + decoded["roi_ctrl_points"]:
            self.assertEqual(curve[:2], [0.0, 0.0])
            self.assertEqual(curve[-2:], [1.0, 1.0])
            self.assertTrue(all(a <= b for a, b in zip(curve[0::2], curve[2::2])))
            self.assertTrue(all(a <= b for a, b in zip(curve[1::2], curve[3::2])))

    def test_policy_update(self):
        torch.manual_seed(7)
        policy = TruncatedNormalPolicy()
        samples = policy.sample(4)
        self.assertEqual(tuple(samples.shape), (4, THETA_DIMS))
        self.assertTrue(((samples >= 0) & (samples <= 1)).all())
        old_mean = policy.mean.detach().clone()
        policy.update(
            samples,
            [0.1, 0.3, 0.5, 0.9],
            policy.sigma,
            lr=0.01,
            clip_eps=0.1,
            steps=4,
        )
        self.assertFalse(torch.equal(policy.mean.detach(), old_mean))
