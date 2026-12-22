"""Small, deterministic mechanism checks. No data, checkpoints, or training."""

import unittest
from importlib.util import find_spec

from fedresp import head_kd as kd

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from fedresp import rbl


def example_cache():
    predictions = {"17": ([0.55, 0.45], 0), "23": ([0.9, 0.1], 0)}
    selected = {"17": 1}
    cache = kd.build_hard_targets(predictions, selected, client_id=3, refresh_round=180)
    cache["relabel_flag"] = selected
    return cache


class ProtocolTests(unittest.TestCase):
    def test_exactly_one_refresh_at_communication_round_181(self):
        schedule = dict(start=180, refresh_rounds=1)  # Zero-based round indices.
        actions = [kd.relabel_action(i, **schedule) for i in range(200)]
        self.assertEqual(actions, ["inactive"] * 180 + ["refresh"] + ["reuse"] * 19)
        for i in range(200):
            self.assertEqual(kd.refresh_required(i, **schedule), i == 180)
            self.assertEqual(kd.expected_refresh_round(i, **schedule), None if i < 180 else 180)

    def test_gate_uses_strict_global_training_count_threshold(self):
        self.assertEqual(kd.head_class_ids_from_counts([101, 100, 0, 250, 99]), [0, 3])
        self.assertEqual(kd.head_class_ids_from_counts([0, 100]), [])
        for bad in ([], [-1], [float("nan")], [float("inf")]):
            with self.subTest(counts=bad), self.assertRaises(ValueError):
                kd.head_class_ids_from_counts(bad)

    def test_hard_targets_preserve_mass_and_are_bound_to_client_and_round(self):
        cache = example_cache()
        kd.validate_hard_cache(cache, client_id=3, refresh_round=180, class_num=2)
        self.assertEqual(cache["source_class_histogram"], {"0": 2})
        self.assertEqual(cache["effective_class_counts"], {"0": 1, "1": 1})
        self.assertEqual(cache["hard_stats"]["total_target_mass"], 2)
        for client, refresh in ((2, 180), (3, 181)):
            with self.subTest(client=client, refresh=refresh), self.assertRaises(ValueError):
                kd.validate_hard_cache(cache, client_id=client, refresh_round=refresh, class_num=2)


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class DistillationTests(unittest.TestCase):
    def setUp(self):
        class Features(torch.nn.Module):
            def forward(self, images, *, latent_output):
                if not latent_output:
                    raise AssertionError("Teacher must return features")
                return images

        class Reverse(torch.nn.Module):
            def forward(self, features):
                return features.flip(1)

        self.teacher = Features().eval()
        self.head = torch.nn.Identity().eval()
        self.private = Reverse().eval()
        self.images = torch.tensor([[2., 1., -1.], [-2., 0., 1.]], dtype=torch.float64)
        self.labels = torch.tensor([0, 2])
        self.student = torch.zeros_like(self.images, requires_grad=True)

    def assert_masked_kl(self, result, teacher, student):
        loss, stats = result
        self.assertEqual(stats["head_count"], 1)
        self.assertTrue(stats["teacher_forward"])
        # Only row 0 qualifies, but the KL covers all three classes.
        p = (teacher[0] / 2).softmax(0)
        q = (student[0].detach() / 2).softmax(0)
        expected = 4 * (p * (p.log() - q.log())).sum()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        torch.testing.assert_close(self.student.grad[0], 2 * (q - p))
        torch.testing.assert_close(self.student.grad[1], torch.zeros_like(p))

    def test_relabeling_preserves_original_client_labels(self):
        original = torch.tensor([0, 0])
        targets, count = kd.batch_hard_targets(original, [23, 17], example_cache())
        self.assertEqual(count, 1)
        self.assertEqual(targets.tolist(), [0, 1])
        self.assertEqual(original.tolist(), [0, 0])

    def test_global_kd_uses_only_original_head_rows(self):
        result = kd.compute_head_kd(
            self.student, self.images, self.labels, teacher_model=self.teacher,
            teacher_head=self.head, head_class_ids=[0], temperature=2.0,
        )
        self.assert_masked_kl(result, self.images, self.student)

    def test_client_kd_sums_both_logits_before_softmax(self):
        local = torch.tensor([[0., 1., 2.], [1., 3., 2.]], dtype=torch.float64, requires_grad=True)
        result = kd.compute_client_kd(
            self.student, local, self.images, self.labels, teacher_model=self.teacher,
            teacher_aux=self.head, teacher_local=self.private, head_class_ids=[0], temperature=2.0,
        )
        self.assert_masked_kl(result, self.images + self.images.flip(1), self.student + local)
        torch.testing.assert_close(local.grad, self.student.grad)

    def test_no_eligible_rows_skip_both_teachers(self):
        for loss, stats in (
            kd.compute_head_kd(self.student, self.images, self.labels, head_class_ids=[1]),
            kd.compute_client_kd(self.student, self.student, self.images, self.labels, head_class_ids=[1]),
        ):
            self.assertFalse(stats["teacher_forward"])
            self.assertEqual(loss.item(), 0.0)
            self.assertTrue(loss.requires_grad)

    def test_teacher_must_be_in_eval_mode(self):
        with self.assertRaises(ValueError):
            kd.compute_head_kd(
                self.student, self.images, self.labels, teacher_model=self.teacher.train(),
                teacher_head=self.head, head_class_ids=[0],
            )


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class RotationTests(unittest.TestCase):
    def test_identity_and_nontrivial_rotation_preserve_classifier_geometry(self):
        base = torch.tensor([[1., 0., 2.], [0., 2., 1.]], dtype=torch.float64)
        bias = torch.tensor([1., -1.], dtype=torch.float64)
        head = rbl.RotatedFixedHead(base, bias)
        self.assertEqual(set(dict(head.named_parameters())), {"B"})
        torch.testing.assert_close(head.weight, base)
        with torch.no_grad():
            head.B[0, 1] = 0.35
        self.assertFalse(torch.allclose(head.weight, base))
        torch.testing.assert_close(head.weight @ head.weight.T, base @ base.T)
        torch.testing.assert_close(head.base_weight, base)
        torch.testing.assert_close(head.bias, bias)

    def test_server_averages_rotation_parameters_by_sample_count(self):
        base = torch.eye(2, dtype=torch.float64)
        first, second = rbl.RotatedFixedHead(base), rbl.RotatedFixedHead(base)
        with torch.no_grad():
            first.B[0, 1] = 0.2
            second.B[1, 0] = 0.4
        aggregate = rbl.aggregate_rotated_heads([first, second], [1, 3])
        expected = (first.B + 3 * second.B) / 4
        torch.testing.assert_close(aggregate.B, expected)
        torch.testing.assert_close(aggregate.weight, torch.matrix_exp(expected - expected.T))
        with self.assertRaises(ValueError):
            rbl.aggregate_rotated_heads([first, second], [0, 0])
