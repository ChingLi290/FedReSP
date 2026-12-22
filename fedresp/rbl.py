"""SSE-C rotation. The fixed 0.1 LR multiplier applies to the rotation only."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


ROTATION_LR_SCALE = 0.1
ROTATION_LR_POLICY = 'historical multiplier fixed before launch; not tuned on test metrics'


class RotatedFixedHead(nn.Module):
    """Logits = x (W0 exp(B-B.T)).T + b0, with only B trainable.

    W0 and b0 retain the exact parent dtype, values and scale.  Rotation is
    initialized to identity without drawing random numbers.  Orthogonality
    preserves the row Gram matrix and row norms up to numerical roundoff.
    """
    is_rbl_head = True

    def __init__(self, base_weight, bias=None):
        super().__init__()
        if not isinstance(base_weight, torch.Tensor) or base_weight.ndim != 2:
            raise ValueError('base_weight must be a two-dimensional tensor')
        if not base_weight.is_floating_point() or min(base_weight.shape) < 1:
            raise ValueError('base_weight must be nonempty and floating point')
        if not torch.isfinite(base_weight).all().item():
            raise ValueError('base_weight contains nonfinite values')
        self.out_features, self.in_features = tuple(base_weight.shape)
        self.num_classes, self.feat_dim = self.out_features, self.in_features
        if bias is not None:
            if not isinstance(bias, torch.Tensor) or bias.shape != (self.out_features,):
                raise ValueError('bias must match the number of output classes')
            if bias.dtype != base_weight.dtype or bias.device != base_weight.device:
                raise ValueError('bias dtype and device must match base_weight')
            if not torch.isfinite(bias).all().item():
                raise ValueError('bias contains nonfinite values')
        self.register_buffer('base_weight', base_weight.detach().clone())
        self.register_buffer('bias', None if bias is None else bias.detach().clone())
        self.B = nn.Parameter(base_weight.new_zeros((self.in_features, self.in_features)))

    @classmethod
    def from_linear(cls, linear):
        if not isinstance(linear, nn.Linear):
            raise TypeError('from_linear requires an ordinary torch.nn.Linear parent')
        result = cls(linear.weight, linear.bias)
        result.train(linear.training)
        return result

    def rotation(self):
        return torch.matrix_exp(self.B - self.B.transpose(0, 1))

    def current_weight(self):
        return self.base_weight @ self.rotation()

    @property
    def weight(self):
        """Read-only effective weight; callers must not modify weight.data."""
        return self.current_weight()

    def forward(self, features):
        return F.linear(features, self.current_weight(), self.bias)


def assert_fixed_components(head, expected_base_weight, expected_bias):
    """Reject a changed base/bias, including dtype/device changes or gradients."""
    if not isinstance(head, RotatedFixedHead):
        raise TypeError('Expected RotatedFixedHead')
    for name, actual, expected in (
        ('base_weight', head.base_weight, expected_base_weight),
        ('bias', head.bias, expected_bias),
    ):
        if actual is None or expected is None:
            if actual is not None or expected is not None:
                raise ValueError('Fixed component presence changed: ' + name)
            continue
        if (actual.dtype != expected.dtype or actual.device != expected.device
                or actual.shape != expected.shape or not torch.equal(actual, expected)):
            raise ValueError('Fixed component changed: ' + name)
        if actual.requires_grad or actual.grad is not None:
            raise ValueError('Fixed component acquired gradients: ' + name)
    if set(dict(head.named_parameters())) != {'B'}:
        raise ValueError('Only rotation B may be a head parameter')
    if (head.B.shape != (head.in_features, head.in_features)
            or head.B.dtype != head.base_weight.dtype or head.B.device != head.base_weight.device):
        raise ValueError('Rotation B must match the fixed feature space')
    return True


def backbone_rotation_param_groups(backbone, head, backbone_lr, rotation_lr_scale=ROTATION_LR_SCALE):
    """SGD groups for the existing backbone objective and the rotation B only."""
    backbone_lr, rotation_lr_scale = float(backbone_lr), float(rotation_lr_scale)
    if not math.isfinite(backbone_lr) or backbone_lr < 0:
        raise ValueError('Backbone learning rate must be finite and nonnegative')
    if not math.isfinite(rotation_lr_scale) or rotation_lr_scale < 0:
        raise ValueError('Rotation LR scale must be finite and nonnegative')
    if not isinstance(head, RotatedFixedHead) or not head.B.requires_grad:
        raise ValueError('Student head must have a trainable rotation B')
    assert_fixed_components(head, head.base_weight, head.bias)
    backbone_parameters = list(backbone.parameters())
    if any(parameter is head.B for parameter in backbone_parameters):
        raise ValueError('Backbone and rotation parameter groups overlap')
    return [
        {'params': backbone_parameters, 'lr': backbone_lr},
        {'params': [head.B], 'lr': backbone_lr * rotation_lr_scale},
    ]


def aggregate_rotated_heads(heads, sample_counts):
    """Sample-weighted average of B; base and bias must match for every client.

    Zero-weight clients are still identity-checked.  Their B does not affect
    the average.  Averaging rotations or effective classifier weights instead
    would not implement this parameter-space aggregation.
    """
    heads, sample_counts = list(heads), list(sample_counts)
    if not heads or len(heads) != len(sample_counts):
        raise ValueError('Heads and sample counts must be nonempty and aligned')
    counts = [float(value) for value in sample_counts]
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError('Sample counts must be finite and nonnegative')
    total = math.fsum(counts)
    if not math.isfinite(total) or total <= 0:
        raise ValueError('Total sample count must be finite and positive')
    first = heads[0]
    if not isinstance(first, RotatedFixedHead):
        raise TypeError('Expected RotatedFixedHead clients')
    for head in heads:
        assert_fixed_components(head, first.base_weight, first.bias)
        if (head.B.shape != first.B.shape or head.B.dtype != first.B.dtype
                or head.B.device != first.B.device or not torch.isfinite(head.B).all().item()):
            raise ValueError('Client rotation shape, dtype, device or finiteness differs')
    result = copy.deepcopy(first)
    with torch.no_grad():
        average = torch.zeros_like(first.B)
        for head, count in zip(heads, counts):
            if count:
                average.add_(head.B, alpha=count / total)
        result.B.copy_(average)
    result.B.grad = None
    assert_fixed_components(result, first.base_weight, first.bias)
    return result
