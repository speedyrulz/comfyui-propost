import torch

# Torch port of Pillow's Lanczos resampling (Resample.c / precompute_coeffs), so
# that moving the film grain pipeline onto the GPU doesn't change the look of the
# grain. Weights are built as a dense (out, in) matrix and applied with a matmul,
# which is exactly what a GPU is good at.

_SUPPORT = 3.0


def _lanczos_weights(in_size, out_size, device, dtype):
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = _SUPPORT * filterscale

    # float64 for the coefficient maths, like Pillow, then cast down once.
    idx = torch.arange(out_size, device=device, dtype=torch.float64)
    center = (idx + 0.5) * scale

    x = torch.arange(in_size, device=device, dtype=torch.float64)
    t = (x.unsqueeze(0) - center.unsqueeze(1) + 0.5) / filterscale

    weights = torch.sinc(t) * torch.sinc(t / _SUPPORT)
    weights = torch.where(t.abs() < _SUPPORT, weights, torch.zeros_like(weights))

    total = weights.sum(dim=1, keepdim=True)
    weights = torch.where(total != 0, weights / total, weights)

    return weights.to(dtype)


def _quantise(image):
    return torch.floor(image + 0.5).clamp_(0, 255)


def _resize(image, out_height, out_width, between_passes=None):
    # Pillow runs the horizontal pass first and then the vertical one, and for
    # 8 bit images it clips back to 0-255 in between; the pass order and that
    # intermediate rounding are both visible in the result.
    _, _, height, width = image.shape

    dtype = image.dtype if image.dtype.is_floating_point else torch.float32
    image = image.to(dtype)

    if width != out_width:
        weights = _lanczos_weights(width, out_width, image.device, dtype)
        image = torch.einsum("ow,bchw->bcho", weights, image)
        if between_passes is not None and height != out_height:
            image = between_passes(image)

    if height != out_height:
        weights = _lanczos_weights(height, out_height, image.device, dtype)
        image = torch.einsum("oh,bchw->bcow", weights, image)

    return image


def lanczos_resize(image, out_height, out_width):
    """Resize a (B, C, H, W) float tensor with a Pillow-compatible Lanczos filter."""
    if image.shape[2] == out_height and image.shape[3] == out_width:
        return image
    return _resize(image, out_height, out_width)


def lanczos_resize_u8(image, out_height, out_width):
    """As ``lanczos_resize`` but for 0-255 data, rounding/clamping like Pillow does."""
    if image.shape[2] == out_height and image.shape[3] == out_width:
        return image
    return _quantise(_resize(image, out_height, out_width, between_passes=_quantise))
