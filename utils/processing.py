import torch
import torch.nn.functional as F

# All helpers here operate on batched (B, C, H, W) float tensors and stay on
# whatever device the tensor is already on, so the callers decide CPU vs CUDA.


# OpenCV doesn't use the sigma formula for small kernels with sigma <= 0; it has
# these hard coded so results are bit exact across platforms. Reproduced here so
# the blur looks the same as it did before this ran on the GPU.
_CV2_SMALL_KERNELS = {
    1: (1.0,),
    3: (0.25, 0.5, 0.25),
    5: (0.0625, 0.25, 0.375, 0.25, 0.0625),
    7: (0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125),
    9: (0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875,
        0.1171875, 0.05078125, 0.015625),
}


def _gaussian_kernel1d(ksize, sigma, device, dtype):
    if sigma <= 0:
        fixed = _CV2_SMALL_KERNELS.get(ksize)
        if fixed is not None:
            return torch.tensor(fixed, device=device, dtype=dtype)
        # Same default OpenCV uses when sigma is passed as 0.
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8

    x = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) / 2.0
    kernel = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.to(dtype)


def _odd(size):
    size = int(size)
    return size if size % 2 == 1 else size + 1


def gaussian_blur(image, ksize, sigma=0.0):
    """
    Separable Gaussian blur on (B, C, H, W), matching cv2.GaussianBlur's default
    sigma derivation and BORDER_REFLECT_101 edge handling.
    """
    _, channels, height, width = image.shape

    ksize = _odd(ksize)
    if ksize <= 1:
        return image

    # Reflect padding can't be wider than the image, so cap the kernel for tiny
    # images rather than blowing up.
    ksize = min(ksize, _odd(min(height, width) * 2 - 1))
    if ksize <= 1:
        return image

    pad = ksize // 2
    kernel = _gaussian_kernel1d(ksize, sigma, image.device, image.dtype)

    horizontal = kernel.view(1, 1, 1, ksize).repeat(channels, 1, 1, 1)
    blurred = F.conv2d(F.pad(image, (pad, pad, 0, 0), mode="reflect"), horizontal, groups=channels)

    vertical = kernel.view(1, 1, ksize, 1).repeat(channels, 1, 1, 1)
    blurred = F.conv2d(F.pad(blurred, (0, 0, pad, pad), mode="reflect"), vertical, groups=channels)

    return blurred


def _blur_size(step, steps, blur_strength, focus_spread):
    blur_factor = (step / steps) ** focus_spread * blur_strength
    return _odd(max(1, int(blur_factor)))


def apply_progressive_blur(image, mask, blur_strength, steps, focus_spread=1.0):
    """
    Blend progressively stronger blurs of ``image`` according to ``mask``.

    ``image`` is (B, C, H, W), ``mask`` is (B, H, W) in the 0-1 range. Each blur
    level is consumed as soon as it is produced so only one blurred copy of the
    batch is alive at a time.
    """
    final_image = torch.zeros_like(image)
    mask = mask.unsqueeze(1)
    step_size = 1.0 / steps

    for index in range(steps):
        blurred = gaussian_blur(image, _blur_size(index + 1, steps, blur_strength, focus_spread))

        current_mask = torch.clamp((mask - index * step_size) * steps, 0, 1)
        next_mask = torch.clamp((mask - (index + 1) * step_size) * steps, 0, 1)

        final_image += (current_mask - next_mask) * blurred
        del blurred

    # Areas the mask never reaches keep the original image.
    final_image += (1 - torch.clamp(mask * steps, 0, 1)) * image
    return final_image


def generate_blurred_images(image, blur_strength, steps, focus_spread=1):
    """Kept for backwards compatibility; prefer ``apply_progressive_blur``."""
    return [
        gaussian_blur(image, _blur_size(step, steps, blur_strength, focus_spread))
        for step in range(1, steps + 1)
    ]


def apply_blurred_images(image, blurred_images, mask):
    """Kept for backwards compatibility; prefer ``apply_progressive_blur``."""
    steps = len(blurred_images)
    final_image = torch.zeros_like(image)
    mask = mask.unsqueeze(1)
    step_size = 1.0 / steps

    for index, blurred_image in enumerate(blurred_images):
        current_mask = torch.clamp((mask - index * step_size) * steps, 0, 1)
        next_mask = torch.clamp((mask - (index + 1) * step_size) * steps, 0, 1)
        final_image += (current_mask - next_mask) * blurred_image

    final_image += (1 - torch.clamp(mask * steps, 0, 1)) * image
    return final_image


def resize_bilinear(image, out_height, out_width):
    """Bilinear resize with cv2.INTER_LINEAR's half-pixel centre convention."""
    if image.shape[2] == out_height and image.shape[3] == out_width:
        return image
    return F.interpolate(
        image, size=(out_height, out_width), mode="bilinear", align_corners=False
    )


def to_grayscale(image, weights=(0.114, 0.587, 0.299)):
    """
    Collapse (B, 3, H, W) to (B, H, W).

    The default weights are cv2's BGR->GRAY coefficients applied in channel
    order, which is what the CPU implementation did to its RGB input.
    """
    coefficients = torch.tensor(weights, device=image.device, dtype=image.dtype)
    return (image * coefficients.view(1, 3, 1, 1)).sum(dim=1)


# -- LUTs ---------------------------------------------------------------------

# Cap how many pixels get sampled at once so a 4K batch doesn't allocate a
# multi-gigabyte grid.
_LUT_CHUNK = 1 << 22


def _apply_lut_3d(image, table, chunk=_LUT_CHUNK):
    """Trilinear 3D LUT lookup. ``image`` is (B, 3, H, W) in 0-1, ``table`` is (S, S, S, 3)."""
    batch, _, height, width = image.shape

    # grid_sample wants (N, C, D, H, W); D/H/W map to the R/G/B axes of the table.
    grid_table = table.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    samples = image.permute(0, 2, 3, 1).reshape(-1, 3)
    output = torch.empty_like(samples)

    for start in range(0, samples.shape[0], chunk):
        block = samples[start:start + chunk]
        # grid coordinates are (x, y, z) = (B, G, R), normalised to [-1, 1].
        grid = (block.flip(-1) * 2.0 - 1.0).view(1, 1, 1, -1, 3)
        sampled = F.grid_sample(
            grid_table, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        output[start:start + chunk] = sampled.view(3, -1).t()

    return output.view(batch, height, width, 3).permute(0, 3, 1, 2)


def _apply_lut_1d(image, table):
    """Per-channel 1D LUT lookup. ``image`` is (B, 3, H, W) in 0-1, ``table`` is (S, 3)."""
    batch = image.shape[0]
    size = table.shape[0]

    position = image * (size - 1)
    low = position.floor().clamp(0, size - 1)
    high = (low + 1).clamp(max=size - 1)
    fraction = position - low

    channels = table.t().unsqueeze(0).expand(batch, -1, -1)  # (B, 3, S)

    def gather(index):
        flat = index.long().reshape(batch, 3, -1)
        return torch.gather(channels, 2, flat).reshape(image.shape)

    return gather(low) * (1 - fraction) + gather(high) * fraction


def apply_lut(image, table, domain=None):
    """
    Apply a LUT table to a (B, 3, H, W) image.

    ``table`` is the ``colour`` LUT table as a tensor - (S, S, S, 3) for a LUT3D
    or (S, 3) for a LUT3x1D. ``domain`` is the LUT's (2, 3) domain, used to
    normalise the input the same way ``colour``'s ``LUT.apply`` does.
    """
    if domain is not None:
        span = domain[1] - domain[0]
        span = torch.where(span == 0, torch.ones_like(span), span)
        image = (image - domain[0].view(1, 3, 1, 1)) / span.view(1, 3, 1, 1)

    image = image.clamp(0.0, 1.0)

    if table.dim() == 4:
        return _apply_lut_3d(image, table)
    if table.dim() == 2:
        return _apply_lut_1d(image, table)
    raise ValueError("Unsupported LUT table shape: %s" % (tuple(table.shape),))


# -- Conversions --------------------------------------------------------------


def image_to_bchw(image, device):
    """ComfyUI IMAGE (B, H, W, C) -> (B, C, H, W) float32 on ``device``."""
    return image.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()


def bchw_to_image(image):
    """(B, C, H, W) -> ComfyUI IMAGE (B, H, W, C) float32 on the CPU."""
    return image.permute(0, 2, 3, 1).contiguous().to(device="cpu", dtype=torch.float32)
