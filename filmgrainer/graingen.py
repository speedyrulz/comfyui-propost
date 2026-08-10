import torch

from ..utils.resample import lanczos_resize_u8

# The noise itself is always drawn with a CPU generator and then moved to the
# target device: CUDA's RNG produces a different stream for the same seed, and a
# seed should give the same grain whether the node ran on the GPU or fell back to
# the CPU. It is drawn once per mask and cached, so the transfer is not hot.
_NOISE_DEVICE = torch.device("cpu")


def _generator(seed):
    generator = torch.Generator(device=_NOISE_DEVICE)
    generator.manual_seed(int(seed))
    return generator


def _quantise(buffer):
    # The original built the noise in an int buffer and then clipped to 0-255.
    return buffer.clamp_(0, 255).floor_()


def _makeGrayNoise(width, height, power, generator):
    buffer = torch.randn((1, 1, height, width), generator=generator, device=_NOISE_DEVICE) * power + 128.0
    return _quantise(buffer)


def _makeRgbNoise(width, height, power, saturation, generator):
    intens_power = power * (1.0 - saturation)
    intens = torch.randn((1, 1, height, width), generator=generator, device=_NOISE_DEVICE) * intens_power + 128.0
    buffer = torch.randn((1, 3, height, width), generator=generator, device=_NOISE_DEVICE) * power * saturation + intens
    return _quantise(buffer)


def grainGen(width, height, grain_size, power, saturation, seed=1, device=None):
    """
    Generate a grain mask as a (1, C, height, width) float tensor in the 0-255
    range, on ``device``. C is 1 for B/W grain (saturation < 0) and 3 otherwise.

    A grain_size of 1 means the noise buffer will be made 1:1
    A grain_size of 2 means the noise buffer will be resampled 1:2
    """
    device = _NOISE_DEVICE if device is None else device

    noise_width = int(width / grain_size)
    noise_height = int(height / grain_size)
    generator = _generator(seed)

    if saturation < 0.0:
        print("Making B/W grain, width: %d, height: %d, grain-size: %s, power: %s, seed: %d" % (
            noise_width, noise_height, str(grain_size), str(power), seed))
        img = _makeGrayNoise(noise_width, noise_height, power, generator)
    else:
        print("Making RGB grain, width: %d, height: %d, saturation: %s, grain-size: %s, power: %s, seed: %d" % (
            noise_width, noise_height, str(saturation), str(grain_size), str(power), seed))
        img = _makeRgbNoise(noise_width, noise_height, power, saturation, generator)

    img = img.to(device)

    # Resample
    if grain_size != 1.0:
        img = lanczos_resize_u8(img, height, width)

    return img
