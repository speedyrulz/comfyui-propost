# Filmgrainer - by Lars Ole Pontoppidan - MIT License
#
# Ported to batched torch tensors so it can run on the GPU: the original walked
# every pixel in Python, which is by far the slowest thing in this pack.

from collections import OrderedDict

import torch
import torch.nn.functional as F

from . import graingamma
from . import graingen
from ..utils.resample import lanczos_resize_u8

# PIL's ImageFilter.SHARPEN
_SHARPEN_KERNEL = (
    torch.tensor([[-2.0, -2.0, -2.0], [-2.0, 32.0, -2.0], [-2.0, -2.0, -2.0]]) / 16.0
)

# Keep index tensors for the 256x256 lookup to a sane size.
_LOOKUP_CHUNK = 1 << 22


def _grainTypes(typ):
    # After rescaling to make different grain sizes, the standard deviation
    # of the pixel values change. The following values of grain size and power
    # have been imperically chosen to end up with approx the same standard
    # deviation in the result:
    if typ == 1:
        return (0.8, 63) # more interesting fine grain
    elif typ == 2:
        return (1, 45) # basic fine grain
    elif typ == 3:
        return (1.5, 50) # coarse grain
    elif typ == 4:
        return (1.6666, 50) # coarser grain
    else:
        raise ValueError("Unknown grain type: " + str(typ))


# Grain mask cache. The masks used to be PNGs in the temp dir; now that they live
# on the GPU it is cheaper to hold a couple of them in memory as uint8 than to
# round-trip through disk and PIL.
MASK_CACHE_ENTRIES = 2
_mask_cache = OrderedDict()


def clear_mask_cache():
    _mask_cache.clear()


def _getGrainMask(img_width:int, img_height:int, saturation:float, grayscale:bool, grain_size:float, grain_gauss:float, seed, device):
    if grayscale:
        str_sat = "BW"
        sat = -1.0 # Graingen makes a grayscale image if sat is negative
    else:
        str_sat = str(saturation)
        sat = saturation

    key = (img_width, img_height, str_sat, str(grain_size), str(grain_gauss), int(seed), str(device))
    cached = _mask_cache.get(key)
    if cached is not None:
        print("Reusing grain mask: %s" % (key,))
        _mask_cache.move_to_end(key)
        return cached

    mask = graingen.grainGen(img_width, img_height, grain_size, grain_gauss, sat, seed, device)
    mask = mask.to(torch.uint8)

    _mask_cache[key] = mask
    while len(_mask_cache) > MASK_CACHE_ENTRIES:
        _mask_cache.popitem(last=False)

    return mask


def _lookup(table, picture, noise):
    """
    ``table`` is the flattened 256x256 map, ``picture`` and ``noise`` hold 0-255
    values with the same shape. Done in chunks so the int64 index tensor stays
    small even for big images.
    """
    # Everything is flattened through views, so the buffers have to be
    # contiguous - a resize leaves us with permuted strides otherwise.
    picture = picture.contiguous()
    noise = noise.contiguous()

    out = torch.empty(picture.shape, dtype=picture.dtype, device=picture.device)
    flat_out = out.view(-1)
    flat_pic = picture.view(-1)
    flat_noise = noise.view(-1)

    for start in range(0, flat_out.shape[0], _LOOKUP_CHUNK):
        stop = start + _LOOKUP_CHUNK
        index = flat_pic[start:stop].long() * 256 + flat_noise[start:stop].long()
        flat_out[start:stop] = table[index]

    return out


def _sharpen(img):
    """PIL's 3x3 SHARPEN filter, including its habit of leaving the border alone."""
    channels = img.shape[1]
    weight = _SHARPEN_KERNEL.to(device=img.device, dtype=img.dtype)
    weight = weight.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)

    out = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), weight, groups=channels)
    out = torch.floor(out + 0.5).clamp_(0, 255)

    out[:, :, 0, :] = img[:, :, 0, :]
    out[:, :, -1, :] = img[:, :, -1, :]
    out[:, :, :, 0] = img[:, :, :, 0]
    out[:, :, :, -1] = img[:, :, :, -1]

    return out


def process(image, scale:float, src_gamma:float, grain_power:float, shadows:float,
            highs:float, grain_type:int, grain_sat:float, gray_scale:bool, sharpen:int, seed:int,
            device=None):
    """
    ``image`` is a (B, H, W, 3) float tensor in the 0-1 range; the result has the
    same shape, dtype and device.
    """
    device = image.device if device is None else device
    image = image.to(device)

    # Quantise to 8 bit, like the original did on its way into PIL.
    img = (image.clamp(0, 1) * 255).floor().permute(0, 3, 1, 2).contiguous()

    org_height = img.shape[2]
    org_width = img.shape[3]

    if scale != 1.0:
        print("Scaling source image ...")
        img = lanczos_resize_u8(img, int(org_height / scale), int(org_width / scale))

    img_height = img.shape[2]
    img_width = img.shape[3]
    print("Size: %d x %d" % (img_width, img_height))

    print("Calculating map ...")
    map = graingamma.Map.calculate(src_gamma, grain_power, shadows, highs)
    lookup = map.tensor(device)

    print("Calculating grain stock ...")
    (grain_size, grain_gauss) = _grainTypes(grain_type)
    mask = _getGrainMask(img_width, img_height, grain_sat, gray_scale, grain_size, grain_gauss, seed, device)

    if gray_scale:
        print("Film graining image ... (grayscale)")
        weights = torch.tensor([0.21, 0.72, 0.07], device=device, dtype=img.dtype)
        gray = (img * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True).floor_()
        grained = torch.empty_like(gray)
        for b in range(gray.shape[0]):
            grained[b:b + 1] = _lookup(lookup, gray[b:b + 1], mask)
        img = grained.expand(-1, 3, -1, -1).contiguous()
    else:
        print("Film graining image ...")
        grained = torch.empty_like(img)
        for b in range(img.shape[0]):
            grained[b:b + 1] = _lookup(lookup, img[b:b + 1], mask)
        img = grained

    if scale != 1.0:
        print("Scaling image back to original size ...")
        img = lanczos_resize_u8(img, org_height, org_width)

    if sharpen > 0:
        print("Sharpening image: %d pass ..." % sharpen)
        for x in range(sharpen):
            img = _sharpen(img)

    return img.permute(0, 2, 3, 1).contiguous() / 255.0
