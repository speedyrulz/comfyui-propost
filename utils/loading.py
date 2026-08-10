import os

import numpy as np
import torch


def _read_LUT_IridasCube():
    """
    colour-science is only needed by the Apply LUT node, so it is imported on use
    rather than at module scope - otherwise a missing dependency stops every node
    in the pack from loading.
    """
    try:
        from colour.io.luts.iridas_cube import read_LUT_IridasCube
    except ImportError as err:
        raise RuntimeError(
            "ProPost Apply LUT needs the 'colour-science' package, which isn't installed. "
            "Install it into the Python that runs ComfyUI: pip install colour-science"
        ) from err
    return read_LUT_IridasCube


def read_lut(lut_path, clip=False):
    """
    Reads a LUT from the specified path, returning instance of LUT3D or LUT3x1D

    <lut_path>: the path to the file from which to read the LUT (
    <clip>: flag indicating whether to apply clipping of LUT values, limiting all values to the domain's lower and
        upper bounds
    """
    lut = _read_LUT_IridasCube()(lut_path)
    lut.name = os.path.splitext(os.path.basename(lut_path))[0]  # use base filename instead of internal LUT name

    if clip:
        if lut.domain[0].max() == lut.domain[0].min() and lut.domain[1].max() == lut.domain[1].min():
            lut.table = np.clip(lut.table, lut.domain[0, 0], lut.domain[1, 0])
        else:
            if len(lut.table.shape) == 2:  # 3x1D
                for dim in range(3):
                    lut.table[:, dim] = np.clip(lut.table[:, dim], lut.domain[0, dim], lut.domain[1, dim])
            else:  # 3D
                for dim in range(3):
                    lut.table[:, :, :, dim] = np.clip(lut.table[:, :, :, dim], lut.domain[0, dim], lut.domain[1, dim])

    return lut


def lut_to_tensors(lut, device):
    """
    Upload a LUT's table and domain to ``device`` so the lookup can run on the GPU.

    Returns ``(table, domain)`` where ``table`` is (S, S, S, 3) for a LUT3D or
    (S, 3) for a LUT3x1D, and ``domain`` is (2, 3).
    """
    table = torch.from_numpy(np.ascontiguousarray(lut.table, dtype=np.float32)).to(device)
    domain = torch.from_numpy(np.ascontiguousarray(lut.domain, dtype=np.float32)).to(device)
    return table, domain