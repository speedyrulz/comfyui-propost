import math
import os

import torch
import folder_paths
from .utils import device as device_utils
from .utils import processing as processing_utils
from .utils import loading as loading_utils
from .filmgrainer import filmgrainer

# Create the directory for the LUTs
dir_luts = os.path.join(folder_paths.models_dir, "luts")
os.makedirs(dir_luts, exist_ok=True)
folder_paths.folder_names_and_paths["luts"] = ([dir_luts], set(['.cube']))


class ProPostVignette:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "intensity": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01
                }),
                "center_x": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "center_y": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ()

    FUNCTION = "vignette_image"

    #OUTPUT_NODE = False

    CATEGORY = "Pro Post/Camera Effects"

    def vignette_image(self, image: torch.Tensor, intensity: float, center_x: float, center_y: float):
        if intensity == 0:
            return (image,)

        result = device_utils.run_on_device(
            self.apply_vignette, image, intensity, center_x, center_y
        )
        return (result,)

    @torch.no_grad()
    def apply_vignette(self, device, image, intensity, center_x, center_y):
        img = processing_utils.image_to_bchw(image, device)
        _, _, height, width = img.shape

        # Create linear space but centered around the provided center point ratios
        x = torch.linspace(-1, 1, width, device=device) - (2 * center_x - 1)
        y = torch.linspace(-1, 1, height, device=device) - (2 * center_y - 1)
        Y, X = torch.meshgrid(y, x, indexing="ij")

        # Calculate distances to the furthest corner
        max_distance_to_corner = max(
            math.sqrt((corner_x - center_x) ** 2 + (corner_y - center_y) ** 2)
            for corner_x in (0, 1)
            for corner_y in (0, 1)
        )

        radius = torch.sqrt(X ** 2 + Y ** 2)
        radius = radius / (max_distance_to_corner * math.sqrt(2))  # Normalize radius
        opacity = min(max(intensity, 0.0), 1.0)
        vignette = 1 - radius * opacity

        img = torch.clamp(img * vignette, 0, 1)

        return processing_utils.bchw_to_image(img)


class ProPostFilmGrain:
    grain_types = ["Fine", "Fine Simple", "Coarse", "Coarser"]

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "gray_scale": ("BOOLEAN", {
                    "default": False
                }),
                "grain_type": (s.grain_types,),
                "grain_sat": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "grain_power": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "shadows": ("FLOAT", {
                    "default": 0.2,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "highs": ("FLOAT", {
                    "default": 0.2,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01
                }),
                "sharpen": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 10
                }),
                "src_gamma": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01
                }),
                "seed": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 0xffffffffffffffff
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ()

    FUNCTION = "filmgrain_image"

    #OUTPUT_NODE = False

    CATEGORY = "Pro Post/Camera Effects"

    def filmgrain_image(self, image: torch.Tensor, gray_scale: bool, grain_type: str, grain_sat: float, grain_power: float, shadows: float, highs: float, scale: float, sharpen: int, src_gamma: float, seed: int):
        # find index of grain_type
        grain_type_index = self.grain_types.index(grain_type) + 1

        result = device_utils.run_on_device(
            self.apply_filmgrain, image, gray_scale, grain_type_index, grain_sat,
            grain_power, shadows, highs, scale, sharpen, src_gamma, seed
        )
        return (result,)

    @torch.no_grad()
    def apply_filmgrain(self, device, image, gray_scale, grain_type, grain_sat, grain_power, shadows, highs, scale, sharpen, src_gamma, seed):
        img = image.to(device=device, dtype=torch.float32)
        result = torch.empty_like(img)

        # Each image in the batch gets its own seed, so they each need their own
        # grain mask - hence the loop. Everything inside it is batched GPU work.
        for b in range(img.shape[0]):
            result[b:b + 1] = filmgrainer.process(
                img[b:b + 1], scale, src_gamma,
                grain_power, shadows, highs, grain_type,
                grain_sat, gray_scale, sharpen, seed + b,
                device=device
            )

        return result.to(device="cpu", dtype=torch.float32)


class ProPostRadialBlur:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "blur_strength": ("FLOAT", {
                    "default": 64.0,
                    "min": 0.0,
                    "max": 256.0,
                    "step": 1.0
                }),
                "center_x": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "center_y": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "focus_spread": ("FLOAT", {
                    "default": 1,
                    "min": 0.1,
                    "max": 8.0,
                    "step": 0.1
                }),
                "steps": ("INT", {
                    "default": 5,
                    "min": 1,
                    "max": 32,
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ()

    FUNCTION = "radialblur_image"

    #OUTPUT_NODE = False

    CATEGORY = "Pro Post/Blur Effects"

    def radialblur_image(self, image: torch.Tensor, blur_strength: float, center_x: float, center_y:float, focus_spread:float, steps: int):
        result = device_utils.run_on_device(
            self.apply_radialblur, image, blur_strength, center_x, center_y, focus_spread, steps
        )
        return (result,)

    @torch.no_grad()
    def apply_radialblur(self, device, image, blur_strength, center_x, center_y, focus_spread, steps):
        img = processing_utils.image_to_bchw(image, device)
        batch_size, _, height, width = img.shape

        c_x, c_y = int(width * center_x), int(height * center_y)

        # Calculate distances to all corners from the center
        max_distance_to_corner = max(
            math.sqrt((c_x - corner_x) ** 2 + (c_y - corner_y) ** 2)
            for corner_x in (0, width)
            for corner_y in (0, height)
        )

        # Create and adjust radial mask
        x = torch.arange(width, device=device, dtype=torch.float32) - c_x
        y = torch.arange(height, device=device, dtype=torch.float32) - c_y
        Y, X = torch.meshgrid(y, x, indexing="ij")
        radial_mask = torch.sqrt(X ** 2 + Y ** 2) / max(max_distance_to_corner, 1e-8)
        radial_mask = radial_mask.unsqueeze(0).expand(batch_size, -1, -1)

        img = processing_utils.apply_progressive_blur(
            img, radial_mask, blur_strength, steps, focus_spread
        )

        return processing_utils.bchw_to_image(torch.clamp(img, 0, 1))


class ProPostDepthMapBlur:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "depth_map": ("IMAGE",),
                "blur_strength": ("FLOAT", {
                    "default": 64.0,
                    "min": 0.0,
                    "max": 256.0,
                    "step": 1.0
                }),
                "focal_depth": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "focus_spread": ("FLOAT", {
                    "default": 1,
                    "min": 1.0,
                    "max": 8.0,
                    "step": 0.1
                }),
                "steps": ("INT", {
                    "default": 5,
                    "min": 1,
                    "max": 32,
                }),
                "focal_range": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "mask_blur": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 127,
                    "step": 2
                }),
            },
        }

    RETURN_TYPES = ("IMAGE","MASK")
    RETURN_NAMES = ()

    FUNCTION = "depthblur_image"
    DESCRIPTION = """
    blur_strength: Represents the blur strength. This parameter controls the overall intensity of the blur effect; the higher the value, the more blurred the image becomes.

    focal_depth: Represents the focal depth. This parameter is used to determine which depth level in the image should remain sharp, while other levels are blurred based on depth differences.

    focus_spread: Represents the focus spread range. This parameter controls the size of the blur transition area near the focal depth; the larger the value, the wider the transition area, and the smoother the blur effect spreads around the focus.

    steps: Represents the number of steps in the blur process. This parameter determines the calculation precision of the blur effect; the more steps, the finer the blur effect, but this also increases the computational load.

    focal_range: Represents the focal range. This parameter is used to adjust the depth range within the focal depth that remains sharp; the larger the value, the wider the area around the focal depth that remains sharp.

    mask_blur: Represents the mask blur strength for blurring the depth map. This parameter controls the intensity of the depth map's blur treatment, used for preprocessing the depth map before calculating the final blur effect, to achieve a more natural blur transition.
    """
    #OUTPUT_NODE = False

    CATEGORY = "Pro Post/Blur Effects"

    def depthblur_image(self, image: torch.Tensor, depth_map: torch.Tensor, blur_strength: float, focal_depth: float, focus_spread:float, steps: int, focal_range: float, mask_blur: int):
        return device_utils.run_on_device(
            self.apply_depthblur, image, depth_map, blur_strength, focal_depth,
            focus_spread, steps, focal_range, mask_blur
        )

    @torch.no_grad()
    def apply_depthblur(self, device, image, depth_map, blur_strength, focal_depth, focus_spread, steps, focal_range, mask_blur):
        img = processing_utils.image_to_bchw(image, device)
        depth = processing_utils.image_to_bchw(depth_map, device)

        # A single depth map can drive a whole batch
        if depth.shape[0] == 1 and img.shape[0] > 1:
            depth = depth.expand(img.shape[0], -1, -1, -1)

        # Normalize the depth map if needed
        if depth.max() > 1:
            depth = depth / 255

        # Resize depth map to match the image dimensions
        depth = processing_utils.resize_bilinear(depth, img.shape[2], img.shape[3])
        if depth.shape[1] > 1:
            depth_mask = processing_utils.to_grayscale(depth[:, :3])
        else:
            depth_mask = depth.squeeze(1)

        # Adjust the depth map based on the focal plane
        depth_mask = torch.abs(depth_mask - focal_depth)
        peak = depth_mask.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        depth_mask = torch.clamp(depth_mask / peak, 0, 1)

        # Process the depth_mask
        depth_mask = torch.where(
            depth_mask < focal_range,
            torch.zeros_like(depth_mask),
            (depth_mask - focal_range) / max(1 - focal_range, 1e-8),
        )

        # Apply mask blur
        depth_mask = processing_utils.gaussian_blur(depth_mask.unsqueeze(1), mask_blur).squeeze(1)

        # Blend progressively blurred versions of the image using the depth mask
        img = processing_utils.apply_progressive_blur(
            img, depth_mask, blur_strength, steps, focus_spread
        )

        return (
            processing_utils.bchw_to_image(torch.clamp(img, 0, 1)),
            depth_mask.to(device="cpu", dtype=torch.float32),
        )


class ProPostApplyLUT:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "lut_name": (folder_paths.get_filename_list("luts"), ),
                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "log": ("BOOLEAN", {
                    "default": False
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ()

    FUNCTION = "lut_image"

    #OUTPUT_NODE = False

    CATEGORY = "Pro Post/Color Grading"

    def lut_image(self, image: torch.Tensor, lut_name, strength: float, log: bool):
        if strength == 0:
            return (image,)

        # Read the LUT
        lut_path = os.path.join(dir_luts, lut_name)
        lut = loading_utils.read_lut(lut_path, clip=True)

        result = device_utils.run_on_device(self.apply_lut, image, lut, strength, log)
        return (result,)

    @torch.no_grad()
    def apply_lut(self, device, image, lut, strength, log):
        img = processing_utils.image_to_bchw(image, device)
        table, domain = loading_utils.lut_to_tensors(lut, device)

        default_domain = torch.tensor([[0., 0., 0.], [1., 1., 1.]], device=device)
        is_non_default_domain = not torch.equal(domain, default_domain)

        graded = img
        if is_non_default_domain:
            dom_scale = (domain[1] - domain[0]).view(1, 3, 1, 1)
            graded = graded * dom_scale + domain[0].view(1, 3, 1, 1)
        if log:
            graded = graded ** (1 / 2.2)

        graded = processing_utils.apply_lut(graded, table, domain)

        if log:
            graded = graded ** 2.2
        if is_non_default_domain:
            graded = (graded - domain[0].view(1, 3, 1, 1)) / dom_scale

        # Blend the original image and the LUT-applied image based on the strength
        blended = (1 - strength) * img + strength * graded

        return processing_utils.bchw_to_image(blended)


# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "ProPostVignette": ProPostVignette,
    "ProPostFilmGrain": ProPostFilmGrain,
    "ProPostRadialBlur": ProPostRadialBlur,
    "ProPostDepthMapBlur": ProPostDepthMapBlur,
    "ProPostApplyLUT": ProPostApplyLUT
}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "ProPostVignette": "ProPost Vignette",
    "ProPostFilmGrain": "ProPost Film Grain",
    "ProPostRadialBlur": "ProPost Radial Blur",
    "ProPostDepthMapBlur": "ProPost Depth Map Blur",
    "ProPostApplyLUT": "ProPost Apply LUT"
}
