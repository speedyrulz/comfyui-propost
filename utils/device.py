import torch

try:
    # Available when running inside ComfyUI; respects --cpu / --gpu-only etc.
    import comfy.model_management as model_management
except Exception:
    model_management = None


def get_device():
    """The torch device ProPost should run its maths on (CUDA when available)."""
    if model_management is not None:
        try:
            return model_management.get_torch_device()
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda")

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def soft_empty_cache():
    if model_management is not None:
        try:
            model_management.soft_empty_cache()
            return
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_out_of_memory(err):
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom is not None and isinstance(err, oom):
        return True
    return "out of memory" in str(err).lower()


def run_on_device(fn, *args, **kwargs):
    """
    Run ``fn(device, *args, **kwargs)`` on the accelerator, falling back to the
    CPU if we run out of VRAM (or hit an op the backend doesn't implement, which
    still happens on MPS). Errors that aren't device related are re-raised.
    """
    device = get_device()

    if device.type != "cpu":
        try:
            return fn(device, *args, **kwargs)
        except Exception as err:
            recoverable = _is_out_of_memory(err) or (
                device.type == "mps" and isinstance(err, (NotImplementedError, RuntimeError))
            )
            if not recoverable:
                raise
            print("[ProPost] %s on %s (%s) - retrying on CPU." % (type(err).__name__, device, err))
            soft_empty_cache()

    return fn(torch.device("cpu"), *args, **kwargs)
