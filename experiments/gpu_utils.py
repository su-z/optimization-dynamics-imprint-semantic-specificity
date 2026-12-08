def get_free_gpu() -> str:
    """Select the visible CUDA device with the most free memory."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    return f"cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}"
