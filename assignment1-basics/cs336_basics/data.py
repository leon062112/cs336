import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:

    data = torch.as_tensor(dataset, dtype=torch.long)

    starts = torch.randint( 0, len(data) - context_length, (batch_size,),)

    x = torch.stack([data[i : i + context_length] for i in starts])

    y = torch.stack([data[i + 1 : i + context_length + 1] for i in starts])

    return x.to(device), y.to(device)