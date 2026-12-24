# _compat.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Private helpers for device handling and model-state preservation that
the public functions share."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Iterator

import torch


def _resolve_device(device: str | torch.device | None) -> torch.device:
	"""Resolve a user-supplied device argument to a concrete `torch.device`.

	If `device` is None, return `'cuda'` when CUDA is available and `'cpu'`
	otherwise. If `device` is a string or `torch.device`, it is returned as
	a `torch.device`.
	"""

	if device is None:
		return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	if isinstance(device, torch.device):
		return device

	return torch.device(device)


def _resolve_dtype(
	model: torch.nn.Module,
	dtype: str | torch.dtype | None,
) -> torch.dtype:
	"""Resolve a user-supplied dtype argument to a concrete `torch.dtype`.

	If `dtype` is None, return the dtype of the model's first parameter, or
	`torch.float32` for a model without parameters. A string is the name of a
	torch dtype, such as `'float16'`.
	"""

	if dtype is None:
		try:
			return next(model.parameters()).dtype
		except (StopIteration, AttributeError):
			return torch.float32

	if isinstance(dtype, str):
		return getattr(torch, dtype)

	return dtype


def _autocast_supported(
	device: torch.device | str,
	dtype: torch.dtype | None,
) -> bool:
	"""Return True when `torch.autocast` is meaningful for this combination.

	`torch.autocast(device_type='cpu', dtype=torch.float32)` raises on
	recent PyTorch versions; autocasting to the native dtype is also a
	no-op. This helper centralizes the check so `predict` and other
	callers can skip autocast when it would either crash or do nothing.
	"""

	if dtype is None:
		return False

	device_type = device.type if isinstance(device, torch.device) else str(device).split(':')[0]

	if device_type == 'cpu':
		return dtype in (torch.bfloat16, torch.float16)

	if device_type == 'cuda':
		return dtype != torch.float32

	return False


@contextlib.contextmanager
def _preserve_model_state(
	model: torch.nn.Module,
	device: torch.device,
) -> Iterator[None]:
	"""Move a model to `device` for the duration of a `with` block, then
	restore its original device and the training mode of each module on exit.
	"""

	# A model with neither parameters nor buffers has no device to restore.
	tensor = next(itertools.chain(model.parameters(), model.buffers()), None)
	orig_device = None if tensor is None else tensor.device

	# Recorded for each module, since part of a model may be frozen.
	in_training = [module for module in model.modules() if module.training]

	if orig_device is None or orig_device != device:
		model.to(device)
	if in_training:
		model.eval()

	try:
		yield
	finally:
		for module in in_training:
			module.training = True
		if orig_device is not None and orig_device != device:
			model.to(orig_device)


@contextlib.contextmanager
def _cudnn_rnn_backward(
	model: torch.nn.Module,
	device: torch.device,
) -> Iterator[None]:
	"""Allow a backward pass through the recurrent layers of an eval-mode model.

	cuDNN refuses the backward pass of an RNN that ran in eval mode. The
	recurrent layers are put in training mode with no dropout, the only
	thing that mode changes in them, and put back on exit. Turning cuDNN off
	would also change the kernels of the convolutions.
	"""

	rnns = []
	if device.type == 'cuda':
		rnns = [(module, module.training, module.dropout)
			for module in model.modules()
				if isinstance(module, torch.nn.RNNBase)]

	try:
		for module, _, _ in rnns:
			module.training, module.dropout = True, 0.0
		yield
	finally:
		for module, training, dropout in rnns:
			module.training, module.dropout = training, dropout
