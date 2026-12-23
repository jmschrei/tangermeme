"""Shared pytest configuration for the tangermeme test suite.

The `device` fixture parametrizes any test (or upstream fixture) that depends
on it over ``cpu`` and ``cuda``. The ``cuda`` parameter is tagged with the
``gpu`` marker and is automatically skipped on machines without CUDA support,
so the default ``pytest`` invocation always runs at least the CPU pass.

Selecting passes from the command line:
	pytest                      # cpu pass; cuda pass too if CUDA is available
	pytest -m gpu               # only the cuda pass
	pytest -m "not gpu"         # only the cpu pass
"""

import pytest
import torch


@pytest.fixture(
	params=[
		"cpu",
		pytest.param(
			"cuda",
			marks=[
				pytest.mark.gpu,
				pytest.mark.skipif(
					not torch.cuda.is_available(),
					reason="CUDA is not available on this machine",
				),
			],
		),
	]
)
def device(request):
	return request.param


@pytest.fixture(
	params=[
		pytest.param(
			"cuda",
			marks=[
				pytest.mark.gpu,
				pytest.mark.skipif(
					not torch.cuda.is_available(),
					reason="CUDA is not available on this machine",
				),
			],
		),
	]
)
def cuda_device(request):
	"""Like `device`, but only yields 'cuda'."""
	return request.param


@pytest.fixture
def no_tf32():
	"""Turn off TF32 convolutions, which round to about three digits.

	cuDNN picks TF32 kernels at some batch shapes, so two ways of batching the
	same computation differ by more than float32 rounding, and a max pool can
	pick another winner. The CPU has no such kernels.
	"""

	previous = torch.backends.cudnn.allow_tf32
	torch.backends.cudnn.allow_tf32 = False
	yield
	torch.backends.cudnn.allow_tf32 = previous
