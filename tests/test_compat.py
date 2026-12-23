# test_compat.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import pytest
import torch

from tangermeme._compat import _resolve_dtype


@pytest.mark.parametrize("dtype, expected", [(None, torch.float64),
	("float16", torch.float16), (torch.bfloat16, torch.bfloat16)])
def test_resolve_dtype(dtype, expected):
	"""The dtype asked for is used, by name or as it is, and the model's own
	when none is."""

	model = torch.nn.Linear(2, 1).double()
	assert _resolve_dtype(model, dtype) == expected


@pytest.mark.parametrize("model", [torch.nn.ReLU(), lambda X: X])
def test_resolve_dtype_no_parameters(model):
	"""A model without parameters, or a function, runs in float32."""

	assert _resolve_dtype(model, None) == torch.float32
