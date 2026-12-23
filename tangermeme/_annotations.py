# _annotations.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The loop over annotations that `ablate_annotations` and
`marginalize_annotations` share."""

from __future__ import annotations

import functools

import torch

from ._compat import _resolve_device
from .predict import predict
from .results import _map_outputs
from .results import PerturbationAnnotationsResult
from .utils import _accepts_packed
from .utils import _cat_packed
from .utils import _hold_model
from .utils import PackedSequence


# On CUDA, the number of batches of perturbed sequences to collect before
# making predictions for them.
_CHUNK_BATCHES = 16


@_accepts_packed
def _record(calls, model, X, args=None, **kwargs):
	"""A `func` that records its inputs in `calls` and predicts nothing."""

	if X.shape[0] == 0:
		raise ValueError("An annotation names an example that is not in X.")

	calls.append((X, args, kwargs))
	return torch.empty(X.shape[0], 0)


def _predict_calls(model, calls):
	"""Make predictions for the inputs of several recorded calls at once."""

	Xs, args, kwargs = zip(*calls)
	X = _cat_packed(Xs) if isinstance(Xs[0], PackedSequence) else torch.cat(Xs)
	args = None if args[0] is None else [torch.cat(a) for a in zip(*args)]
	return predict(model, X, args=args, **kwargs[0])


def _predict_annotations(perturb, model, keys, kwargs):
	"""The loop for `func=predict`, which needs each set of original sequences
	once and can take the sequences of several annotations together."""

	befores, y_afters = {}, []
	new, calls, n = {}, [], 0

	for i, key in enumerate(keys):
		calls_ = []
		y_after = perturb(i, func=functools.partial(_record, calls_),
			**kwargs).y_after
		before, after = calls_

		if key not in befores:
			new[key] = before
		calls.append(after)
		n += after[0].shape[0]

		# A larger batch is not faster on every CPU model, and a function
		# applied to each batch of predictions can depend on what is in it.
		options = after[2]
		together = (options.get("func") is None and
			_resolve_device(options.get("device")).type == "cuda")
		if (together and i + 1 < len(keys) and
			n < _CHUNK_BATCHES * options.get("batch_size", 32)):
			continue

		if len(new) > 0:
			y = _predict_calls(model, list(new.values()))
			start = 0
			for key_, (X, _, _) in new.items():
				end = start + X.shape[0]
				befores[key_] = _map_outputs(lambda y_: y_[start:end], y)
				start = end

		shape = (len(calls), *y_after.shape[:-1])
		y_afters.append(_map_outputs(lambda y_: y_.reshape(*shape,
			*y_.shape[1:]), _predict_calls(model, calls)))
		new, calls, n = {}, [], 0

	return PerturbationAnnotationsResult(
		y_befores=_map_outputs(lambda *y: torch.stack(y), *[befores[key]
			for key in keys]),
		y_afters=_map_outputs(lambda *y: torch.cat(y), *y_afters))


def _perturb_annotations(perturb, model, keys, kwargs):
	"""Perturb each annotation and stack the outputs before and after.


	Parameters
	----------
	perturb: function
		Takes the index of an annotation, and `kwargs`, and returns its
		PerturbationResult.

	model: torch.nn.Module
		The model that `perturb` applies `func` to.

	keys: list
		For each annotation, a key that is the same for annotations whose
		original sequences and `args` are the same.

	kwargs: dict
		The arguments for `perturb`, including `func`.


	Returns
	-------
	result: PerturbationAnnotationsResult
		The outputs, with a leading axis over annotations.
	"""

	kwargs = dict(kwargs)
	func = kwargs.pop("func", predict)

	with _hold_model(model, func, kwargs, kwargs.get("additional_func_kwargs")):
		if func is predict:
			return _predict_annotations(perturb, model, keys, kwargs)

		y_befores, y_afters = zip(*[perturb(i, func=func, **kwargs)
			for i in range(len(keys))])

	return PerturbationAnnotationsResult(
		y_befores=_map_outputs(lambda *y: torch.stack(y), *y_befores),
		y_afters=_map_outputs(lambda *y: torch.stack(y), *y_afters))
