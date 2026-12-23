# results.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Shared return types for the perturbation-experiment functions
(`ablate`, `marginalize`, and `variant_effect.{substitution,deletion,
insertion}_effect`), plus their per-annotation counterparts. Centralized
here so agents see one shape, not three near-duplicates."""

from __future__ import annotations

from typing import NamedTuple

import torch


def _map_outputs(fn, *ys):
	"""Apply `fn` to the tensors at the same place in each of `ys`.

	Each of `ys` is what a `func` returns: a tensor, or a list or tuple with an
	entry per output, each of which can be a list or tuple itself. The tensors
	that `fn` returns come back in lists of the same structure.
	"""

	if isinstance(ys[0], torch.Tensor):
		return fn(*ys)
	return [_map_outputs(fn, *y) for y in zip(*ys)]


class PerturbationResult(NamedTuple):
	"""Result of applying a function before and after a perturbation.

	Returned by `ablate`, `marginalize`, and the three `variant_effect`
	functions. Positional unpacking (``y_before, y_after = ...``)
	continues to work alongside attribute access (``result.y_before``).
	"""

	y_before: torch.Tensor | list[torch.Tensor]
	y_after: torch.Tensor | list[torch.Tensor]


class PerturbationAnnotationsResult(NamedTuple):
	"""Result of applying a perturbation per annotation, stacked along
	axis 0.

	Returned by `ablate_annotations` and `marginalize_annotations`.
	Pluralized field names reflect that each tensor contains one entry
	per annotation.
	"""

	y_befores: torch.Tensor | list[torch.Tensor]
	y_afters: torch.Tensor | list[torch.Tensor]


class AttributionReferencesResult(NamedTuple):
	"""Result of an attribution call that also returns the reference
	sequences it used.

	Returned by `deep_lift_shap` and `pisa` when ``return_references=True``.
	Positional unpacking (``attributions, references = ...``) continues
	to work alongside attribute access (``result.attributions``,
	``result.references``).
	"""

	attributions: torch.Tensor
	references: torch.Tensor
