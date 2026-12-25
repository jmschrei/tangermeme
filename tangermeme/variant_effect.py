# variant_effect.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numba
import numpy
import torch
import pandas

from ._numba_cache import _check_cache_loads
from .utils import _cast_as_tensor
from .utils import _for_func
from .utils import _map_rows
from .utils import PackedSequence

from .predict import predict
from .results import PerturbationResult


@numba.njit(cache=True)
def _deletion_idxs(kept, left, idxs):
	"""Fill each row of `idxs` with the positions kept in that row of `kept`,
	taking the first `idxs.shape[1]` of them, or the last when `left`."""

	n, length = kept.shape
	length_out = idxs.shape[1]

	for i in range(n):
		n_kept = 0
		for j in range(length):
			n_kept += kept[i, j]

		k = length_out - n_kept if left else 0
		for j in range(length):
			if kept[i, j]:
				if 0 <= k < length_out:
					idxs[i, k] = j
				k += 1


@numba.njit(cache=True)
def _insertion_idxs(starts, positions, left, idxs, insertion_idxs):
	"""Fill `idxs` with the position in the original sequence that each
	output position comes from, and `insertion_idxs` with the output position
	of each insertion. `idxs` is left untouched where an insertion goes, and
	`insertion_idxs` where trimming drops an insertion.

	The insertions of example i are `positions[starts[i]:starts[i+1]]`, sorted
	by position, and each goes in front of the character at its position.
	"""

	n, length = idxs.shape

	for i in range(n):
		start, end = starts[i], starts[i+1]

		# Output index of the next character; trimming from the left drops as
		# many characters as there are insertions.
		k = start - end if left else 0
		r = start

		for j in range(length):
			while r < end and positions[r] == j:
				if 0 <= k < length:
					insertion_idxs[r] = k
				k += 1
				r += 1

			if 0 <= k < length:
				idxs[i, k] = j
			k += 1


def substitution_effect(
	model: torch.nn.Module,
	X: torch.Tensor | PackedSequence,
	substitutions: torch.Tensor | numpy.ndarray,
	args: tuple | None = None,
	func: Callable[..., Any] = predict,
	additional_func_kwargs: dict | None = None,
	**kwargs: Any,
) -> PerturbationResult:
	"""Apply a function before and after including one or more substitutions.

	This function will calculate the effect that substitutions have on the
	output from a model. Any number of substitutions can be added to each
	sequence and the provided `func` is applied before and after these
	substitutions are included in the sequences. By default, this `func` is the
	prediction function and so the results are the difference in predictions
	before and after substitutions are made, but if `func` is something else, 
	such as `deep_lift_shap`, the results will be the attributions before and
	after substitutions are made. At least one substitution should be provided 
	per sequence for the results to be different.

	The substitutions provided must be individual variants, i.e., each row
	in the tensor corresponds to a single substitution in a single example, but
	one can encode longer variants (e.g., entire motifs or just multiple
	characters) by passing in multiple rows with adjacent positions.

	Note that substitutions are not insertions. A substitution involves changing
	one character to another character. An insertion involves adding a new
	character into a sequence and requires trimming the edges afterward. Indels
	can be represented as substitutions as long as the indel is one insertion
	and also one deletion.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model to use for making predictions. These models can take in
		any number of inputs and make any number of outputs. The additional
		inputs must be specified in the `args` parameter.

	X: torch.tensor, shape=(-1, len(alphabet), length), or PackedSequence
		A one-hot encoded set of sequences to have substitutions included in.
		A PackedSequence with one batch axis is passed to `func` packed when
		`func` takes one, and as an int8 one-hot encoding otherwise.

	substitutions: torch.tensor, shape=(-1, 3)
		A set of variants that should be substituted into each sequence. This
		tensor is formatted like a COO-sparse matrix where each row is a single
		variant, the first column is the index in `X`, the second index is the
		position in that example, and the third index is the index into the
		alphabet that should be present at that position (overriding whatever
		is currently there). Note: all rows for an example are applied to that
		one sequence at once, so at most one row may target any given
		`(example, position)` pair; duplicate coordinates would leave a
		multi-hot column and raise a `ValueError` instead. To score several
		alternate alleles at one position, replicate the example so each
		allele gets its own row of `X`.

	args: tuple or None, optional
		An optional set of additional arguments to pass into the model. If
		provided, each element in the tuple or list is one input to the model
		and the element must be formatted to be the same batch size as `X`. If
		None, no additional arguments are passed into the forward function.
		Default is None.

	func: function, optional
		A function to apply before and after incorporating the substitution. 
		Default is `predict`.

	additional_func_kwargs: dict or None, optional
		Additional named arguments to pass into the function when it is called.
		This is provided as an alternate path to route arguments into the
		function in case they overlap, name-wise, with those in this function,
		or if you want to be absolutely sure that the arguments are making
		their way into the function. The dict is not modified in place. Note
		that overlap between keys of `additional_func_kwargs` and `**kwargs`
		raises `TypeError: multiple values for keyword argument` from
		Python's call-site dict-unpacking; only collisions with *this*
		function's named parameters are resolved by routing through
		`additional_func_kwargs`. Default is None.

	kwargs: optional
		Additional named arguments that will get passed into the function when
		it is called. Default is no arguments are passed in.


	Returns
	-------
	y_before: torch.Tensor
		The output from `func` before variants are included.

	y_after: torch.Tensor
		The output from `func` after the variants are included.
	"""

	substitutions = _cast_as_tensor(substitutions)

	# The substitutions are applied with two vectorized assignments over an
	# example-shaped X_var, so rows that collide on the same (example,
	# position) would each set their own 1 and leave a multi-hot column. A
	# negative index names the same element as one counted from the start.
	idx, pos = substitutions[:, 0].long(), substitutions[:, 1].long()
	idx = idx + (idx < 0) * X.shape[0]
	pos = pos + (pos < 0) * X.shape[-1]
	if len(torch.unique(idx * 2 ** 32 + pos)) != len(idx):
		raise ValueError("substitution_effect requires at most one "
			"substitution per (example_idx, position); the provided "
			"substitutions contain duplicate coordinates, which would "
			"produce a multi-hot column. De-duplicate them, or replicate "
			"the example so each substitution gets its own row of X.")

	additional_func_kwargs = dict(additional_func_kwargs or {})

	if isinstance(X, PackedSequence):
		if ((idx < 0) | (idx >= X.shape[0])).any():
			raise IndexError("substitution_effect got an example_idx that is "
				"out of bounds for X with {} examples.".format(X.shape[0]))

		idx, pos = idx.cpu(), pos.cpu()
		char = substitutions[:, 2].cpu().to(torch.uint8)

		def substitute_codes(codes, rows):
			start, stop = rows.start, rows.start + codes.shape[0]
			keep = (idx >= start) & (idx < stop)
			codes[idx[keep] - start, pos[keep]] = char[keep]
			return codes

		X_var = _map_rows(X, substitute_codes, X.shape[-1], X.alphabet)
	else:
		X_var = torch.clone(X)
		X_var[substitutions[:, 0], :, substitutions[:, 1]] = 0
		X_var[substitutions[:, 0], substitutions[:, 2], substitutions[:, 1]] = 1

	y_before = func(model, _for_func(X, func), args=args,
		**additional_func_kwargs, **kwargs)
	y_after = func(model, _for_func(X_var, func), args=args,
		**additional_func_kwargs, **kwargs)
	return PerturbationResult(y_before=y_before, y_after=y_after)


def deletion_effect(
	model: torch.nn.Module,
	X: torch.Tensor | PackedSequence,
	deletions: torch.Tensor | numpy.ndarray,
	left: bool = False,
	args: tuple | None = None,
	func: Callable[..., Any] = predict,
	additional_func_kwargs: dict | None = None,
	**kwargs: Any,
) -> PerturbationResult:
	"""Apply a function before and after deleting characters from a sequence.

	This function will calculate the effect that deletions have on the
	output from a model. Any number of deletions can be specified for each
	sequence and the provided `func` is applied before and after the deletions
	are taken into account. By default, this `func` is the prediction function
	and so the results are the difference in predictions before and after the
	deletions are made, but if `func` is something else, such as
	`deep_lift_shap`, the results will be the attributions before and after the
	deletions are made. At least one deletion should be provided per sequence
	for the results to be different.

	The deletions provided must be individual characters, i.e., each row
	in the tensor corresponds to a single deletion in a single example, but one
	can encode longer deletions (e.g., entire motifs or just multiple
	characters) by passing in multiple rows with adjacent positions.

	Importantly, because models assume a fixed input window but deletions are by
	definition changing the length of the sequence, the provided sequences must
	be of length `model_length + max_deletions_per_sequence`. Basically, if the
	maximum number of deletions in a sequence is equal to 12 and the model
	expects a tensor of length 100 then every sequence provided must be of
	length 112, even if there are fewer than 12 deletions in a particular
	sequence.

	Simply removing all of the specified characters will lead to a set of
	sequences of differing lengths if there are a different number of deletions
	in each sequence. In order to make these sequences all the same length, we
	need to trim from each sequence a number of positions such that in total
	(these additional bases + the number of deletions provided by the user)
	characters removed per example is the same for every example. Because there
	are two ways we can trim positions -- either starting from the left end of 
	the sequence or from the right end of it -- you can use the `left` parameter
	to specify that you should trim positions on the left (`left=True`) or from
	the right (`left=False`, the default) of the sequence. 


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model to use for making predictions. These models can take in
		any number of inputs and make any number of outputs. The additional
		inputs must be specified in the `args` parameter.

	X: torch.tensor, shape=(-1, len(alphabet), length + max_deletions), or PackedSequence
		A one-hot encoded set of sequences to have deletions included in.
		A PackedSequence with one batch axis is passed to `func` packed when
		`func` takes one, and as an int8 one-hot encoding otherwise.

	deletions: torch.tensor, shape=(-1, 2)
		A set of deletions indicating characters that should be removed from
		each sequence. Each row should be a single deletion with the first
		column corresponding to the index and the second column corresponding
		to the position within that index. Multiple deletions can occur in each
		example. 

	left: bool, optional
		If False, use the first `n` positions to run through the model before
		making the deletion where `n` is the expected tensor length. If True,
		use the last `n` positions. Basically, whether we trim positions from
		the left or the right when getting sequences of the same length.
		Default is False.

	args: tuple or None, optional
		An optional set of additional arguments to pass into the model. If
		provided, each element in the tuple or list is one input to the model
		and the element must be formatted to be the same batch size as `X`. If
		None, no additional arguments are passed into the forward function.
		Default is None.

	func: function, optional
		A function to apply before and after incorporating the deletions.
		Default is `predict`.

	additional_func_kwargs: dict or None, optional
		Additional named arguments to pass into the function when it is called.
		This is provided as an alternate path to route arguments into the
		function in case they overlap, name-wise, with those in this function,
		or if you want to be absolutely sure that the arguments are making
		their way into the function. The dict is not modified in place. Note
		that overlap between keys of `additional_func_kwargs` and `**kwargs`
		raises `TypeError: multiple values for keyword argument` from
		Python's call-site dict-unpacking; only collisions with *this*
		function's named parameters are resolved by routing through
		`additional_func_kwargs`. Default is None.

	kwargs: optional
		Additional named arguments that will get passed into the function when
		it is called. Default is no arguments are passed in.


	Returns
	-------
	y_before: torch.Tensor
		The output from `func` on a trimmed slice of `X` — NOT on the raw
		input. Specifically, `X` is reduced to `model_length` columns by
		dropping `max_deletions_per_example` characters from the left when
		`left=True` (otherwise from the right) so the slice fed to the model
		has the same shape as the post-deletion sequence. Use the same
		`left` value the model was trained on.

	y_after: torch.Tensor
		The output from `func` after the variants are included.
	"""

	deletions = _cast_as_tensor(deletions).cpu()

	if X.shape[0] == 0:
		raise ValueError("deletion_effect requires at least one example; "
			"got X with shape[0] == 0.")

	additional_func_kwargs = dict(additional_func_kwargs or {})

	kept = torch.ones(X.shape[0], X.shape[-1], dtype=torch.bool)
	kept[deletions[:, 0], deletions[:, 1]] = False

	max_deletions = X.shape[-1] - int(kept.sum(dim=-1).min())
	if max_deletions >= X.shape[-1]:
		raise ValueError(
			f"deletion_effect requires X.shape[-1] > max deletions per example "
			f"to leave at least one position for the model; got "
			f"X.shape[-1]={X.shape[-1]} and max deletions per example "
			f"={max_deletions}. Each sequence must be of length "
			f"`model_length + max_deletions_per_sequence`.")

	idxs = numpy.empty((X.shape[0], X.shape[-1] - max_deletions),
		dtype=numpy.int64)
	_deletion_idxs(kept.numpy(), left == True, idxs)

	if isinstance(X, PackedSequence):
		idxs, width = torch.from_numpy(idxs), idxs.shape[1]
		X_var = _map_rows(X, lambda codes, rows: torch.gather(codes, 1,
			idxs[rows]), width, X.alphabet)
		X = _map_rows(X, lambda codes, rows: codes[:, -width:] if left == True
			else codes[:, :width], width, X.alphabet)
	else:
		idxs = torch.from_numpy(idxs).to(X.device)
		X_var = torch.gather(X, 2, idxs[:, None].expand(-1, X.shape[1], -1))

		if left == True:
			X = X[:, :, -X_var.shape[-1]:]
		else:
			X = X[:, :, :X_var.shape[-1]]

	y_before = func(model, _for_func(X, func), args=args,
		**additional_func_kwargs, **kwargs)
	y_after = func(model, _for_func(X_var, func), args=args,
		**additional_func_kwargs, **kwargs)
	return PerturbationResult(y_before=y_before, y_after=y_after)


def insertion_effect(
	model: torch.nn.Module,
	X: torch.Tensor | PackedSequence,
	insertions: torch.Tensor | numpy.ndarray,
	left: bool = False,
	args: tuple | None = None,
	func: Callable[..., Any] = predict,
	additional_func_kwargs: dict | None = None,
	**kwargs: Any,
) -> PerturbationResult:
	"""Apply a function before and after inserting characters into a sequence.

	This function will calculate the effect that insertions have on the
	output from a model. Any number of insertions can be specified for each
	sequence and the provided `func` is applied before and after the insertions
	are taken into account. By default, this `func` is the prediction function
	and so the results are the difference in predictions before and after the
	insertions are made, but if `func` is something else, such as 
	`deep_lift_shap`, the results will be the attributions before and after the
	insertions are made. At least one insertion should be provided per sequence
	for the results to be different.

	The insertions provided must be individual characters, i.e., each row
	in the tensor corresponds to a single insertion in a single example. A
	longer insertion is several rows at the same position, which are inserted
	in reverse of the order given, so the last row given ends up first: to
	insert `S` before position `p`, pass the rows `(k, p, S[-1])`, ...,
	`(k, p, S[0])`. Rows at adjacent positions interleave the inserted
	characters with the original ones instead.

	Because models assume a fixed input window but insertions are by definition
	changing the length of the sequence, characters must be trimmed off after
	the insertions are made so the post-insertion sequence has the same length
	as the original. Because there are two ways we can trim positions -- either
	starting from the left end of the sequence or from the right end of it --
	you can use the `left` parameter to specify that you should trim positions
	on the left (`left=True`) or from the right (`left=False`, the default) of
	the sequence.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model to use for making predictions. These models can take in
		any number of inputs and make any number of outputs. The additional
		inputs must be specified in the `args` parameter.

	X: torch.tensor, shape=(-1, len(alphabet), length), or PackedSequence
		A one-hot encoded set of sequences to have insertions included in.
		A PackedSequence with one batch axis is passed to `func` packed when
		`func` takes one, and as an int8 one-hot encoding otherwise.

	insertions: torch.tensor, shape=(-1, 3)
		A set of insertions indicating characters that should be added to
		each sequence. Each row should be a single insertion with the first
		column corresponding to the example index, the second column
		corresponding to the position within that example at which the
		character should be inserted, and the third column corresponding to
		the index in the alphabet of the character to insert. Multiple
		insertions can occur in each example.

	left: bool, optional
		If False, use the first `n` positions to run through the model after
		making the insertion where `n` is the expected tensor length. If True,
		use the last `n` positions. Basically, whether we trim positions from
		the left or the right when getting sequences of the same length.
		Default is False.

	args: tuple or None, optional
		An optional set of additional arguments to pass into the model. If
		provided, each element in the tuple or list is one input to the model
		and the element must be formatted to be the same batch size as `X`. If
		None, no additional arguments are passed into the forward function.
		Default is None.

	func: function, optional
		A function to apply before and after incorporating the insertions.
		Default is `predict`.

	additional_func_kwargs: dict or None, optional
		Additional named arguments to pass into the function when it is called.
		This is provided as an alternate path to route arguments into the
		function in case they overlap, name-wise, with those in this function,
		or if you want to be absolutely sure that the arguments are making
		their way into the function. The dict is not modified in place. Note
		that overlap between keys of `additional_func_kwargs` and `**kwargs`
		raises `TypeError: multiple values for keyword argument` from
		Python's call-site dict-unpacking; only collisions with *this*
		function's named parameters are resolved by routing through
		`additional_func_kwargs`. Default is None.

	kwargs: optional
		Additional named arguments that will get passed into the function when
		it is called. Default is no arguments are passed in.


	Returns
	-------
	y_before: torch.Tensor
		The output from `func` before variants are included.

	y_after: torch.Tensor
		The output from `func` after the variants are included.
	"""

	insertions = _cast_as_tensor(insertions).cpu()

	if X.shape[0] == 0:
		raise ValueError("insertion_effect requires at least one example; "
			"got X with shape[0] == 0.")

	additional_func_kwargs = dict(additional_func_kwargs or {})
	n, length = X.shape[0], X.shape[-1]

	# Rows naming an example outside of X are ignored.
	insertions = insertions[(insertions[:, 0] >= 0) & (insertions[:, 0] < n)]
	idx, pos, char = insertions[:, 0], insertions[:, 1], insertions[:, 2]

	if ((pos < 0) | (pos >= length)).any():
		raise ValueError("insertion_effect requires every insertion position "
			f"to be in [0, X.shape[-1]); got X.shape[-1]={length}.")

	# Sort by example and then position. Insertions sharing a position are
	# sorted in reverse of the order given, so the last one given comes first
	# in the output.
	rev = torch.arange(len(idx) - 1, -1, -1)
	key = idx.long() * length + pos.long()
	order = rev[torch.argsort(key[rev], stable=True)]
	idx, pos, char = idx[order], pos[order], char[order]

	starts = numpy.zeros(n + 1, dtype=numpy.int64)
	starts[1:] = torch.cumsum(torch.bincount(idx, minlength=n), dim=0).numpy()

	# Inserted characters gather position 0 and are overwritten below.
	src_idxs = numpy.zeros((n, length), dtype=numpy.int64)
	insertion_idxs = numpy.full(len(idx), -1, dtype=numpy.int64)
	_insertion_idxs(starts, pos.long().numpy(), left == True, src_idxs,
		insertion_idxs)

	src_idxs = torch.from_numpy(src_idxs).to(X.device)
	insertion_idxs = torch.from_numpy(insertion_idxs)
	inside = insertion_idxs >= 0
	idx, char, insertion_idxs = idx[inside], char[inside], insertion_idxs[inside]

	if isinstance(X, PackedSequence):
		idx, char = idx.long(), char.to(torch.uint8)

		def insert_codes(codes, rows):
			start = rows.start
			in_rows = (idx >= start) & (idx < start + codes.shape[0])
			codes = torch.gather(codes, 1, src_idxs[rows])
			codes[idx[in_rows] - start, insertion_idxs[in_rows]] = char[in_rows]
			return codes

		X_var = _map_rows(X, insert_codes, length, X.alphabet)
	else:
		# Kept for backwards compatibility: any insertion promotes X_var to
		# at least float32.
		dtype = X.dtype
		if len(pos) > 0:
			dtype = torch.promote_types(X.dtype, torch.float32)

		X_var = torch.gather(X, 2, src_idxs[:, None].expand(-1, X.shape[1],
			-1))
		X_var = X_var.to(dtype)
		X_var[idx, :, insertion_idxs] = 0
		X_var[idx, char, insertion_idxs] = 1

	y_before = func(model, _for_func(X, func), args=args,
		**additional_func_kwargs, **kwargs)
	y_after = func(model, _for_func(X_var, func), args=args,
		**additional_func_kwargs, **kwargs)
	return PerturbationResult(y_before=y_before, y_after=y_after)


def align_alleles(
	y_alt: torch.Tensor,
	variants: pandas.DataFrame,
	start: int | None = None,
) -> torch.Tensor:
	"""Put per-position outputs of alternate alleles on reference positions.

	An insertion or deletion moves the sequence to its right, so the same column
	of an output for the reference allele and for the alternate allele are
	different positions in the genome, and comparing them column by column
	reports an effect at every position to the right of the variant. This
	function moves the columns of the outputs for the alternate allele so that
	each is at the position it has in the outputs for the reference allele. The
	two can then be compared directly:

	.. code-block:: python

		X_ref, X_alt, variants = extract_variants("variants.vcf", "hg38.fa")
		y_ref = predict(model, X_ref)
		y_alt = align_alleles(predict(model, X_alt), variants)
		delta = y_alt - y_ref

	The first base of ALT is paired with the first base of REF, the second with
	the second, and so on for as many bases as the shorter allele has. The
	columns of the remaining bases of ALT, which are inserted, are removed. The
	columns of the remaining bases of REF, which are deleted, are NaN, as are the
	last columns after an insertion, which the output for the alternate allele
	does not reach. Use NaN-aware reductions, such as `torch.nansum`, on the
	result. Outputs of variants whose alleles have the same length are returned
	unchanged.

	This needs one output column for each position in the sequence. Outputs
	where a column covers a bin of several positions are not supported, because
	an insertion or deletion changes which positions fall in each bin.


	Parameters
	----------
	y_alt: torch.Tensor, shape=(n, ..., length)
		The outputs for the alternate alleles, such as predicted profiles or
		attributions, of a floating point dtype.

	variants: pandas.DataFrame, n rows
		The variant each row of `y_alt` is for, with columns REF and ALT that
		hold one allele each, as returned by `tangermeme.io.extract_variants`.

	start: int or None, optional
		The column of the output that holds the first base of REF. If None,
		`length // 2`, which is where `extract_variants` puts it when the output
		is centered in the input. Default is None.


	Returns
	-------
	y_aligned: torch.Tensor, shape=(n, ..., length)
		The outputs for the alternate alleles, where column i is for the same
		position as column i of the outputs for the reference alleles.
	"""

	if len(variants) != len(y_alt):
		raise ValueError("y_alt and variants must have the same number of rows; "
			"got {} and {}.".format(len(y_alt), len(variants)))

	if not y_alt.is_floating_point():
		raise ValueError("y_alt must have a floating point dtype to hold NaN; "
			"got {}.".format(y_alt.dtype))

	length = y_alt.shape[-1]
	if start is None:
		start = length // 2

	lengths = pandas.DataFrame({
		'n_ref': [len(ref) for ref in variants['REF']],
		'n_alt': [len(alt) for alt in variants['ALT']]})
	lengths = lengths[lengths['n_ref'] != lengths['n_alt']]

	cols = torch.arange(length, device=y_alt.device)
	y_aligned = y_alt.clone()
	for (n_ref, n_alt), group in lengths.groupby(['n_ref', 'n_alt']):
		# The column of y_alt that each reference column comes from
		idxs = torch.where(cols < start + n_ref, cols, cols - n_ref + n_alt)
		is_missing = ((cols >= start + n_alt) & (cols < start + n_ref) |
			(idxs < 0) | (idxs >= length))

		rows = torch.from_numpy(group.index.to_numpy(copy=True)).to(
			y_alt.device)
		y_aligned[rows] = y_alt[rows][..., idxs.masked_fill(is_missing, 0)
			].masked_fill(is_missing, float('nan'))

	return y_aligned


_check_cache_loads(globals())
