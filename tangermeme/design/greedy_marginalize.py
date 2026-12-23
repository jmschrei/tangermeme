# greedy_marginalize.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch

from tqdm import trange

from .._compat import _preserve_model_state
from .._compat import _resolve_device
from ..utils import _cast_as_tensor
from ..utils import _cat_packed
from ..utils import one_hot_encode
from ..utils import PackedSequence
from ..utils import _check_alphabet
from ..utils import reverse_complement as rc

from ..ersatz import substitute
from ..predict import predict


def greedy_marginalize(
	model: torch.nn.Module,
	X: torch.Tensor | PackedSequence,
	y: torch.Tensor | list[torch.Tensor],
	motifs: list[str],
	loss: Callable[..., Any] = torch.nn.MSELoss(reduction='none'),
	max_spacing: int = 12,
	reverse_complement: bool = True,
	output_mask: torch.Tensor | None = None,
	tol: float = 1e-3,
	max_iter: int = -1,
	args: tuple | None = None,
	alphabet: list[str] = ['A', 'C', 'G', 'T'],
	batch_size: int = 32,
	device: str | torch.device | None = None,
	verbose: bool = False,
) -> torch.Tensor:
	"""Greedily builds a construct and evaluates it using marginalizations.

	This approach attempts to find a set of motifs and their orientations and
	spacings (a "construct") that yield a desired objective. Rather than 
	editing an initial sequence, this approach is just trying to greedily build
	a construct and evaluate its performance by marginalizing all other positions.
	Accordingly, rather than trying every motif at every position, it only tries
	motifs at all positions within a given spacing from the flanks of the
	construct that has been built so far.

	The algorithm proceeds like this: first, it implants each motif in the
	middle of each sequence and keeps the one that achieves the best
	improvement. Then, each motif is implanted between the left edge of the
	motif minus spacing and the right edge of the motif plus spacing (by default
	24 more nucleotides) and each position in that span (24 + orig motif length)
	are considered. This allows subsequent motifs to edit parts of previously
	implanted motifs while still significantly restricting the search space.

	This method is useful when you want to generally know what set of motifs
	and their other properties achieve your desired goal, without considering a
	specific sequence. For instance, if you train a model to predict
	accessibility and then want to design accessible regions generally, this
	approach may be more appropriate than `greedy_substitution`.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model to use for making predictions. The model must return a
		single tensor of shape (-1, n, ...), where n is the number of outputs;
		wrap a model that returns several tensors. It can take in any number of
		inputs, and the additional ones must be specified in the `args`
		parameter.

	X: torch.tensor, shape=(1, len(alphabet), length), or PackedSequence
		A one-hot encoded sequence to use as the base for design. This must be
		a single sequence and has the first dimension for broadcasting reasons.
		A PackedSequence of background sequences stays packed while motifs are
		substituted into it and predictions are made, and the designed
		sequence is returned packed.

	y: torch.Tensor or list
		A tensor, or a list of numbers, providing the desired output from the
		model. The type and shape must be compatible with the provided loss
		function and comparable to the output from `model`, i.e., a shape of
		(1, n) where n is the number of outputs from the model. The
		first dimension is 1 to make broadcasting work correctly.

	motifs: list of strings
		A list of strings where each string is a motif that can be inserted into
		the sequence. These strings will be one-hot encoded according to the
		provided alphabet, and an N keeps the base already at its position, as
		in `ersatz.substitute`.

	loss: function, optional
		This function must take in `y` and `y_hat` where `y` is the desired
		output from the model and `y_hat` is the current prediction from the
		model given the substitutions. By default, this is the 
		torch.nn.MSELoss().

	reverse_complement: bool, optional
		Whether to augment the provided list of motifs with their reverse
		complements. This will double the runtime. Default is True.

	max_spacing: int, optional
		The maximum spacing on either side of the existing construct at which a
		new motif can be implanted. Each iteration considers positions in a
		window extending `max_spacing` nucleotides past the current left and
		right flanks of the construct, or to the end of the sequence where that
		is nearer. Default is 12.

	output_mask: torch.Tensor or None, optional
		A mask on the outputs from the model to consider. True means to include
		the outputs in the loss, False means to exclude those outputs from the
		loss. If None, use all outputs. Default is None.

	tol: float, optional
		A threshold on the amount of improvement necessary according to loss,
		where the procedure will stop once the improvement is below. Default
		is 1e-3.

	max_iter: int, optional
		The maximum number of iterations to run before terminating the
		procedure. Set to -1 for no limit. Default is -1.

	args: tuple or list or None, optional
		An optional set of additional arguments to pass into the model. If
		provided, each element in the tuple or list is one input to the model
		and the element must be formatted to be the same batch size as `X`. If
		None, no additional arguments are passed into the forward function.
		Default is None.

	alphabet : list or tuple, optional
		A pre-defined alphabet where the ordering of the symbols is the same
		as the index into the returned tensor, i.e., for the alphabet ['A', 'B']
		the returned tensor will have a 1 at index 0 if the character was 'A'.
		The motifs and the returned sequence are one-hot encoded with it,
		and a character of a motif that is in neither the alphabet nor N
		raises a ValueError. A PackedSequence `X` must have this alphabet,
		where T and U are the same base, or a ValueError is raised. Default is
		['A', 'C', 'G', 'T'].

	batch_size: int, optional
		The number of examples to make predictions for at a time. On CUDA a batch
		can hold the sequences of several candidates. Default is 32.

	device: str or torch.device or None, optional
		The device to move the model and batches to when making predictions. If
		None, use CUDA when available and fall back to CPU otherwise. Default
		is None.

	verbose: bool, optional
		Whether to display a progress bar during predictions. Default is False.


	Returns
	-------
	X: torch.Tensor, shape=(len(alphabet), length)
		The designed construct.
	"""

	tic = time.time()
	iteration = 0

	y = _cast_as_tensor(y)
	if y.ndim == 1:
		y = y.unsqueeze(0)

	_check_alphabet(X, alphabet)
	packed = isinstance(X, PackedSequence)
	packed_alphabet = X.alphabet if packed else None
	if not packed:
		X = torch.clone(X)

	y_orig = predict(model, X, args=args, batch_size=batch_size, device=device, 
		verbose=False)

	if reverse_complement:
		motifs = motifs + [rc(motif) for motif in motifs]

	motifs_ohe = [one_hot_encode(motif, alphabet=alphabet, 
		allow_N=True).unsqueeze(0) for motif in motifs]

	if output_mask is None:
		output_mask = torch.ones(y_orig.shape[1], dtype=bool)

	loss_prev = loss(torch.zeros_like(y[:, output_mask]), 
		y[:, output_mask]).mean()
	loss_orig = loss_prev

	if verbose:
		print(("Iteration 0 -- Loss: {:4.4}, Improvement: N/A, Idx: N/A, " +
			"Time (s): 0s").format(loss_prev, time.time() - tic))


	left_flank = X.shape[-1] // 2
	right_flank = X.shape[-1] // 2

	chosen_motifs = []
	chosen_pos = []

	# On CUDA, each call to predict gets as many candidates as fit in one batch.
	# A larger batch is not faster on every CPU model.
	device = _resolve_device(device)
	n = X.shape[0]
	n_together = max(1, batch_size // n) if device.type == "cuda" else 1

	with _preserve_model_state(model, device):
		while True:
			if iteration == max_iter:
				break

			tic = time.time()
			best_improvement, best_motif_idx, best_pos = 0, -1, -1

			X_ = X if packed else torch.clone(X) 
			for motif, pos in zip(chosen_motifs, chosen_pos):
				X_ = substitute(X_, motif, start=pos, alphabet=alphabet)

			candidates = []
			for idx, motif_ohe in enumerate(motifs_ohe):
				last = X.shape[-1] - motif_ohe.shape[-1]
				if iteration == 0:
					lflank = min(left_flank - 1, last)
					rflank = lflank + 1
				else:
					lflank = max(left_flank - max_spacing - motif_ohe.shape[-1], 0)
					rflank = min(right_flank + max_spacing, last) + 1

				candidates.extend((idx, pos) for pos in range(lflank, rflank))

			for i in trange(0, len(candidates), n_together, disable=not verbose):
				chunk = candidates[i:i+n_together]
				Xm_ = [substitute(X_, motifs_ohe[idx], start=pos)
					for idx, pos in chunk]
				Xm_ = _cat_packed(Xm_) if packed else torch.cat(Xm_)
				args_ = None if args is None else [torch.cat([a] * len(chunk))
					for a in args]

				y_hats = predict(model, Xm_, args=args_, batch_size=batch_size,
					device=device, verbose=False)

				for (idx, pos), y_hat in zip(chunk, y_hats.split(n)):
					y_hat = y_hat - y_orig

					loss_curr = loss(
						y[:, output_mask].expand_as(y_hat[:, output_mask]), 
						y_hat[:, output_mask],
					).mean()
				
					improvement = loss_prev - loss_curr
					if improvement > best_improvement:
						best_improvement = improvement
						best_motif = motifs[idx]
						best_motif_idx = idx
						best_pos = pos
						best_loss = loss_curr

			if best_motif_idx != -1:
				chosen_motifs.append(best_motif)
				chosen_pos.append(best_pos)
				loss_prev = best_loss

				left_flank = min(left_flank, best_pos)
				right_flank = max(right_flank, best_pos + len(best_motif))

				if verbose:
					print(("Iteration {} -- Loss: {:4.4}, Improvement: {:4.4}, " + 
						"Motif Idx: {}, Pos Idx: {}, Time (s): {:4.4}").format(
							iteration+1, best_loss, best_improvement, 
							best_motif_idx, best_pos, time.time() - tic))

			if best_improvement <= tol:
				break

			iteration += 1

	Xn = ['N' for _ in range(X.shape[-1])]
	for motif, pos in zip(chosen_motifs, chosen_pos):
		for i, char in enumerate(motif):
			if char != 'N':
				Xn[pos+i] = char
	Xn = ''.join(Xn).strip("N")
	X = one_hot_encode(Xn, alphabet=alphabet)
	return PackedSequence.from_one_hot(X, packed_alphabet) if packed else X
