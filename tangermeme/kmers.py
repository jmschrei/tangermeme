# kmers.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

from __future__ import annotations

import numpy
import torch
import scipy
import numpy as np

from numba import njit, prange
import numba

from .utils import _chunk_rows
from .utils import _torch_threads
from .utils import PackedSequence

key_type = numba.types.int64
value_type = numba.types.float64


def kmers(
	X: torch.Tensor | PackedSequence,
	k: int,
	scores: torch.Tensor | None = None,
) -> scipy.sparse.csr_matrix:
	"""Extract all k-mers found in a sequence, optionally weighted by a score.

	This function will count the number of k-mers found in each sequence and
	return a feature matrix. If `score` is provided, the counts will be weighted
	by the sum of the score across the k positions where the k-mer resides. If
	`score` is not provided, the count will just be 1 for each instance of the
	k-mer in the sequence.


	Parameters
	----------
	X: torch.Tensor, shape=(-1, len(alphabet), sequence_length), or PackedSequence
		A one-hot encoded set of sequences.
		A PackedSequence is read from its character indices, without
		building its one-hot encoding, with an unknown character counted as
		the first character, as an all-zero column is.

	k: int
		The size of the k-mers to consider.

	scores: torch.Tensor, shape=(-1, sequence_length) or None, optional
		Per-position scores (e.g., attribution values) to weight each k-mer
		by. When provided, the value stored for each k-mer is the sum of the
		scores at the k positions it spans. If None, each k-mer instance
		contributes a count of 1. Default is None.


	Returns
	-------
	X_kmers: torch.Tensor, shape=(-1, n_kmers)
		A featurization where each row is an example from the original set of
		sequences and each column is a k-mer that could be in the sequence, on
		the device of `X`. The counts are made on the CPU.
	"""

	device = X.device
	if scores is not None:
		scores = scores.cpu().unsqueeze(1).type(torch.float32)
		ws = torch.ones(1, 1, k, dtype=torch.float32)
		scores = torch.nn.functional.conv1d(scores, ws)[:, 0]

	if isinstance(X, PackedSequence) and X.length >= k:
		# The index of each k-mer is the sum of its characters' indices times
		# n to the power of their offsets, as the convolution below gives,
		# counted a chunk of sequences at a time. `& 3` counts an unknown
		# character, 4, as the first, as an all-zero column is.
		n, n_kmers = 4, X.length - k + 1
		X_kmers = torch.zeros((len(X), n**k))

		step = _chunk_rows(X.length)
		for i in range(0, len(X), step):
			codes = X[i:i+step].to_codes().bitwise_and_(3)
			idxs = torch.zeros((codes.shape[0], n_kmers), dtype=torch.int64)
			for j in range(k):
				idxs.add_(codes[:, j:j+n_kmers], alpha=n ** j)

			X_kmers[i:i+step].scatter_add_(1, idxs, torch.ones(1,
				dtype=torch.float32).expand_as(idxs) if scores is None else scores[i:i+step])

		return X_kmers

	if isinstance(X, PackedSequence):
		X = X.to_one_hot()

	n = X.shape[1]

	# Torch has no integer convolution on CUDA.
	X = X.cpu().type(torch.int32)
	w = torch.arange(n).repeat(k, 1).T * n ** torch.arange(k)
	w = w[None, :, :].type(torch.int32)
	idxs = torch.nn.functional.conv1d(X, w).type(torch.int64)[:, 0]

	if scores is None:
		scores = torch.ones(1, dtype=torch.float32).expand_as(idxs)

	X_kmers = torch.zeros((idxs.shape[0], n**k))
	X_kmers.scatter_add_(1, idxs, scores)
	return X_kmers.to(device)


@njit(parallel=True)
def _fast_extract_gkmers(X, min_k, max_k, max_gap, max_len, max_entries):
	nx = X.shape[0]
	keys = np.zeros((nx, max_entries), dtype='int64')
	scores = np.zeros((nx, max_entries), dtype='float64')

	for xi in prange(nx):
		n = X.shape[1]
		gkmer_attrs = numba.typed.Dict.empty(key_type=key_type, 
			value_type=value_type)

		last_k_gkmers = []
		last_k_gkmers_attrs = []
		last_k_gkmers_hashes = []

		for i in range(n):
			base = int(X[xi, i, 1])
			attr = X[xi, i, 2]

			last_k_gkmers.append(np.array([i], dtype='int32'))
			last_k_gkmers_attrs.append(np.array([attr], dtype='float64'))
			last_k_gkmers_hashes.append(np.array([base+1], dtype='int64'))

		for k in range(2, max_k+1):
			for j in range(n):
				start_position = X[xi, j, 0]

				gkmers_ = []
				gkmer_attrs_ = []
				gkmer_hashes_ = []

				for i in range(j+1, n):
					position = X[xi, i, 0]
					base = int(X[xi, i, 1])
					attr = X[xi, i, 2]

					if (position - start_position) >= max_len:
						break

					for g in range(len(last_k_gkmers[j])):
						gkmer = last_k_gkmers[j][g]
						gkmer_attr = last_k_gkmers_attrs[j][g]
						gkmer_hash = last_k_gkmers_hashes[j][g]

						last_position = X[xi, gkmer, 0]
						if last_position >= position:
							break

						if (position - last_position) > max_gap:
							continue

						diff = int(position - last_position - 1)
						length = int(position - start_position)

						new_gkmer_hash = gkmer_hash + (base+1) * (5 ** length)
						new_gkmer_attr = gkmer_attr + attr
						
						gkmers_.append(i)
						gkmer_attrs_.append(new_gkmer_attr)
						gkmer_hashes_.append(new_gkmer_hash)

						if k >= min_k:
							gkmer_attrs[new_gkmer_hash] = gkmer_attrs.get(
								new_gkmer_hash, 0) + new_gkmer_attr / k

				if len(gkmers_) == 0:
					last_k_gkmers[j] = np.zeros(0, dtype='int32')
					last_k_gkmers_attrs[j] = np.zeros(0, dtype='float64')
					last_k_gkmers_hashes[j] = np.zeros(0, dtype='int64')
				else:
					last_k_gkmers[j] = np.array(gkmers_, dtype='int32')
					last_k_gkmers_attrs[j] = np.array(gkmer_attrs_, 
						dtype='float64')
					last_k_gkmers_hashes[j] = np.array(gkmer_hashes_, 
						dtype='int64')
		
		ny = len(gkmer_attrs)
		keys_ = np.empty(ny, dtype='int64')
		scores_ = np.empty(ny, dtype='float64')

		for i, key in enumerate(gkmer_attrs.keys()):
			keys_[i] = key
			scores_[i] = gkmer_attrs[key]

		idxs = np.argsort(-np.abs(scores_), kind='mergesort')[:max_entries]

		keys[xi, :len(idxs)] = keys_[idxs]
		scores[xi, :len(idxs)] = scores_[idxs]

	return keys, scores



def gapped_kmers(
	X: torch.Tensor | PackedSequence,
	scores: torch.Tensor | None = None,
	min_k: int = 4,
	max_k: int = 8,
	max_gap: int = 2,
	max_len: int = 10,
	max_gkmers: int = 10,
	max_pos: int | None = None,
) -> scipy.sparse.csr_matrix:
	"""Extract gapped k-mers from sequences and optionally scores.

	This function will extract the gapped k-mers from a set of sequences that
	are one-hot encoded and optionally scores for each position. Without scores,
	this function will return a sparse matrix where each row is an example,
	each column is a gapped k-mer, and the value is the count of that gapped
	k-mer in the data. With scores, the shape will be the same but the value 
	will be the sum of the scores across positions in the gapped k-mers.


	Parameters
	----------
	X: torch.Tensor, shape=(-1, len(alphabet), sequence_length), or PackedSequence
		A one-hot encoded set of sequences.
		A PackedSequence is decoded to its one-hot encoding at the start,
		since the counts take more memory than the sequences.

	scores: torch.Tensor with shape=(-1, sequence_length) or None, optional
		A corresponding set of attribution values to use. If None, return counts
		instead of sum of attribution values. Default is None.

	min_k: int, optional
		The minimum number of non-gaps in the k-mer. Default is 4.

	max_k: int, optional
		The maximum number of non-gaps in the k-mer. Default is 8.

	max_gap: int, optional
		The maximum number of gaps in the k-mer. Default is 2.

	max_len: int, optional
		The maximum length of the k-mer, as in, the total number of gaps and
		non-gap characters. Default is 10.

	max_gkmers: int, optional
		The maximum number of gapped k-mers to return per example, ranked by
		absolute score. Any gapped k-mers beyond this cap are silently
		dropped from the output sparse matrix; raise this if your example
		may contain more than 10 meaningful gapped k-mers. Default is 10.

	max_pos: int or None, optional
		If provided, only consider the top `max_pos` positions per example
		ranked by score before extracting gapped k-mers. If None, consider
		all positions. Default is None.


	Returns
	-------
	gkmers: scipy.sparse.csr_matrix
		A sparse matrix containing either counts or score sums for each kmer
		found.
	"""


	if isinstance(X, PackedSequence):
		X = X.to_one_hot()

	X_idxs = X.argmax(axis=1).cpu()
	if scores is None:
		scores = torch.ones_like(X_idxs)

	scores = scores.cpu()

	if max_pos is None:
		max_pos = X.shape[-1]

	X_scores = numpy.zeros((X.shape[0], max_pos, 3))
	for i in range(X.shape[0]):
		if scores is not None:
			score_idxs = numpy.argsort(-scores[i])[:max_pos].sort().values
		else:
			score_idxs = numpy.arange(X.shape[-1])

		X_scores[i, :, 0] = score_idxs
		X_scores[i, :, 1] = X_idxs[i, score_idxs]
		X_scores[i, :, 2] = scores[i, score_idxs]

	with _torch_threads():
		gkmers, gkmer_scores = _fast_extract_gkmers(X_scores, min_k=min_k,
			max_k=max_k, max_gap=max_gap, max_len=max_len,
			max_entries=max_gkmers)
	
	# A sequence with fewer than max_gkmers gapped k-mers leaves the rest of its
	# row 0, which is the key of no gapped k-mer.
	row_idxs, col_idxs = numpy.nonzero(gkmers)
	csr_mat = scipy.sparse.csr_matrix((gkmer_scores[row_idxs, col_idxs],
		(row_idxs, gkmers[row_idxs, col_idxs])), shape=(len(gkmers), 5**max_len))

	return csr_mat