# io.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>
# Code adapted from Alex Tseng, Avanti Shrikumar, and Ziga Avsec

from __future__ import annotations

import os
import re
import csv
import sys
import mmap
import ctypes
import warnings
import itertools

from typing import NamedTuple
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy
import torch
import pandas

import figwig
import pyfaidx

from tqdm import tqdm

from .utils import one_hot_encode  # noqa: F401, importable from here
from .utils import _one_hot_encode_rows
from .utils import _one_hot_rows_mapping
from .utils import _one_hot_encode_fasta
from .utils import _cat_packed
from .utils import _chunk_rows
from .utils import _check_one_batch_axis
from .utils import _check_packable
from .utils import _numba_threads
from .utils import _torch_threads
from .utils import characters
from .utils import PackedSequence
from .utils import TangermemeWarning

from memelite.io import read_meme as memelite_read_meme


def _load_exclusion_zones(chrom_lengths, exclusion_lists):
	if exclusion_lists is not None:
		# Initialize the exclusion zones, where overlapping loci must be removed
		exclusion_zones = {}
		for chrom, size in chrom_lengths.items():
			exclusion_zones[chrom] = numpy.zeros(size // 100 + 1, dtype='bool')

		# Fill in the exclusion zones using the provided coordinates
		exclusion_list = _interleave_loci(exclusion_lists)

		for chrom, start, end in exclusion_list.itertuples(index=False,
			name=None):
			# A region on a chromosome absent from the sequences cannot
			# overlap a locus that can be extracted.
			if chrom not in exclusion_zones:
				continue

			# Ends are exclusive, so the last base covered is end - 1 and a
			# region with end <= start covers no base.
			if end <= start:
				continue

			exclusion_zones[chrom][start // 100:(end - 1) // 100 + 1] = True
		
		return exclusion_zones


# The start of a line of a BED file that holds no interval: a track or a
# browser line, or a comment.
_BED_HEADER = r'#|(track|browser)(\s|$)'


def _read_bed(filename, cols, names):
	"""An internal function for reading columns of a BED file.

	Track and browser lines, and lines that start with #, are skipped, as
	UCSC's tools skip them. A file without them is read once. Otherwise
	pandas, which takes the number of columns from the first line, reads the
	columns of the other lines wrongly, so the file is read again without
	those lines.


	Parameters
	----------
	filename: str or os.PathLike
		The BED file, which may be compressed.

	cols: list of int
		The columns to read.

	names: list of str
		The names to give the columns.


	Returns
	-------
	df: pandas.DataFrame
		The columns of the file's intervals.
	"""

	df = pandas.read_csv(filename, sep='\t', usecols=cols, header=None,
		index_col=False, names=names)
	if not df['chrom'].astype(str).str.match(_BED_HEADER).any():
		return df

	# One row per line, blank lines included, so that a row's index is its
	# line number, which is what skiprows takes.
	lines = pandas.read_csv(filename, sep='\t', usecols=[0], header=None,
		names=['chrom'], dtype=str, skip_blank_lines=False,
		quoting=csv.QUOTE_NONE)
	skip = numpy.flatnonzero(lines['chrom'].fillna('').str.match(_BED_HEADER))

	return pandas.read_csv(filename, sep='\t', usecols=cols, header=None,
		index_col=False, names=names, skiprows=skip.tolist())


def _interleave_loci(loci, chroms=None, summits=False):
	"""An internal function for loading and processing the provided loci.

	There are two aspects that have to be considered when processing the loci.
	The first is that the user can pass in either strings containing filenames
	or pandas DataFrames. The second is that the user can pass in a single
	value or a list of values, and if a list of values the resulting dataframes
	must be interleaved.

	If a set of chromosomes is provided, each dataframe will be filtered to
	loci on those chromosomes before interleaving. If a more complicated form
	of filtering is desired, one should pre-filter the dataframes and pass those
	into this function for interleaving.

	If one wishes to center on summits, the input data must be in BED10 format
	where the 10th column (index 9 when zero-indexing) is the relative offset
	of the summit. This will adjust the start and end of the coordinates to
	be centered on the summits.


	Parameters
	----------
	loci: str, pandas.DataFrame, or list of those
		A filename to load, a pandas DataFrame in bed-format, or a list of
		either.

	chroms: list or None, optional
		A set of chromosomes to restrict the loci to. This is done before
		interleaving to ensure balance across sets of loci. If None, do not
		do filtering. Default is None.

	summits: bool, optional
		Whether to include the summits, which are the 10th column in a BED10 file,
		when loading the dataframe.


	Returns
	-------
	interleaved_loci: pandas.DataFrame
		A single pandas DataFrame that interleaves rows from each of the
		provided examples.
	"""

	if chroms is not None:
		if not isinstance(chroms, (list, tuple)):
			raise ValueError("Provided chroms must be a list.")

		chroms = [str(chrom) for chrom in chroms]

	if isinstance(loci, (str, os.PathLike, pandas.DataFrame)):
		loci = [loci]
	elif not isinstance(loci, (list, tuple)):
		raise ValueError("Provided loci must be a string or pandas " +
			"DataFrame, or a list/tuple of those.")

	###
		
	cols = [0, 1, 2] + ([9] if summits else [])
	names = ['chrom', 'start', 'end'] + (['summit'] if summits else [])

	loci_dfs = []
	for i, df in enumerate(loci):
		# Extract the relevant columns from the dataframes
		if isinstance(df, (str, os.PathLike)):
			df = _read_bed(df, cols, names)
		elif isinstance(df, pandas.DataFrame):
			df = df.iloc[:, cols].copy()
			df.columns = names
		else:
			raise ValueError("Provided loci must be a string or pandas " +
				"DataFrame, or a list/tuple of those.")

		# pandas reads chromosomes named 1, 2, ... as integers, which do not
		# match the names pyfaidx and figwig use.
		df['chrom'] = df['chrom'].astype(str)

		# If using summits, correct the coordinates to be centered on them
		if summits:
			if df.iloc[:, -1].min() < 0:
				raise ValueError("Summits cannot be negative values.")

			if ((df.iloc[:, -1] + df.iloc[:, 1]) > df.iloc[:, 2]).any():
				raise ValueError("Summit + start cannot be larger than end.")

			mid = df['start'] + df['summit']
			w = df['end'] - df['start']
			
			df['start'] = mid - w // 2
			df['end'] = mid + w // 2
			df = df.drop(columns=['summit'])
		
		# If filtering chromosomes, remove loci on unallowed chromosomes
		if chroms is not None:
			df = df[numpy.isin(df['chrom'], chroms)]

		df['idx'] = numpy.arange(len(df)) * len(loci) + i
		loci_dfs.append(df)

	loci = pandas.concat(loci_dfs)
	loci = loci.set_index("idx").sort_index().reset_index(drop=True)
	return loci


def _kept_loci(loci, chrom_lengths, exclusion_zones, left, right):
	"""An internal function for finding the loci whose windows can be read.

	A locus is kept when the union of its windows, `[mid - left, mid +
	right)` around its middle `mid = start + (end - start) // 2`, fits on its
	chromosome and does not overlap an excluded 100 bp chunk. Integer
	coordinates far inside the int64 range are checked together as int64.
	Other coordinates, such as floats, are checked one locus at a time with
	Python arithmetic.


	Parameters
	----------
	loci: pandas.DataFrame
		The loci, with columns `chrom`, `start` and `end`, on chromosomes
		that are all keys of `chrom_lengths`.

	chrom_lengths: dict
		The length of each chromosome.

	exclusion_zones: dict or None
		A boolean array per chromosome of the 100 bp chunks that are
		excluded, as returned by `_load_exclusion_zones`, or None.

	left: int
		The number of bases the windows reach left of the middle.

	right: int
		The number of bases the windows reach right of the middle.


	Returns
	-------
	idxs: numpy.ndarray, dtype=int64, shape=(n,)
		The position in `loci` of each kept locus.

	mids: numpy.ndarray, shape=(n,)
		The middle of each kept locus, as int64 for integer coordinates.
	"""

	starts, ends = loci['start'].to_numpy(), loci['end'].to_numpy()
	bound = 2 ** 40

	if (starts.dtype.kind in 'iu' and ends.dtype.kind in 'iu' and
			0 <= left + right and max(abs(left), abs(right)) < bound and
			all(-bound < int(x.min(initial=0)) and int(x.max(initial=0)) < bound
				for x in (starts, ends))):
		starts, ends = starts.astype(numpy.int64), ends.astype(numpy.int64)
		mids = starts + (ends - starts) // 2

		codes, names = pandas.factorize(loci['chrom'])
		lengths = numpy.array([chrom_lengths[name] for name in names],
			dtype=numpy.int64)[codes]

		# Does it fall off the end of a chromosome?
		keep = (mids - left >= 0) & (mids + right <= lengths)

		# Does it overlap an excluded chunk? The chromosomes' chunks are laid
		# end to end in one sorted array, and a window's chunks [s, e) hold one
		# when fewer excluded chunks come before s than before e.
		if exclusion_zones is not None:
			offsets = numpy.cumsum([0] + [len(exclusion_zones[name]) for name
				in names], dtype=numpy.int64)
			excluded = numpy.concatenate([numpy.zeros(0, dtype=numpy.int64)] +
				[numpy.flatnonzero(exclusion_zones[name]) + offsets[k]
				for k, name in enumerate(names)])

			idxs = numpy.flatnonzero(keep)
			offsets = offsets[codes[idxs]]
			s = (mids[idxs] - left) // 100 + offsets
			e = (mids[idxs] + right - 1) // 100 + 1 + offsets
			keep[idxs[numpy.searchsorted(excluded, s) <
				numpy.searchsorted(excluded, e)]] = False

		idxs = numpy.flatnonzero(keep)
		return idxs, mids[idxs]

	idxs, mids = [], []
	for i, (chrom, start, end) in enumerate(loci.values):
		mid = start + (end - start) // 2

		start = mid - left
		end = mid + right

		# Does it fall off the end of a chromosome?
		if start < 0 or end > chrom_lengths[str(chrom)]:
			continue

		if exclusion_zones is not None:
			s, e = start // 100, (end - 1) // 100 + 1
			if exclusion_zones[str(chrom)][s:e].any():
				continue

		idxs.append(i)
		mids.append(mid)

	return numpy.array(idxs, dtype=numpy.int64), numpy.array(mids)


def _load_signals(signals, name="signals"):
	"""An internal function for loading signals.

	The passed in signals must be a list but each element can be a string or
	os.PathLike, which is interpreted as the filename of a bigwig file or a
	figwig file to open with figwig, told apart by the first bytes of the
	file, a bigwig file already opened with `figwig.BigWigReader` or a figwig
	file already opened with `figwig.FigWigReader`, which are used as is, or a
	dictionary where the keys are chromosome names and the values are numpy
	arrays of values across the chromosome. The keys of a dictionary are
	coerced to strings so that they match the chromosome names of the loci.


	Parameters
	----------
	signals: list of strings, figwig readers, or dicts, or None
		A list of filenames of bigwig or figwig files, opened bigwig or figwig
		files, or dictionaries of numpy arrays.

	name: str, optional
		The parameter of `extract_loci` that `signals` is, which the error for
		an empty list names. Default is "signals".


	Returns
	-------
	_signals: list
		A list of figwig.BigWigReader objects, figwig.FigWigReader objects, or
		dictionaries of numpy arrays.
	"""

	if signals is None:
		return None

	if not isinstance(signals, (list, tuple)):
		raise ValueError("Signals must be a list or tuple, even when there " +
			"is only one.")

	if len(signals) == 0:
		raise ValueError("{} must hold at least one signal; pass None for "
			"none.".format(name))

	_signals = []
	for i, signal in enumerate(signals):
		if isinstance(signal, (str, os.PathLike)):
			path = os.fspath(signal)
			if "://" in path:
				raise ValueError("Signal {} is a URL, {}, but bigwig files are "
					"read from local paths only; download it first.".format(i,
					path))

			if figwig.is_figwig(path):
				signal = figwig.FigWigReader(path)
			else:
				signal = figwig.BigWigReader(path)
		elif isinstance(signal, (figwig.BigWigReader, figwig.FigWigReader)):
			pass
		elif not isinstance(signal, dict):
			raise ValueError("Signals must either be filenames, bigWigs " +
				"opened with figwig.BigWigReader, figwig files opened with " +
				"figwig.FigWigReader, or dictionaries.")
		elif len(signal) > 0 and not isinstance(next(iter(signal.values())),
				numpy.ndarray):
			raise ValueError("Values in dictionaries must be numpy.ndarrays.")
		else:
			signal = {str(key): value for key, value in signal.items()}

		_signals.append(signal)

	return _signals


def _signal_channels(signals):
	"""The number of channels each signal gives: one per track for a figwig
	file, which is every track a `figwig.FigWigReader` holds, and one for any
	other signal."""

	return [len(signal.tracks) if isinstance(signal, figwig.FigWigReader) else 1
		for signal in signals]


def _target_signal(signals, target_idx):
	"""The signal that gives channel `target_idx` of `signals`, alone: the
	signal itself, or, for a channel of a figwig file, a reader of that one
	track."""

	n_channels = _signal_channels(signals)
	ends = numpy.cumsum(n_channels)
	channel = target_idx % int(ends[-1])
	i = int(numpy.searchsorted(ends, channel, side='right'))
	signal = signals[i]
	if isinstance(signal, figwig.FigWigReader):
		track = signal.tracks[channel - int(ends[i]) + n_channels[i]]
		signal = figwig.FigWigReader(signal.path, verify=signal.verify,
			tracks=[track['name']])

	return signal


def _extract_locus_signal(signals, chrom, start, end):
	"""An internal function for extracting signal from a single locus.

	This function takes in a set of signals and a single locus and extracts
	the signal from each one of the loci.


	Parameters
	----------
	signals: list of dictionaries
		A list of dictionaries where the keys are chromosomes and the values
		are the signal at each position in the chromosome.

	chrom: str
		The name of the chromosome. Must be a key in the signals.

	start: int
		The starting coordinate to extract from, inclusive and base-0.

	end: int
		The ending coordinate to extract from, exclusive and base-0.


	Returns
	-------
	values: list of numpy.ndarrays, shape=(len(signals), end-start)
		The extracted signal from each of the signal files.

	Notes
	-----
	When `signal` is a dict, each `signal[chrom]` is assumed to be a 1-D
	array indexable by genomic position. Passing a `(n_tracks, length)`
	array under a single chromosome key will silently slice the first axis
	instead of positions and yield mis-shaped output; provide one signal
	dict per track in the outer `signals` list instead.
	"""

	if not isinstance(signals, (list, tuple)):
		raise ValueError("Provided signals must be in the form of a list.")

	values = []
	for i, signal in enumerate(signals):
		# A dict reads as zeros where it has no values, as a bigwig does.
		if chrom not in signal:
			warnings.warn(f"{chrom} is not in the signal dictionary. "
				"Using zeros instead.", TangermemeWarning, stacklevel=2)
			values_ = numpy.zeros(end-start, dtype=numpy.float32)
		else:
			values_ = numpy.array(signal[chrom][start:end], dtype=numpy.float32)
			if len(values_) < end - start:
				values_ = numpy.pad(values_, (0, end - start - len(values_)))

		values_ = numpy.nan_to_num(values_)
		values.append(values_)

	return values


# The start of the warning figwig gives for windows on chromosomes that a
# bigWig does not have, which `_extract_signals` replaces with its own.
_FIGWIG_ABSENT_CHROMS = r"\d+ windows are on chromosomes not in "

# The number of values of the target signal that `extract_loci` holds at once
# while it measures counts for `min_counts` and `max_counts`.
_COUNT_VALUES = 1 << 24

# The number of float32 values that `extract_loci` holds at once while it
# stores the signals in a dtype other than float32.
_CAST_VALUES = 1 << 28

# The rows each thread of the parallel cast kernels takes at a time. A call on
# fewer rows, or with one thread, runs the serial kernel directly.
_CAST_ROWS_PER_TASK = 64


# The number of blocks below which `_nan_to_num_rows` runs in the calling
# thread.
_NAN_TO_NUM_MIN_BLOCKS = 16


def _cpu_count():
	"""The number of CPUs this process may run on, which `n_jobs=-1` uses,
	as figwig counts them."""

	if hasattr(os, 'sched_getaffinity'):
		return len(os.sched_getaffinity(0))

	return os.cpu_count() or 1


def _nan_to_num_rows(values, block_size=2**20, n_jobs=1):
	"""An internal function for applying numpy.nan_to_num in place.

	The rows are processed in blocks of about `block_size` elements, so the
	masks that numpy.nan_to_num makes stay small, and a block whose values are
	all finite is skipped because numpy.nan_to_num would leave it unchanged.
	The blocks do not overlap and numpy releases the GIL while it checks and
	replaces them, so they are processed on up to `n_jobs` threads when there
	are at least _NAN_TO_NUM_MIN_BLOCKS, with the same result.


	Parameters
	----------
	values: numpy.ndarray, shape=(n, ...)
		The float32 array to modify in place.

	block_size: int, optional
		The approximate number of elements in each block. Default is 2**20.

	n_jobs: int, optional
		The largest number of threads to use. Default is 1.


	Returns
	-------
	values: numpy.ndarray, shape=(n, ...)
		The same array, with NaN replaced by zero and infinities by the
		largest finite float32 of the same sign.
	"""

	step = max(1, block_size // max(1, values[:1].size))
	blocks = range(0, len(values), step)

	def nan_to_num_block(i):
		block = values[i:i+step]
		if not numpy.isfinite(block).all():
			numpy.nan_to_num(block, copy=False)

	if n_jobs > 1 and len(blocks) >= _NAN_TO_NUM_MIN_BLOCKS:
		with ThreadPoolExecutor(min(n_jobs, len(blocks))) as pool:
			list(pool.map(nan_to_num_block, blocks))
	else:
		for i in blocks:
			nan_to_num_block(i)

	return values


def _extract_signals(signals, chroms, starts, width, n_jobs, warn=True,
	stacklevel=3):
	"""An internal function for extracting signal from many loci.

	The bigWigs opened with figwig are read together in one call on `n_jobs`
	threads, each figwig file in one call of its own on `n_jobs` threads, and
	dicts one locus at a time by `_extract_locus_signal`. A figwig file gives
	a channel for each track its reader holds, in the reader's order, and
	every other signal gives one. A locus on a chromosome that a bigWig or
	figwig file does not have is zero and gives a TangermemeWarning, as it
	does in `_extract_locus_signal`. A file that figwig does not read, such
	as one with a corrupt data block, raises figwig's ValueError.


	Parameters
	----------
	signals: list of figwig readers or dicts
		A list of signals as returned by `_load_signals`.

	chroms: numpy.ndarray of str, shape=(n,)
		The chromosome of each locus.

	starts: numpy.ndarray of int, shape=(n,)
		The start of each window, inclusive and base-0.

	width: int
		The width of every window.

	n_jobs: int
		The number of threads figwig reads with, or -1 for one per CPU.

	warn: bool, optional
		Whether to give the TangermemeWarnings for chromosomes a signal does
		not have. Default is True.

	stacklevel: int, optional
		The `stacklevel` of those warnings, which attributes them to
		`extract_loci`. Default is 3, for a call from `extract_loci`.


	Returns
	-------
	values: numpy.ndarray, dtype=float32, shape=(n, channels, width)
		The extracted signal at each locus from each of the signals, the
		channels of each signal one after another in the order of `signals`.
	"""

	if not warn:
		with warnings.catch_warnings():
			warnings.simplefilter("ignore", TangermemeWarning)
			return _extract_signals(signals, chroms, starts, width, n_jobs)

	threads = _cpu_count() if n_jobs == -1 else int(n_jobs)
	n_channels = _signal_channels(signals)
	firsts = numpy.cumsum([0] + n_channels[:-1])
	readers = [j for j, signal in enumerate(signals)
		if isinstance(signal, figwig.BigWigReader)]
	files = [j for j, signal in enumerate(signals)
		if isinstance(signal, figwig.FigWigReader)]

	if len(readers) > 0:
		with warnings.catch_warnings():
			warnings.filterwarnings("ignore", message=_FIGWIG_ABSENT_CHROMS,
				category=UserWarning)
			figwig_values = figwig.read_bigwig([signals[j] for j in readers],
				chroms, starts, width, n_jobs=n_jobs)

		_nan_to_num_rows(figwig_values, n_jobs=threads)

	# A figwig file read alone is read into the array returned.
	if len(readers) == len(signals):
		values = figwig_values
	elif len(files) == len(signals) == 1:
		values = _read_figwig(signals[0], chroms, starts, width, n_jobs,
			threads)
	else:
		values = numpy.empty((len(starts), sum(n_channels), width),
			dtype=numpy.float32)
		if len(readers) > 0:
			values[:, firsts[readers]] = figwig_values

		for j in files:
			values[:, firsts[j]:firsts[j] + n_channels[j]] = _read_figwig(
				signals[j], chroms, starts, width, n_jobs, threads)

	_warn_absent([signals[j] for j in sorted(readers + files)], chroms, starts,
		width, stacklevel)

	others = [j for j in range(len(signals)) if j not in readers and j not in
		files]
	if len(others) > 0:
		for i, (chrom, start) in enumerate(zip(chroms, starts.tolist())):
			values[i, firsts[others]] = _extract_locus_signal([signals[j] for j
				in others], str(chrom), start, start + width)

	return values


def _warn_absent(signals, chroms, starts, width, stacklevel=3):
	"""Give a TangermemeWarning for each locus on a chromosome that one of
	`signals`, figwig readers, does not have, attributed to the caller
	`stacklevel` frames up, `extract_loci`."""

	names, index = numpy.unique(chroms, return_inverse=True)
	for signal in signals:
		kind = "bigwig" if isinstance(signal, figwig.BigWigReader) else "figwig"
		has = numpy.array([name in signal.chrom_sizes for name in names], bool)
		if has.all():
			continue

		for i in numpy.nonzero(~has[index])[0]:
			warnings.warn(f"{chroms[i]} {starts[i]} {starts[i] + width} not "
				f"valid {kind} indexes. Using zeros instead.", TangermemeWarning,
				stacklevel=stacklevel)


def _read_figwig(reader, chroms, starts, width, n_jobs, threads):
	"""An internal function for reading the windows of every track a figwig
	file's reader holds, as float32 of shape (n, tracks, width): zero on a
	chromosome the file does not have, and zero for NaN values and past a
	chromosome's end, where figwig gives NaN, as for a bigwig."""

	values = reader.read(chroms, starts, width, dtype=numpy.float32,
		n_jobs=n_jobs, absent='zero')
	return _nan_to_num_rows(values, n_jobs=threads)


def _signal_dtype(dtype, name):
	"""The numpy dtype that `name`, `signal_dtype` or `in_signal_dtype` of
	`extract_loci`, asks for, which must be an integer or floating point
	dtype that torch can hold."""

	try:
		dtype = numpy.dtype(dtype)
	except TypeError:
		raise TypeError("{} must be a numpy dtype or something numpy.dtype "
			"accepts, such as numpy.uint16 or 'float16', not {!r}.".format(
			name, dtype)) from None

	if dtype.kind not in "iuf":
		raise ValueError("{} must be an integer or floating point dtype, "
			"not {}.".format(name, dtype))

	try:
		torch.from_numpy(numpy.zeros(0, dtype=dtype))
	except TypeError:
		raise TypeError("{} is {}, which torch {} cannot hold.".format(name,
			dtype, torch.__version__)) from None

	return dtype


@numba.njit(nogil=True, cache=True)
def _cast_rows(values, out, lo, hi, lo_out, hi_out, start, end):
	"""Store rows `start` to `end` of float32 `values` in integer `out`.

	A value above `hi` or below `lo`, the largest and smallest float32 in
	the range of `out`'s dtype, becomes `hi_out` or `lo_out`, the ends of the
	range, and any other value its nearest integer, ties to even. Returns
	the number of values capped and the number of others that were not
	integers.
	"""

	n_capped, n_rounded = 0, 0
	for i in range(start, end):
		for j in range(values.shape[1]):
			v = values[i, j]
			if v > hi:
				out[i, j] = hi_out
				n_capped += 1
			elif v < lo:
				out[i, j] = lo_out
				n_capped += 1
			else:
				w = numpy.rint(v)
				if w != v:
					n_rounded += 1
				out[i, j] = w

	return n_capped, n_rounded


# No signature, so that importing tangermeme does not load this and start
# numba's thread pool, which slows calls on one thread.
@numba.njit(parallel=True, cache=True)
def _cast_rows_parallel(values, out, lo, hi, lo_out, hi_out):
	"""`_cast_rows` over every row, `_CAST_ROWS_PER_TASK` rows at a time on
	numba's threads, with the same result."""

	n = values.shape[0]
	n_tasks = (n + _CAST_ROWS_PER_TASK - 1) // _CAST_ROWS_PER_TASK
	counts = numpy.zeros((n_tasks, 2), dtype=numpy.int64)
	for task in numba.prange(n_tasks):
		counts[task, 0], counts[task, 1] = _cast_rows(values, out, lo, hi,
			lo_out, hi_out, task * _CAST_ROWS_PER_TASK, min(n, (task + 1) *
			_CAST_ROWS_PER_TASK))

	return counts[:, 0].sum(), counts[:, 1].sum()


@numba.njit(nogil=True, cache=True)
def _float16_rows(values, bits, hi, start, end):
	"""Cap rows `start` to `end` of float32 `values` to [-hi, hi], the range
	of float16, in place, and count the values capped and the others that
	float16 does not hold exactly.

	`bits` is `values` viewed as uint32. A float32 inside the range is held
	exactly when the mantissa bits that float16 lacks are zero: the lowest
	13 for a float16 normal value, of magnitude at least 2**-14, and more
	below it, down to 2**-24, the smallest float16 subnormal. Zero is held
	and any other value below 2**-24 is not.
	"""

	n_capped, n_rounded = 0, 0
	for i in range(start, end):
		for j in range(values.shape[1]):
			v = values[i, j]
			if v > hi:
				values[i, j] = hi
				n_capped += 1
			elif v < -hi:
				values[i, j] = -hi
				n_capped += 1
			else:
				b = bits[i, j] & 0x7fffffff
				e = b >> 23
				if e >= 113:
					n_rounded += (b & 0x1fff) != 0
				elif e >= 103:
					n_rounded += (b & ((1 << (126 - e)) - 1)) != 0
				else:
					n_rounded += b != 0

	return n_capped, n_rounded


# No signature, so that importing tangermeme does not load this and start
# numba's thread pool, which slows calls on one thread.
@numba.njit(parallel=True, cache=True)
def _float16_rows_parallel(values, bits, hi):
	"""`_float16_rows` over every row, `_CAST_ROWS_PER_TASK` rows at a time
	on numba's threads, with the same result."""

	n = values.shape[0]
	n_tasks = (n + _CAST_ROWS_PER_TASK - 1) // _CAST_ROWS_PER_TASK
	counts = numpy.zeros((n_tasks, 2), dtype=numpy.int64)
	for task in numba.prange(n_tasks):
		counts[task, 0], counts[task, 1] = _float16_rows(values, bits, hi,
			task * _CAST_ROWS_PER_TASK, min(n, (task + 1) *
			_CAST_ROWS_PER_TASK))

	return counts[:, 0].sum(), counts[:, 1].sum()


def _cast_float16(values, out, n_jobs=1):
	"""Store float32 `values` in float16 `out`, capping each value to the
	range of float16 and rounding it to the nearest float16, ties to even.

	The values are capped and counted in one pass of `_float16_rows`, then
	converted by torch, which uses the CPU's conversion instructions and
	gives the same bits as numpy many times faster. Both run on up to
	`n_jobs` threads, which does not change the result, and torch's thread
	count is restored afterwards.


	Parameters
	----------
	values: numpy.ndarray, dtype=float32
		The finite values to store. They may be changed in place.

	out: numpy.ndarray, dtype=float16
		The array to store them in, of the same shape as `values`.

	n_jobs: int, optional
		The largest number of threads to use, or -1 for one per CPU this
		process may run on. Default is 1.


	Returns
	-------
	n_capped: int
		The number of values outside the range of float16.

	n_rounded: int
		The number of values inside the range that float16 does not hold
		exactly.
	"""

	if not out.flags.c_contiguous:
		out_ = numpy.empty(out.shape, dtype=out.dtype)
		counts = _cast_float16(values, out_, n_jobs)
		out[...] = out_
		return counts

	hi = numpy.float32(numpy.finfo(numpy.float16).max)
	values = numpy.ascontiguousarray(values).reshape(-1, values.shape[-1])
	bits = values.view(numpy.uint32)
	threads = min(_cpu_count() if n_jobs == -1 else max(1, int(n_jobs)),
		numba.config.NUMBA_NUM_THREADS)

	n = values.shape[0]
	with _torch_threads():
		if n <= _CAST_ROWS_PER_TASK or threads <= 1:
			n_capped, n_rounded = _float16_rows(values, bits, hi, 0, n)
		else:
			with _numba_threads(n_jobs):
				n_capped, n_rounded = _float16_rows_parallel(values, bits, hi)

		torch.set_num_threads(threads)
		torch.from_numpy(out.reshape(values.shape)).copy_(
			torch.from_numpy(values))

	return int(n_capped), int(n_rounded)


def _cast_signal_values(values, out, n_jobs=1):
	"""Store float32 `values` in `out`, of the same shape, in its dtype.

	A value outside the range of the dtype becomes the nearest end of the
	range, and a value inside it that the dtype cannot hold exactly becomes
	the nearest value it can hold: the nearest integer, ties to even, for an
	integer dtype, and the nearest float for a float dtype. A float dtype
	at least as wide as float32 holds every value exactly. An integer dtype
	is stored in one pass on up to `n_jobs` threads, which does not change
	the result, and float16, the one narrower float dtype, as
	`_cast_float16` stores it, which changes `values` in place.


	Parameters
	----------
	values: numpy.ndarray, dtype=float32
		The values to store, which are finite, as `_extract_signals` gives
		them. It may be changed.

	out: numpy.ndarray
		The array to store them in, of the same shape as `values`.

	n_jobs: int, optional
		The largest number of threads to use, or -1 for one per CPU this
		process may run on. Default is 1.


	Returns
	-------
	n_capped: int
		The number of values outside the range of the dtype.

	n_rounded: int
		The number of values inside the range that the dtype does not hold
		exactly.
	"""

	dtype = out.dtype
	if dtype.kind == "f" and dtype.itemsize >= values.dtype.itemsize:
		out[...] = values
		return 0, 0

	if dtype.kind == "f":
		return _cast_float16(values, out, n_jobs)

	info = numpy.iinfo(dtype)

	# The largest and smallest float32 inside the range. Every integer
	# dtype's lower end is zero or a power of two, which float32 holds.
	hi = numpy.float32(info.max)
	if int(hi) > info.max:
		hi = numpy.nextafter(hi, numpy.float32(0))

	lo = numpy.float32(info.min)

	values = numpy.ascontiguousarray(values).reshape(-1, values.shape[-1])
	out = out.reshape(-1, out.shape[-1])
	args = (values, out, lo, hi, dtype.type(info.min), dtype.type(info.max))

	n = values.shape[0]
	if n <= _CAST_ROWS_PER_TASK or min(_cpu_count() if n_jobs == -1 else
			int(n_jobs), numba.config.NUMBA_NUM_THREADS) <= 1:
		n_capped, n_rounded = _cast_rows(*args, 0, n)
	else:
		with _numba_threads(n_jobs):
			n_capped, n_rounded = _cast_rows_parallel(*args)

	return int(n_capped), int(n_rounded)


def _warn_signal_cast(name, dtype, n_capped, n_rounded):
	"""Give a TangermemeWarning when storing `name`, signals or in_signals,
	in `dtype` changed any of their values."""

	if n_capped == 0 and n_rounded == 0:
		return

	if dtype.kind == "f":
		hi = numpy.finfo(dtype).max
		lo = -hi
	else:
		lo, hi = numpy.iinfo(dtype).min, numpy.iinfo(dtype).max

	warnings.warn("The {} were stored in {}, which does not hold every "
		"value exactly: {} values outside [{}, {}] were capped to that range "
		"and {} values inside it were rounded to the nearest value {} "
		"holds.".format(name, dtype, n_capped, lo, hi, n_rounded, dtype),
		TangermemeWarning, stacklevel=3)


# The track dtypes of a figwig file whose every value float32 holds, so that
# figwig storing them in another dtype gives what storing their float32
# values would.
_FLOAT32_EXACT = ('uint8', 'int8', 'uint16', 'int16', 'float32')

# The start of the error figwig gives for NaN read into an integer dtype.
_FIGWIG_NAN = r"\d+ values read are NaN"


def _read_figwig_as(signals, chroms, starts, width, n_jobs, dtype):
	"""`_extract_signals_as` for a list of bigWigs opened with figwig or one
	figwig file whose tracks float32 holds, which figwig reads straight into
	`dtype`, or None for any other `signals` or a NaN read into an integer
	dtype, which `_extract_signals_as` reads in groups instead.

	figwig caps and rounds as `_cast_signal_values` does. Past a
	chromosome's end is zero, as is NaN, and an infinity is the largest
	finite float32 of its sign, capped and counted for float16, as
	`_extract_signals` and `_cast_signal_values` give them.
	"""

	if all(isinstance(signal, figwig.BigWigReader) for signal in signals):
		read = lambda: figwig.read_bigwig(signals, chroms, starts, width,
			n_jobs=n_jobs, oob=0.0, dtype=dtype, cast='round', return_counts=True)
	elif len(signals) == 1 and isinstance(signals[0], figwig.FigWigReader) and \
			all(track['dtype'] in _FLOAT32_EXACT for track in signals[0].tracks):
		read = lambda: signals[0].read(chroms, starts, width, dtype=dtype,
			n_jobs=n_jobs, absent='zero', cast='round', return_counts=True)
	else:
		return None

	try:
		with warnings.catch_warnings():
			warnings.filterwarnings("ignore", message=_FIGWIG_ABSENT_CHROMS,
				category=UserWarning)
			values, n_capped, n_rounded = read()
	except ValueError as error:
		if re.match(_FIGWIG_NAN, str(error)):
			return None
		raise

	if dtype.kind == "f":
		n_capped += _finite_rows(values, n_jobs)

	_warn_absent(signals, chroms, starts, width, stacklevel=4)
	return values, n_capped, n_rounded


def _finite_rows(values, n_jobs=1, block_size=2**20):
	"""Replace NaN in float `values` with zero and each infinity with the
	largest finite float32 of its sign, or of float16 for a float16 array,
	in place, in blocks on up to `n_jobs` threads; returns the number of
	infinities in a float16 array, which are capped, and otherwise 0."""

	half = values.dtype == numpy.float16
	big = numpy.finfo(numpy.float16 if half else numpy.float32).max
	flat = values.reshape(-1)
	blocks = range(0, flat.size, block_size)

	def finite_block(i):
		block = flat[i:i+block_size]
		# numpy's float16 isfinite is about ten times slower than testing for
		# the exponent bits a float16 NaN or infinity has set.
		if half:
			finite = not ((block.view(numpy.uint16) & 0x7C00) == 0x7C00).any()
		else:
			finite = numpy.isfinite(block).all()

		if finite:
			return 0
		n_inf = int(numpy.isinf(block).sum()) if half else 0
		numpy.nan_to_num(block, copy=False, posinf=big, neginf=-big)
		return n_inf

	threads = _cpu_count() if n_jobs == -1 else int(n_jobs)
	if threads > 1 and len(blocks) >= _NAN_TO_NUM_MIN_BLOCKS:
		with ThreadPoolExecutor(min(threads, len(blocks))) as pool:
			return sum(pool.map(finite_block, blocks))
	return sum(map(finite_block, blocks))


def _extract_signals_as(signals, chroms, starts, width, n_jobs, dtype):
	"""`_extract_signals`, stored in `dtype`.

	Float32, which `_extract_signals` gives, is returned as it gives it.
	bigWigs and figwig files that `_read_figwig_as` takes are read straight
	into `dtype`. Other signals are read a group of loci at a time and each
	group stored in the returned array, so the float32 values of every
	locus are never held at once.


	Returns
	-------
	values: numpy.ndarray, dtype=dtype, shape=(n, channels, width)
		The extracted signal, as `_extract_signals` returns it but in
		`dtype`, capped and rounded as `_cast_signal_values` does.

	n_capped, n_rounded: int
		As `_cast_signal_values` counts them.
	"""

	if dtype == numpy.float32:
		return _extract_signals(signals, chroms, starts, width, n_jobs,
			stacklevel=4), 0, 0

	read = _read_figwig_as(signals, chroms, starts, width, n_jobs, dtype)
	if read is not None:
		return read

	values = numpy.empty((len(starts), sum(_signal_channels(signals)), width),
		dtype=dtype)
	n_capped, n_rounded = 0, 0
	size = max(1, _CAST_VALUES // max(1, values[:1].size))
	for c in range(0, len(starts), size):
		capped, rounded = _cast_signal_values(_extract_signals(signals,
			chroms[c:c+size], starts[c:c+size], width, n_jobs, stacklevel=4),
			values[c:c+size], n_jobs=n_jobs)
		n_capped += capped
		n_rounded += rounded

	return values, n_capped, n_rounded


# The fewest windows for which `_close_map` drops a map's pages on several
# threads.
_UNMAP_MIN_WINDOWS = 2048

# The map is split into this many chunks per thread, since the pages that
# were read are not spread evenly over the file.
_UNMAP_CHUNKS_PER_JOB = 8

_MADVISE = None


def _madvise():
	"""libc's madvise, called through ctypes, or None when it is not used.

	ctypes releases the GIL during the call, whereas mmap.mmap.madvise holds
	it, so calls from several threads would run one at a time. It is only used
	on Linux, where MADV_DONTNEED on a shared file mapping drops the page table
	entries of the range and leaves the file and the pages it holds as they
	are.
	"""

	global _MADVISE
	if _MADVISE is None:
		_MADVISE = False
		if sys.platform.startswith('linux') and hasattr(mmap, 'MADV_DONTNEED'):
			try:
				madvise = ctypes.CDLL(None, use_errno=True).madvise
				madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
					ctypes.c_int]
				madvise.restype = ctypes.c_int
				_MADVISE = madvise
			except (OSError, AttributeError):
				pass

	return _MADVISE or None


def _close_map(fasta_map, address, n_windows, n_jobs=1):
	"""Close a read-only memory map of a file.

	Closing unmaps the map, and the kernel drops the page table entry of
	every page that was read, on the calling thread. When the map was read by
	at least _UNMAP_MIN_WINDOWS windows and n_jobs is above 1, those entries
	are first dropped with madvise(MADV_DONTNEED) on chunks of the map, on up
	to n_jobs threads, so that the close has almost nothing left to do. The
	file is not changed. The map is closed in every case, including when
	madvise fails or raises.


	Parameters
	----------
	fasta_map: mmap.mmap
		The map, opened with access=mmap.ACCESS_READ. Nothing may still hold
		a buffer of it.

	address: int or None
		The address of the first byte of the map, or None to close it
		directly.

	n_windows: int
		The number of windows read from the map.

	n_jobs: int, optional
		The largest number of threads to use. Default is 1.
	"""

	try:
		madvise = _madvise()
		if (madvise is not None and address is not None and n_jobs > 1 and
				n_windows >= _UNMAP_MIN_WINDOWS):
			size, page = len(fasta_map), mmap.PAGESIZE
			n_chunks = n_jobs * _UNMAP_CHUNKS_PER_JOB
			step = -(-size // (n_chunks * page)) * page
			chunks = [(address + s, min(step, size - s)) for s in range(0,
				size, step)]

			def drop(chunk):
				madvise(chunk[0], chunk[1], mmap.MADV_DONTNEED)

			try:
				with ThreadPoolExecutor(min(n_jobs, len(chunks))) as pool:
					list(pool.map(drop, chunks))
			except (OSError, RuntimeError):
				pass
	finally:
		fasta_map.close()


def _read_pyfaidx_windows(fasta, windows, alphabet, ignore, n_jobs=1):
	"""One-hot encode windows read one at a time through pyfaidx.

	`windows` yields a (chrom, start, end) triple for each window. The
	windows are read and then encoded together by `_one_hot_encode_rows`.
	When a read raises, the windows read before it are first encoded one at
	a time, so that the error raised is the one that reading and encoding
	each window in turn gives: an error from encoding an earlier window,
	otherwise the read's own error.
	"""

	seqs, error = [], None
	try:
		for chrom, start, end in windows:
			# A Fasta opened with as_raw=True returns strings rather than
			# pyfaidx.Sequence objects.
			seq = fasta[chrom][start:end]
			if not isinstance(seq, str):
				seq = seq.seq

			seqs.append(seq)
	except Exception as e:
		error = e

	if error is not None:
		for seq in seqs:
			one_hot_encode(seq.upper(), alphabet=alphabet, ignore=ignore)

		raise error

	return _one_hot_encode_rows(seqs, alphabet=alphabet, ignore=ignore,
		n_jobs=n_jobs)


def _read_fasta_windows_mmap(fasta, windows, length, alphabet, ignore,
	names=None, n_jobs=1):
	"""Encode fasta windows from a memory map of the file, or return None.

	Each window's bytes are gathered through the .fai index that pyfaidx
	read, skipping the line ends, and encoded straight into the output, on
	at most `n_jobs` threads, which does not change the result. None
	is returned, and the caller reads the windows through pyfaidx, when the
	alphabet is not ASCII, the file is compressed or cannot be mapped, the
	index describes lines that the file does not have, or a window holds a
	byte that pyfaidx would remove or decode, so that the result is always
	the one pyfaidx gives. It is also returned when a character is in both
	`alphabet` and `ignore`, so that the error is raised where reading the
	windows with pyfaidx raises it. `windows` is as in _read_fasta_windows.
	"""

	if any(char in alphabet for char in ignore):
		return None

	table = _one_hot_rows_mapping(alphabet, ignore)
	faidx = fasta.faidx
	if table is None or length <= 0 or faidx._bgzf:
		return None

	mapping, n_characters = table
	mapping = mapping.copy()
	mapping[[ord('\n'), ord('\r')]] = -3
	mapping[128:] = -3

	if names is None:
		chroms, starts = zip(*windows)
		codes, names = pandas.factorize(numpy.array(chroms, dtype=object))
	else:
		codes, starts = windows

	records = [faidx.index[name] for name in names]

	starts = numpy.array(starts, dtype=numpy.int64)
	offsets = numpy.array([r.offset for r in records], dtype=numpy.int64)[codes]
	line_bases = numpy.array([r.lenc for r in records], dtype=numpy.int64)[codes]
	line_bytes = numpy.array([r.lenb for r in records], dtype=numpy.int64)[codes]

	if (starts < 0).any() or (offsets < 0).any() or (line_bases < 1).any() or \
			(line_bytes < line_bases).any():
		return None

	try:
		fasta_map = mmap.mmap(faidx.file.fileno(), 0, access=mmap.ACCESS_READ)
	except (AttributeError, OSError, ValueError):
		return None

	X = numpy.empty((len(starts), n_characters, length), dtype=numpy.int8)
	address = None
	try:
		data = numpy.frombuffer(fasta_map, dtype=numpy.uint8)
		try:
			address = data.ctypes.data
			status = _one_hot_encode_fasta(X, data, starts, offsets,
				line_bases, line_bytes, mapping, n_jobs=n_jobs)
		finally:
			del data
	finally:
		_close_map(fasta_map, address, len(starts), n_jobs=n_jobs)

	if status == -2:
		return None

	if status >= 0:
		raise ValueError("Encountered character that is not in " +
			"`alphabet` or in `ignore`.")

	return X


def _read_fasta_windows(fasta, windows, length, alphabet, ignore,
	names=None, n_jobs=1):
	"""One-hot encode windows of a pyfaidx.Fasta opened from a path.

	`windows` holds a (chrom, start) pair for each window, each covering
	`length` bases inside its record. When `names` is given, it is instead a
	pair of int64 arrays: the index of each window's chromosome into `names`,
	and each window's start. The result is identical to reading each window
	with pyfaidx, as `_read_pyfaidx_windows` does, including its errors,
	which is what is done when the windows cannot be read from a memory map
	of the file. The windows are encoded on at most `n_jobs` threads.
	"""

	X = _read_fasta_windows_mmap(fasta, windows, length, alphabet, ignore,
		names=names, n_jobs=n_jobs)
	if X is None:
		if names is not None:
			codes, starts = windows
			windows = zip(numpy.array(names, dtype=object)[codes].tolist(),
				starts.tolist())

		X = _read_pyfaidx_windows(fasta, ((chrom, start, start + length)
			for chrom, start in windows), alphabet, ignore, n_jobs=n_jobs)

	return X


def extract_loci(
	loci: str | os.PathLike | pandas.DataFrame | list,
	sequences: str | os.PathLike | pyfaidx.Fasta | dict,
	signals: list | None = None,
	in_signals: list | None = None,
	chroms: list[str] | None = None,
	in_window: int = 2114,
	out_window: int = 1000,
	max_jitter: int = 0,
	min_counts: float | None = None,
	max_counts: float | None = None,
	target_idx: int = 0,
	n_loci: int | None = None,
	summits: bool = False,
	alphabet: list[str] | tuple[str, ...] = ['A', 'C', 'G', 'T'],
	ignore: list[str] = ['N'],
	exclusion_lists: str | os.PathLike | pandas.DataFrame | list | None = None,
	return_mask: bool = False,
	verbose: bool = False,
	n_jobs: int = 4,
	return_packed: bool = False,
	signal_dtype: numpy.dtype | type | str = numpy.float32,
	in_signal_dtype: numpy.dtype | type | str = numpy.float32,
) -> torch.Tensor | PackedSequence | list[torch.Tensor | PackedSequence]:
	"""Extract sequence and signal information for each provided locus.

	This function will take in a set of loci, sequences, and optionally signals,
	and return the sequences and signals at each of the loci. Each of these
	parameters can be a filename, which is loaded internally, or an appropriate
	Python object (see below for details). The nomenclature `in/out` refers to
	the expected inputs and outputs of the downstream machine learning model,
	not this function.

	For each locus a sequence window of size `in_window` will be extracted from
	the sequences file and each of the `in_signals` files if provided, and
	a window of size `out_window` will be extracted from each of the `signals`
	files if provided. These windows are centered at the middle of the provided
	regions but will all be of the same size, regardless of the size of the peak.
	The middle of a locus is `mid = start + (end - start) // 2`, and a window
	of size `w` covers `[mid - w // 2, mid + w // 2 + w % 2)`, so an odd window
	reaches one base further to the right than to the left.

	If `max_jitter` is provided, it will expand the windows for both the input
	and output. The results are not actually jittered, but this expanded window
	allows for downstream data generators to create jittered data while
	reducing the memory footprint of the returned data.

	There are a few reasons that the returned elements may not match one-to-one
	with the provided loci:

		- (1) If the input window, or the output window when `signals` is
		  given, falls off either end of its chromosome after accounting for
		  jitter, the locus will be removed.

		- (2) If any of the loci fall on chromosomes not in a provided list,
		  they will be removed.

		- (3) If min_counts or max_counts are specified and the locus has a
		  number of counts not in those boundaries, the locus will be removed.

		- (4) If the windows overlap an exclusion region, as described below,
		  the locus will be removed.

	If exclusion lists are provided, they will be used to filter out loci that
	fall in 100bp chunks that also include any of the regions in any of the
	exclusion lists. Ends are exclusive for both the regions and the windows.
	For example, if one of the exclusion lists has an element that is

		chr7    108    234

	loci will be removed if any of their bp fall within chr7 100 300, and an
	element `chr7 100 200` removes loci with any bp in chr7 100 200 but not
	those starting at 200. Regions with `end <= start` cover no bp, and regions
	on chromosomes that are not in `sequences` are ignored.

	A ValueError is raised when a locus is on a chromosome that is not in
	`sequences`, since this usually means that the chromosome names of the
	loci and the sequences do not match, and when no loci remain after
	filtering. Use `chroms` to restrict the loci to the chromosomes in
	`sequences`.


	Parameters
	----------
	loci: str, os.PathLike, pandas.DataFrame, or list/tuple of such
		Either the path to a bed file or a pandas DataFrame object containing
		three columns: the chromosome, the start, and the end, of each locus
		to train on. The three columns are taken positionally regardless of
		what they are named, and the chromosome column is coerced to a string
		so that it matches the record names used by the sequences. The track
		and browser lines of a bed file, and its lines that start with #, are
		skipped. Alternatively, a list or tuple of paths/DataFrames where the
		intention is to train on the interleaved concatenation, i.e., when you
		want to train on peaks and negatives.

	sequences: str, os.PathLike, pyfaidx.Fasta, or dictionary
		Either the path to a fasta file to read from, a pyfaidx.Fasta object,
		or a dictionary where the keys are the unique set of chromosomes and
		the values are one-hot encoded sequences of shape (len(alphabet),
		chromosome length) as numpy arrays, memory maps, or torch tensors. A
		fasta file opened from a path is closed before returning; a
		pyfaidx.Fasta object is left open. A fasta file given as a path is
		read through the .fai index that pyfaidx reads or builds. The keys of
		a dictionary are coerced to strings, and the returned sequences have
		the dtype of its values.

	signals: list or None, optional
		A list whose elements are each a path to a bigwig file or a figwig
		file (.fw), a bigwig file already opened with `figwig.BigWigReader`, a
		figwig file already opened with `figwig.FigWigReader`, or a dictionary
		where the keys are chromosomes and the values are numpy arrays or
		memory maps of the signal across each chromosome. A figwig file gives
		one channel for each of its tracks, in the file's order; to use some
		of its tracks, or another order, pass `figwig.FigWigReader(path,
		tracks=[...])`, which gives a channel for each track it holds. Every
		other element gives one channel. The keys of a dictionary are coerced
		to strings. A chromosome missing from a bigwig, a figwig file or a
		dictionary gives zeros and a TangermemeWarning, positions past the end
		of the chromosome or array give zeros, NaN values become zero, and
		infinities become the largest finite float32 of the same sign. The
		bigwig and figwig files are read by figwig on `n_jobs` threads, and
		a path is told to be a figwig file by its first bytes rather than its
		extension. Only local files are read, so a URL raises a ValueError,
		and a file figwig does not read, such as a bigBed or a bigwig with
		unsorted or overlapping intervals, raises figwig's error. If None, no
		signal tensor is returned, and an empty list raises a ValueError.
		Default is None.

	in_signals: list or None, optional
		The same as `signals`, but extracted using the input window rather
		than the output window. If None, no tensor is returned. Default is
		None.

	chroms: list or None, optional
		A set of chromosomes to extract loci from. Loci in other chromosomes
		in the locus file are ignored. Entries are coerced to strings, so
		`[1, 2]` and `['1', '2']` are equivalent. If None, all loci are
		used. Default is None.

	in_window: int, optional
		The input window size. Default is 2114.

	out_window: int, optional
		The output window size, used only for `signals`. When `signals` is
		None it has no effect, including on which loci fit on their
		chromosomes. Default is 1000.

	max_jitter: int, optional
		The maximum amount of jitter to add, in either direction, to the
		midpoints that are passed in. Default is 0.

	min_counts: float or None, optional
		The minimum number of counts, summed across the output window of
		signal channel `target_idx`, needed to be kept. A locus with exactly
		this many counts is kept. Requires `signals`. If None, no minimum.
		Default is None.

	max_counts: float or None, optional
		The maximum number of counts, summed across the output window of
		signal channel `target_idx`, needed to be kept. A locus with exactly
		this many counts is kept. Requires `signals`. If None, no maximum.
		Default is None.

	target_idx: int, optional
		When specifying `min_counts` or `max_counts`, the index of the single
		signal channel to use when determining if a region has a number of
		counts in that range: the index into the second dimension of the
		returned signals, which is the index into `signals` when each of them
		gives one channel, and counts each track of a figwig file. Negative
		values index from the end, and a value out of range raises a
		ValueError. Default is 0.

	n_loci: int or None, optional
		A cap on the number of loci to return, which must be at least 1. Note
		that this is not the number of loci that are considered. The
		difference is that some loci may be filtered out for various reasons,
		and those are not counted towards the total. If None, no cap. Default
		is None.

	summits: bool, optional
		Whether to return a region centered around the summit instead of the center
		between the start and end. If True, it will add the 10th column (index 9)
		to the start to get the center of the window, and so the data must be in 
		narrowPeak format.

	alphabet : list, tuple, or str
		A pre-defined alphabet where the ordering of the symbols is the same
		as the index into the returned tensor, i.e., for the alphabet ['A', 'B']
		the returned tensor will have a 1 at index 0 if the character was 'A'.
		The fasta sequence is upper-cased before encoding. A character that is
		in neither `alphabet` nor `ignore` raises a ValueError, as does a
		character of `alphabet` that is not ASCII. Only used when `sequences`
		is a fasta file. Default is ['A', 'C', 'G', 'T'].

	ignore: list, optional
		A list of characters to ignore in the sequence, meaning that no bits
		are set to 1 in the returned one-hot encoding. Put another way, the
		sum across characters is equal to 1 for all positions except those
		where the original sequence is in this list. Every character of
		`ignore` must be ASCII, as in `alphabet`. Default is ['N'].

	exclusion_lists: str, os.PathLike, pandas.DataFrame, list, or None, optional
		Regions where overlapping loci should be filtered out, given either as a
		filename to a BED-formatted file, a pandas DataFrame in bed-format, or a
		list of either. If None, no filtering is performed based on exclusion
		zones. Default is None.

	return_mask: bool, optional
		Whether to return a tensor with one entry for each locus remaining after
		filtering by `chroms`, in the interleaved order, which is False when the
		locus was removed for any other reason or was not reached before the
		`n_loci` cap. Default is False.

	verbose: bool, optional
		Whether to display a progress bar while loading the sequences of the
		kept loci. The windows of a fasta file given as a path are read
		together, so its bar fills in one step. Default is False.

	n_jobs: int, optional
		The number of threads that figwig reads the bigwig files given as
		paths with, and that the sequences of a fasta file are read and
		one-hot encoded with, or -1 for one per CPU. The encoding threads are
		also capped by numba's NUMBA_NUM_THREADS. The returned values do not
		depend on it. Default is 4.

	return_packed: bool, optional
		Whether to return the sequences as a PackedSequence rather than a
		one-hot encoding. The windows are read and packed a chunk at a time,
		so the one-hot encoding of all of them is never held. Needs an
		alphabet of four characters, and the characters in `ignore` become
		unknown characters. The signals are returned as they are otherwise.
		Default is False.

	signal_dtype: numpy dtype or str, optional
		The dtype the signals are returned in: any integer or floating point
		dtype, given as anything `numpy.dtype` accepts, that torch can hold.
		The values are read as float32, as described under `signals`, and
		then stored in this dtype. A value outside the dtype's range becomes
		the nearest end of the range, and a value inside it that the dtype
		does not hold exactly becomes the nearest value it holds: the nearest
		integer, ties to even, for an integer dtype, and the nearest float
		for a float dtype. When any value is changed, a TangermemeWarning
		gives the number capped and the number rounded. Read counts, which
		are whole numbers of at least zero, are held exactly by numpy.uint16
		up to 65,535 in half the memory of float32. bigWigs, and a figwig
		file whose tracks float32 holds exactly, are read by figwig straight
		into this dtype; other signals are read and stored a group of loci
		at a time, so the float32 values of every locus are not held at once.
		`min_counts` and `max_counts` are measured on the values as read, so
		the same loci are kept whatever the dtype. Default is numpy.float32,
		which returns the values as read.

	in_signal_dtype: numpy dtype or str, optional
		The same as `signal_dtype`, for the `in_signals`. Default is
		numpy.float32.

	Returns
	-------
	seqs: torch.tensor, shape=(n, len(alphabet), in_window+2*max_jitter)
		The extracted sequences in the same order as the loci in the locus
		file after optional filtering by chromosome, as a contiguous tensor of
		dtype int8, or of the dtype of the values of `sequences` when it is a
		dictionary, or as a PackedSequence under `return_packed`.

	signals: torch.tensor, shape=(n, channels, out_window+2*max_jitter)
		The extracted signals where the first dimension is in the same order
		as loci in the locus file after optional filtering by chromosome and
		the second dimension is in the same order as the list of signal files,
		with a channel for each track of a figwig file and one for each other
		signal, of dtype `signal_dtype`. If no signal files are given, this
		is not returned.

	in_signals: torch.tensor, shape=(n, channels, in_window+2*max_jitter)
		The extracted in signals where the first dimension is in the same order
		as loci in the locus file after optional filtering by chromosome and
		the second dimension is in the same order as the list of in signal files,
		with channels as for `signals`, of dtype `in_signal_dtype`. If no in
		signal files are given, this is not returned.

	kept_mask: torch.tensor, shape=(n0,), dtype=bool
		A boolean vector of length equal to the number of peaks remaining after
		filtering by `chroms`, with entries being True if they were kept and
		False if they were filtered out. Applying this mask to the complete set
		of interleaved peaks will yield the returned values. Only returned if
		`return_mask=True`.

	Raises
	------
	ValueError
		If a locus is on a chromosome that is not in `sequences`, if no loci
		remain after filtering, if `min_counts` or `max_counts` is given
		without `signals`, if `target_idx` is out of range, if `n_loci` is
		less than 1, if `n_jobs` is less than 1 and not -1, if `signals` or
		`in_signals` is an empty list, or if `signal_dtype` or
		`in_signal_dtype` is not an integer or floating point dtype.

	TypeError
		If `n_jobs` is not an integer, or if `signal_dtype` or
		`in_signal_dtype` is not a dtype or is one torch cannot hold.
	"""

	if n_loci is not None and n_loci < 1:
		raise ValueError("n_loci must be at least 1 or None.")

	_check_packable(return_packed, len(alphabet), "the alphabet")

	if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, numpy.integer)):
		raise TypeError("n_jobs must be an integer.")

	if n_jobs != -1 and n_jobs < 1:
		raise ValueError("n_jobs must be at least 1, or -1 for one thread " +
			"per CPU.")

	signal_dtype = _signal_dtype(signal_dtype, "signal_dtype")
	in_signal_dtype = _signal_dtype(in_signal_dtype, "in_signal_dtype")

	signals = _load_signals(signals)
	in_signals = _load_signals(in_signals, "in_signals")

	if min_counts is not None or max_counts is not None:
		if signals is None:
			raise ValueError("min_counts and max_counts are measured on " +
				"signals, so signals must be provided.")

		n_channels = sum(_signal_channels(signals))
		if not -n_channels <= target_idx < n_channels:
			raise ValueError("target_idx {} is out of range for {} signal "
				"channels.".format(target_idx, n_channels))

	in_width, out_width = in_window // 2, out_window // 2
	out_extra = out_window % 2
	if signals is None:
		out_width, out_extra = 0, 0

	# Extract the length of each chromosome
	chrom_lengths = {}
	opened_fasta = False
	if isinstance(sequences, (str, os.PathLike)):
		sequences = pyfaidx.Fasta(os.fspath(sequences))
		opened_fasta = True
		for key, value in sequences.items():
			chrom_lengths[str(key)] = len(value)
	elif isinstance(sequences, pyfaidx.Fasta):
		for key, value in sequences.items():
			chrom_lengths[str(key)] = len(value)
	else:
		sequences = {str(key): value for key, value in sequences.items()}
		for key, value in sequences.items():
			chrom_lengths[key] = value.shape[-1]


	# Create the exclusion zones from the exclusion lists, if provided
	exclusion_zones = _load_exclusion_zones(chrom_lengths, exclusion_lists)

	# Load the loci
	loci = _interleave_loci(loci, chroms, summits=summits)

	missing = sorted(set(loci['chrom']) - set(chrom_lengths))
	if len(missing) > 0:
		if opened_fasta:
			sequences.close()

		raise ValueError("Loci are on chromosomes that are not in the " +
			"sequences: {}. Pass `chroms` to select the chromosomes to use."
			.format(", ".join(missing)))

	desc = "Loading Loci"
	d = not verbose

	# The union of the windows is [mid - left, mid + right); an odd window
	# reaches one base further right than left.
	left = max(in_width, out_width) + max_jitter
	right = max(in_width + in_window % 2, out_width + out_extra) + max_jitter

	idxs, mids = _kept_loci(loci, chrom_lengths, exclusion_zones, left, right)
	loci_chroms = loci['chrom'].values[idxs].astype(str)

	out_start = out_width + max_jitter
	out_length = out_window + 2 * max_jitter

	# Counts are measured on groups of loci so that the windows held stay
	# small, on the target alone and without warnings, comparing each sum as
	# a float32. Every signal is then read at the loci examined, which gives
	# the warnings for chromosomes a signal lacks, and kept at the kept loci.
	signals_ = None
	n_capped, n_rounded = 0, 0
	if min_counts is not None or max_counts is not None:
		target = _target_signal(signals, target_idx)
		keep, kept_values = [], []
		size = max(1, _COUNT_VALUES // out_length)
		for c in range(0, len(idxs), size):
			starts = mids[c:c+size] - out_start
			counts = _extract_signals([target],
				loci_chroms[c:c+size], starts, out_length, n_jobs,
				warn=False)[:, 0].sum(axis=1)

			kept, n_examined = [], len(counts)
			for k, count in enumerate(counts):
				if min_counts is not None and count < min_counts:
					continue

				if max_counts is not None and count > max_counts:
					continue

				kept.append(k)
				if n_loci is not None and len(keep) + len(kept) == n_loci:
					n_examined = k + 1
					break

			values = _extract_signals(signals, loci_chroms[c:c+n_examined],
				starts[:n_examined], out_length, n_jobs)[kept]
			if signal_dtype != numpy.float32:
				values_ = numpy.empty(values.shape, dtype=signal_dtype)
				capped, rounded = _cast_signal_values(values, values_,
					n_jobs=n_jobs)
				n_capped += capped
				n_rounded += rounded
				values = values_

			kept_values.append(values)
			keep.extend(c + k for k in kept)

			if n_loci is not None and len(keep) == n_loci:
				break

		keep = numpy.array(keep, dtype=numpy.int64)
		idxs, mids, loci_chroms = idxs[keep], mids[keep], loci_chroms[keep]

		# Copied group by group, so that the values are not held twice.
		signals_ = numpy.empty((len(keep), sum(_signal_channels(signals)),
			out_length), dtype=signal_dtype)
		k = 0
		while kept_values:
			values = kept_values.pop(0)
			signals_[k:k+len(values)] = values
			k += len(values)

	if n_loci is not None:
		idxs, mids = idxs[:n_loci], mids[:n_loci]
		loci_chroms = loci_chroms[:n_loci]

	if len(idxs) == 0:
		if opened_fasta:
			sequences.close()

		raise ValueError("No loci remain after filtering. Loci are removed " +
			"when they are not on a chromosome in `chroms`, when their windows " +
			"run off the end of a chromosome, when they overlap an exclusion " +
			"region, or when their counts fall outside min_counts/max_counts.")

	# Extract a window of signal using the output size
	if signals is not None and signals_ is None:
		signals_, n_capped, n_rounded = _extract_signals_as(signals,
			loci_chroms, mids - out_start, out_length, n_jobs, signal_dtype)

	if signals is not None:
		_warn_signal_cast("signals", signal_dtype, n_capped, n_rounded)

	# Extract a window of signal using the input size
	if in_signals is not None:
		in_signals_, n_capped, n_rounded = _extract_signals_as(in_signals,
			loci_chroms, mids - in_width - max_jitter, in_window + 2 *
			max_jitter, n_jobs, in_signal_dtype)
		_warn_signal_cast("in_signals", in_signal_dtype, n_capped,
			n_rounded)

	# Extract a window of sequence using the input size
	threads = _cpu_count() if n_jobs == -1 else int(n_jobs)
	width = in_window + 2 * max_jitter

	step = len(mids)
	if return_packed:
		step = _chunk_rows(width)

	def pack(seqs):
		return PackedSequence.from_one_hot(torch.from_numpy(seqs), tuple(
			alphabet))

	try:
		if opened_fasta and mids.dtype == numpy.int64:
			codes, names = pandas.factorize(loci_chroms)
			names = [str(name) for name in names]
			starts = mids - in_width - max_jitter

			chunks = []
			with tqdm(total=len(mids), disable=d, desc=desc) as progress:
				for c in range(0, len(mids), step):
					seqs = _read_fasta_windows(sequences, (codes[c:c+step],
						starts[c:c+step]), width, alphabet, ignore, names=names,
						n_jobs=threads)
					chunks.append(pack(seqs) if return_packed else seqs)
					progress.update(len(seqs))
		else:
			windows = ((str(chrom), mid - in_width - max_jitter, mid + in_width
				+ max_jitter + (in_window % 2)) for chrom, mid in tqdm(zip(
				loci_chroms, mids.tolist()), total=len(mids), disable=d,
				desc=desc))

			chunks = []
			for c in range(0, len(mids), step):
				windows_ = itertools.islice(windows, step)

				# numpy.stack keeps its inputs' layout, so slices of
				# Fortran-ordered arrays stack into a non-contiguous array.
				if isinstance(sequences, dict):
					seqs = numpy.ascontiguousarray(numpy.stack([sequences[
						chrom][:, start:end] for chrom, start, end in windows_]))
				else:
					seqs = _read_pyfaidx_windows(sequences, windows_, alphabet,
						ignore, n_jobs=threads)

				chunks.append(pack(seqs) if return_packed else seqs)
	finally:
		if opened_fasta:
			sequences.close()

	# Figure out how to format the outputs depending on the provided parameters.
	seqs = _cat_packed(chunks) if return_packed else torch.from_numpy(chunks[0])
	y_return = [seqs]

	if signals is not None:
		y_return.append(torch.from_numpy(signals_))

	if in_signals is not None:
		y_return.append(torch.from_numpy(in_signals_))
		
	if return_mask:
		kept_mask = numpy.zeros(len(loci), dtype=bool)
		kept_mask[idxs] = True
		y_return.append(torch.from_numpy(kept_mask))

	return y_return[0] if len(y_return) == 1 else y_return


def _fasta_characters(X_seq, alphabet):
	"""The characters of one sequence, with N for an all-zero column.

	A sequence without one goes through `characters` alone. An
	all-zero column is a tie, on which `characters` raises; the sequence is
	then written with N at each all-zero column when no other column is
	tied, and the error is raised again otherwise.
	"""

	try:
		return characters(X_seq, alphabet=alphabet)
	except ValueError:
		if (not isinstance(X_seq, torch.Tensor) or X_seq.ndim != 2 or
				X_seq.shape[0] != len(alphabet) or
				X_seq.dtype == torch.bfloat16):
			raise

		X_seq = X_seq.numpy(force=True)
		is_N = (X_seq == 0).all(axis=0)
		n_max = (X_seq == X_seq.max(axis=0, keepdims=True)).sum(axis=0)
		if not is_N.any() or (n_max[~is_N] > 1).any():
			raise

		X_chars = numpy.array(alphabet)[X_seq.argmax(axis=0)]
		X_chars[is_N] = 'N'
		return ''.join(X_chars)


def one_hot_to_fasta(
	X: torch.Tensor | numpy.ndarray | PackedSequence,
	filename: str,
	mode: str = 'w',
	headers: list[str] | None = None,
	alphabet: list[str] = ['A', 'C', 'G', 'T'],
) -> None:
	"""Write out one-hot encoded sequences to a FASTA file.

	This function will take a set of one-hot encoded sequences and convert them
	to characters and write them out in FASTA format. If headers are provided
	for each sequence, these are used, otherwise the numeric index is used.


	Parameters
	----------
	X: torch.Tensor or numpy.ndarray, shape=(-1, len(alphabet), length), or PackedSequence
		A set of one-hot encoded sequences to write out. A position whose
		column is all zeros, such as an unknown character, is written as N.
		A position whose largest value is tied between characters raises a
		ValueError.
		A PackedSequence with one batch axis is written from its character
		indices with its own alphabet, a chunk of sequences at a time, and its
		unknown characters as N.

	filename: str
		The path to the FASTA file to write to.

	mode: str, optional
		The file mode to open `filename` with, e.g. 'w' to overwrite or 'a' to
		append. Default is 'w'.

	headers: list of str or None, optional
		A list of one header per sequence in `X`. If None, the numeric index of
		each sequence is used as its header. Default is None.

	alphabet: list or tuple, optional
		A pre-defined alphabet where the ordering of the symbols is the same as
		the index into the one-hot encoding. Default is ['A', 'C', 'G', 'T'].
	"""
	
	if isinstance(X, numpy.ndarray):
		X = torch.from_numpy(numpy.ascontiguousarray(X))

	if isinstance(X, PackedSequence):
		_check_one_batch_axis(X)
		chars = numpy.frombuffer((''.join(X.alphabet) + 'N').encode('ascii'),
			dtype=numpy.uint8)
		step = _chunk_rows(X.length)
		sequences = (chars[codes].tobytes().decode('ascii') for start in range(
			0, len(X), step) for codes in X[start:start+step].to_codes().numpy())
	else:
		sequences = (_fasta_characters(X_seq, alphabet) for X_seq in X)

	with open(filename, mode=mode) as outfile:
		for i, X_chars in enumerate(sequences):
			
			if headers is None:
				outfile.write("> {}\n".format(i))
			else:
				outfile.write("> {}\n".format(headers[i]))
			
			for start in range(0, len(X_chars), 80):
				outfile.write(X_chars[start:start+80] + "\n")
				
			outfile.write("\n")


def read_meme(filename: str, n_motifs: int | None = None) -> dict[str, torch.Tensor]:
	"""Read a MEME file and return a dictionary of PWMs.

	This method takes in the filename of a MEME-formatted file to read in
	and returns a dictionary of the PWMs where the keys are the metadata
	line and the values are the PWMs.

	This function is a wrapper around the memelite one, except that it returns
	torch tensors instead of numpy arrays.


	Parameters
	----------
	filename: str
		The filename of the MEME-formatted file to read in.

	n_motifs: int or None, optional
		If provided, stop reading after this many motifs have been parsed. If
		None, read all motifs in the file. Default is None.


	Returns
	-------
	motifs: dict
		A dictionary of the motifs in the MEME file.
	"""

	motifs = memelite_read_meme(filename, n_motifs=n_motifs)
	motifs = {name: torch.from_numpy(pwm) for name, pwm in motifs.items()}
	return motifs


def read_vcf(filename: str) -> pandas.DataFrame:
	"""Read a VCF file into a pandas DataFrame

	This function takes in the name of a file that is VCF formatted and returns
	a pandas DataFrame with the comments, the lines that start with `#`, filtered
	out. This will only return the first 9 columns (CHROM, POS, ID, REF, ALT,
	QUAL, FILTER, INFO, FORMAT); any per-sample genotype columns past column 9
	are silently dropped. A VCF without genotypes has no FORMAT column, and its
	FORMAT is NaN in every row, so the columns returned are always the same.

	Compressed VCFs are read transparently when the filename extension gives the
	compression: `.vcf.bgz` is read as gzip, and pandas detects the others, such
	as `.vcf.gz`. BCF (binary VCF) files are NOT supported by this function.


	Parameters
	----------
	filename: str
		The path to the VCF-formatted file to read in. May be plain `.vcf` or
		gzip-compressed `.vcf.gz` or `.vcf.bgz`.


	Returns
	-------
	vcf: pandas.DataFrame
		A pandas DataFrame containing the rows, with columns CHROM, POS, ID,
		REF, ALT, QUAL, FILTER, INFO, FORMAT. POS is an integer, 1-based as in
		the file, and the others are strings.
	"""

	names = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", 
		"FORMAT"]
	compression = 'gzip' if str(filename).endswith('.bgz') else 'infer'

	# pandas' own comment option also cuts a line at a # inside a field, so the
	# header's lines are counted, reading each line as one column since none
	# holds the separator, and then skipped.
	n_header = 0
	with pandas.read_csv(filename, sep='\x01', header=None, names=['line'],
		dtype=str, quoting=csv.QUOTE_NONE, skip_blank_lines=False,
		keep_default_na=False, compression=compression, chunksize=1024) as chunks:
		for chunk in chunks:
			is_header = chunk['line'].str.match(r'#|\s*$')
			n_header += int(is_header.cummin().sum())
			if not is_header.all():
				break

	def read(pos_dtype):
		dtypes = {name: str for name in names}
		dtypes['POS'] = pos_dtype

		for n_columns in 9, 8:
			if hasattr(filename, 'seek'):
				filename.seek(0)

			try:
				return pandas.read_csv(filename, delimiter='\t',
					names=names[:n_columns], dtype=dtypes,
					usecols=range(n_columns), skiprows=n_header,
					compression=compression, quoting=csv.QUOTE_NONE,
					keep_default_na=False, na_values=[''])
			except pandas.errors.ParserError:
				if n_columns == 8:
					raise

	# A comment between two variants usually has no integer where POS is, so the
	# positions are then converted after such lines are dropped.
	try:
		vcf = read(int)
	except ValueError:
		vcf = read(str)

	is_comment = vcf['CHROM'].str.startswith('#', na=False)
	if is_comment.any():
		vcf = vcf[~is_comment].reset_index(drop=True)

	vcf['POS'] = vcf['POS'].astype(int)
	if 'FORMAT' not in vcf:
		vcf['FORMAT'] = pandas.Series(numpy.nan, index=vcf.index,
			dtype=vcf['INFO'].dtype)

	return vcf


class ExtractVariantsResult(NamedTuple):
	"""Return type of `extract_variants`. Row i of each field is the same
	allele, so the three can be indexed together."""

	X_ref: torch.Tensor
	X_alt: torch.Tensor
	variants: pandas.DataFrame


def _allele_one_hot(alleles, left, alphabet, dtype):
	"""One-hot encode alleles as one row per base, with the row and column of
	each base in the windows whose first allele base is at `left`. A character
	that is not in the alphabet is all zeros."""

	lengths = numpy.array([len(allele) for allele in alleles], dtype=numpy.int64)
	rows = numpy.repeat(numpy.arange(len(alleles)), lengths)
	firsts = numpy.repeat(numpy.cumsum(lengths) - lengths, lengths)
	cols = left + numpy.arange(len(rows)) - firsts

	encoding = torch.zeros(128, len(alphabet), dtype=dtype)
	for i, char in enumerate(alphabet):
		encoding[ord(char), i] = 1

	chars = numpy.frombuffer(''.join(alleles).encode('ascii'), dtype=numpy.uint8)
	return (torch.from_numpy(rows), torch.from_numpy(cols),
		encoding[torch.from_numpy(chars.astype(numpy.int64))])


def extract_variants(
	variants: str | os.PathLike | pandas.DataFrame,
	sequences: str | os.PathLike | pyfaidx.Fasta | dict,
	in_window: int = 2114,
	alphabet: list[str] | tuple[str, ...] = ['A', 'C', 'G', 'T'],
	ignore: list[str] = ['N'],
	n_jobs: int = 4,
) -> ExtractVariantsResult:
	"""Extract the sequence around each variant with each of its two alleles.

	This function takes in a set of variants, as a VCF or a DataFrame, and the
	genome they were called on, and returns two one-hot encoded windows for each
	alternate allele: one with the reference allele and one with the alternate
	allele. Any function can then be applied to the two, for example
	`predict(model, X_ref)` and `predict(model, X_alt)`, to get the effect of
	each variant on its own.

	Substitutions of any length, insertions, deletions, and replacements of
	one sequence with another of a different length are all handled, and the
	two alleles do not need to share a first base. The first base of REF is at
	position `in_window // 2` of `X_ref`, and the first base of ALT is at the
	same position of `X_alt`. Everything to the left of it is the same in both.
	When the alleles differ in length, the sequence to the right moves, so
	`X_alt` ends that many bases later in the genome after a deletion and
	that many earlier after an insertion. Outputs with a value for each position
	are therefore out of register to the right of an insertion or deletion;
	`tangermeme.variant_effect.align_alleles` puts them back on the positions
	of the reference.

	A variant with several comma-separated alternate alleles gives one row for
	each. An allele is dropped, and counted by reason in one TangermemeWarning,
	when:

		- (1) ALT is not a sequence of characters from `alphabet`, such as
		  `<DEL>`, `*`, `.`, or a breakend.

		- (2) its chromosome is not in `sequences`.

		- (3) REF or ALT is longer than the part of the window from
		  `in_window // 2` on, which has to hold it.

		- (4) the window of either allele runs off the chromosome.

		- (5) REF is not the sequence at that position, ignoring case. When
		  this is so for most variants, they were probably called on a
		  different genome build.


	Parameters
	----------
	variants: str, os.PathLike, or pandas.DataFrame
		Either the path to a VCF, which is read with `read_vcf`, or a DataFrame
		with the columns CHROM, POS, REF, and ALT and any others. POS is the
		1-based position of the first base of REF, as in a VCF.

	sequences: str, os.PathLike, pyfaidx.Fasta, or dictionary
		Either the path to a fasta file to read from, a pyfaidx.Fasta object,
		or a dictionary where the keys are the unique set of chromosomes and
		the values are one-hot encoded sequences of shape (len(alphabet),
		chromosome length), as in `extract_loci`.

	in_window: int, optional
		The length of the returned sequences. Default is 2114.

	alphabet : list, tuple, or str
		A pre-defined alphabet where the ordering of the symbols is the same
		as the index into the returned tensor, i.e., for the alphabet ['A', 'B']
		the returned tensor will have a 1 at index 0 if the character was 'A'.
		Default is ['A', 'C', 'G', 'T'].

	ignore: list, optional
		A list of characters in the sequences, and in REF, that are encoded as
		all zeros. An ALT that holds one is dropped. Default is ['N'].

	n_jobs: int, optional
		The number of threads the sequences of a fasta file are read and
		one-hot encoded with, or -1 for one per CPU. The returned values do not
		depend on it. Default is 4.


	Returns
	-------
	X_ref: torch.Tensor, shape=(n, len(alphabet), in_window)
		The sequences with the reference allele, of dtype int8, or of the dtype
		of the values of `sequences` when it is a dictionary. When no allele is
		kept, n is 0.

	X_alt: torch.Tensor, shape=(n, len(alphabet), in_window)
		The sequences with the alternate allele, in the same order.

	variants: pandas.DataFrame, n rows
		The allele that each row of `X_ref` and `X_alt` holds: the columns of
		the input, with a single allele in ALT. The index is that of the input,
		so rows from one variant share an index, and results can be joined back
		to the input on it.
	"""

	if not isinstance(variants, pandas.DataFrame):
		variants = read_vcf(variants)

	missing = [name for name in ('CHROM', 'POS', 'REF', 'ALT') if name not in
		variants]
	if len(missing) > 0:
		raise ValueError("variants must have the columns CHROM, POS, REF, and "
			"ALT; missing {}.".format(", ".join(missing)))

	if isinstance(sequences, (str, os.PathLike)):
		with pyfaidx.Fasta(os.fspath(sequences)) as fasta:
			chrom_lengths = {str(key): len(fasta[key]) for key in fasta.keys()}
		dtype = torch.int8
	elif isinstance(sequences, pyfaidx.Fasta):
		chrom_lengths = {str(key): len(sequences[key]) for key in
			sequences.keys()}
		dtype = torch.int8
	else:
		chrom_lengths = {str(key): value.shape[-1] for key, value in
			sequences.items()}
		dtype = torch.as_tensor(next(iter(sequences.values()))[:, :0]).dtype

	# One row per alternate allele
	alts = [str(alt).split(',') for alt in variants['ALT']]
	variants = variants.iloc[numpy.repeat(numpy.arange(len(alts)),
		[len(alt) for alt in alts])].copy()
	variants['ALT'] = pandas.Series(list(itertools.chain(*alts)),
		index=variants.index)

	refs = numpy.array([str(ref).upper() for ref in variants['REF']],
		dtype=object)
	alts = numpy.array([alt.upper() for alt in variants['ALT']], dtype=object)
	n_ref = numpy.array([len(ref) for ref in refs], dtype=numpy.int64)
	n_alt = numpy.array([len(alt) for alt in alts], dtype=numpy.int64)
	chroms = variants['CHROM'].astype(str).values
	starts = variants['POS'].values.astype(numpy.int64) - 1

	# After a deletion the alternate allele's window reaches further right
	left, right = in_window // 2, in_window - in_window // 2
	shifts = numpy.maximum(n_ref - n_alt, 0)
	lengths = numpy.array([chrom_lengths.get(chrom, -1) for chrom in chroms],
		dtype=numpy.int64)

	is_alt = re.compile("[{}]+".format(re.escape(''.join(alphabet))))
	is_ref = re.compile("[{}]+".format(re.escape(''.join([*alphabet,
		*ignore]))))

	# Each allele is counted under the first reason that applies to it.
	keep = numpy.ones(len(variants), dtype=bool)
	dropped = []

	def drop(is_dropped, reason):
		is_dropped = keep & is_dropped
		keep[is_dropped] = False
		if is_dropped.any():
			dropped.append("{} {}".format(is_dropped.sum(), reason))

	drop(numpy.array([is_alt.fullmatch(alt) is None for alt in alts],
		dtype=bool), "with an ALT that is not a sequence")

	absent = sorted(set(chroms[keep & (lengths == -1)]))
	drop(lengths == -1, "on chromosomes that are not in the sequences ({}{})"
		.format(", ".join(absent[:5]), ", ..." if len(absent) > 5 else ""))
	drop(numpy.maximum(n_ref, n_alt) > right, "with an allele longer than the "
		"{} positions the window has for it".format(right))
	drop((starts < left) | (starts + right + shifts > lengths),
		"with a window that runs off the chromosome")

	def extract(idxs, starts):
		if len(idxs) == 0:
			return torch.zeros(0, len(alphabet), in_window, dtype=dtype)

		loci = pandas.DataFrame({'chrom': chroms[idxs], 'start': starts,
			'end': starts + 1})
		return extract_loci(loci, sequences, in_window=in_window,
			alphabet=alphabet, ignore=ignore, n_jobs=n_jobs)

	n_checked = keep.sum()
	is_mismatch = numpy.array([is_ref.fullmatch(ref) is None for ref in refs],
		dtype=bool)
	idxs = numpy.flatnonzero(keep & ~is_mismatch)
	X_ref = extract(idxs, starts[idxs])
	rows, cols, encoding = _allele_one_hot(refs[idxs], left, alphabet,
		X_ref.dtype)
	differs = (X_ref[rows, :, cols] != encoding).any(dim=1)
	is_mismatch[idxs[rows[differs].numpy()]] = True

	n_mismatch = (keep & is_mismatch).sum()
	drop(is_mismatch, "with a REF that does not match the sequences")
	if differs.any():
		X_ref = X_ref[torch.from_numpy(keep[idxs])]
		idxs = numpy.flatnonzero(keep)

	if len(dropped) > 0:
		message = "Dropped {} of {} alternate alleles: {}.".format(
			len(keep) - len(idxs), len(keep), "; ".join(dropped))
		if n_mismatch > n_checked / 2:
			message += (" Most REFs do not match, so check that the variants "
				"and the sequences are on the same genome build.")
		warnings.warn(message, TangermemeWarning, stacklevel=2)

	# The window right of the alternate allele is read where it lies in the
	# genome, except after an insertion, where X_ref already holds all of it
	# and reading it could need bases before the chromosome's start.
	X_alt = extract(idxs, starts[idxs] + shifts[idxs])
	n_ref, n_alt = n_ref[idxs], n_alt[idxs]

	is_deletion = torch.from_numpy(numpy.flatnonzero(n_ref > n_alt))
	X_alt[is_deletion, :, :left] = X_ref[is_deletion, :, :left]

	inserted = pandas.DataFrame({'n_ref': n_ref, 'n_alt': n_alt})[n_alt > n_ref]
	for (n_ref_, n_alt_), group in inserted.groupby(['n_ref', 'n_alt']):
		rows = torch.from_numpy(group.index.to_numpy(copy=True))
		X_alt[rows, :, left+n_alt_:] = X_ref[rows, :,
			left+n_ref_:in_window-n_alt_+n_ref_]

	rows, cols, encoding = _allele_one_hot(alts[idxs], left, alphabet,
		X_alt.dtype)
	X_alt[rows, :, cols] = encoding

	return ExtractVariantsResult(X_ref=X_ref, X_alt=X_alt,
		variants=variants[keep])
