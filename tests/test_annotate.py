# test_annotate.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>


import pandas
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(0)

import numpy
import pytest

from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal

from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence

from tangermeme.annotate import annotate_seqlets
from tangermeme.annotate import count_annotations
from tangermeme.annotate import pairwise_annotations
from tangermeme.annotate import pairwise_annotations_spacing

from tangermeme.io import read_meme

from ._threads import torch_threads_after


@pytest.fixture
def annotations():
	r = numpy.random.RandomState(1)
	
	y = torch.zeros(100, 2, dtype=torch.int64)
	y[:, 0] = torch.from_numpy(r.choice(25, size=100))
	y[:, 1] = torch.from_numpy(r.choice(7, size=100))
	return y


@pytest.fixture
def X():
	return torch.load("tests/data/X_gata.torch")


@pytest.fixture
def gata_seqlets():
	# Fixed seqlets over the GATA examples, so that these tests do not change
	# when the seqlet caller does.
	return pandas.DataFrame([
		[4, 1060, 1071], [2, 1028, 1037], [0, 1051, 1063], [2, 968, 978],
		[2, 1247, 1253], [1, 913, 923], [5, 1034, 1042], [5, 1069, 1080],
		[1, 1607, 1613], [0, 578, 585], [4, 635, 641], [4, 1042, 1055],
		[0, 1520, 1531], [1, 1051, 1063], [2, 1059, 1065], [4, 551, 555],
		[0, 1247, 1254], [5, 885, 891], [1, 1537, 1544], [4, 1222, 1228],
		[1, 1042, 1048], [3, 1267, 1274], [2, 928, 935], [5, 1330, 1334]
	], columns=['example_idx', 'start', 'end'])


###


def test_annotate_seqlets(X, gata_seqlets):
	idxs, pvals = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme")

	assert idxs.shape == (24, 1)
	assert idxs.dtype == torch.int32

	assert pvals.shape == (24, 1)
	assert pvals.dtype == torch.float64

	assert_array_almost_equal(idxs[:, 0], [
		9, 6, 9, 3, 6, 9, 9, 9, 6, 6, 9, 8, 9, 9, 7, 7, 6, 9, 6, 7, 9, 8, 6, 7
	])

	assert_array_almost_equal(pvals[:, 0], [
		0.0641, 0.0117, 0.0053, 0.0923, 0.0178, 0.0196, 0.0803, 0.0341, 0.0178, 
		0.0389, 0.0088, 0.2461, 0.0046, 0.0056, 0.1181, 0.1354, 0.0408, 0.0088, 
		0.2298, 0.0087, 0.0361, 0.0638, 0.0849, 0.1354], 
	4)


def test_annotate_seqlets_n_nearest(X, gata_seqlets):
	# The matches come in order of p-value, so the first n_nearest columns of
	# a larger n_nearest are the result of the smaller one, and asking for
	# all 12 motifs in test.meme returns each motif once.
	idxs1, pvals1 = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme")
	idxs, pvals = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme",
		n_nearest=3)
	
	assert idxs.shape == (24, 3)
	assert idxs.dtype == torch.int32

	assert pvals.shape == (24, 3)
	assert pvals.dtype == torch.float64

	assert torch.equal(pvals[:, :1], pvals1)
	assert (pvals[:, 1:] >= pvals[:, :-1]).all()

	idxs3, pvals3 = idxs, pvals
	idxs, pvals = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme",
		n_nearest=12)
	
	assert idxs.shape == (24, 12)
	assert idxs.dtype == torch.int32

	assert pvals.shape == (24, 12)
	assert pvals.dtype == torch.float64

	assert (pvals[:, 1:] >= pvals[:, :-1]).all()
	assert (idxs.sort(dim=1).values == torch.arange(12)).all()
	assert torch.equal(pvals[:, :3], pvals3)

	# Motifs tied in p-value may come in either order, so each motif chosen
	# with a smaller n_nearest is checked through the p-value it gets here.
	pvals_by_motif = pvals.gather(1, idxs.argsort(dim=1))
	assert torch.equal(pvals_by_motif.gather(1, idxs3.long()), pvals3)
	assert torch.equal(pvals_by_motif.gather(1, idxs1.long()), pvals1)


def test_annotate_seqlets_reverse_complement(X, gata_seqlets):
	idxs0, pvals0 = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme",
		reverse_complement=True)
	idxs1, pvals1 = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme",
		reverse_complement=False)
	
	assert_raises(AssertionError, assert_array_almost_equal, idxs0, idxs1)
	assert_raises(AssertionError, assert_array_almost_equal, pvals0, pvals1)


###


@pytest.mark.parametrize("packed", [False, True])
def test_annotate_seqlets_empty(X, gata_seqlets, packed):
	X = PackedSequence.from_one_hot(X) if packed else X
	idxs, pvals = annotate_seqlets(X, gata_seqlets.iloc[:0],
		"tests/data/test.meme", n_nearest=3)

	assert idxs.shape == (0, 3)
	assert idxs.dtype == torch.int32

	assert pvals.shape == (0, 3)
	assert pvals.dtype == torch.float64


def test_annotate_seqlets_n_nearest_above_motifs(X, gata_seqlets):
	# test.meme holds 12 motifs.
	with pytest.raises(ValueError, match="n_nearest=13 .* 12 motifs"):
		annotate_seqlets(X, gata_seqlets, "tests/data/test.meme",
			n_nearest=13)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("row", [
	(-1, 10, 20), (6, 10, 20), (0, -1, 20), (0, 2100, 2115), (0, 20, 20),
	(0, 20, 10)
])
def test_annotate_seqlets_out_of_range(X, gata_seqlets, row, packed):
	seqlets = gata_seqlets.copy()
	seqlets.iloc[3] = row

	X = PackedSequence.from_one_hot(X) if packed else X
	with pytest.raises(ValueError, match="row 3 is example_idx={}, start={}, "
		"end={}".format(*row)):
		annotate_seqlets(X, seqlets, "tests/data/test.meme")


def test_annotate_seqlets_sequence_ends(X):
	# The first and last positions of the first and last examples are in range.
	seqlets = pandas.DataFrame({'example_idx': [0, 5], 'start': [0, 2104],
		'end': [10, 2114]})
	idxs, pvals = annotate_seqlets(X, seqlets, "tests/data/test.meme")

	assert idxs.shape == (2, 1)
	assert ((pvals > 0) & (pvals <= 1)).all()


###


def test_count_annotations_small():
	X = torch.Tensor([[0, 0], [0, 0], [0, 1], [1, 0]])
	y = count_annotations(X)

	assert_array_almost_equal(y, [[2, 1], [1, 0]])


def test_count_annotations(annotations):
	X = count_annotations(annotations)

	assert X.shape == (25, 7)
	assert X.sum() == 100

	assert_array_almost_equal(X.sum(dim=0), [16, 15, 14, 10, 18, 15, 12])
	assert_array_almost_equal(X.sum(dim=1), [6, 3, 2, 3, 4, 4, 3, 6, 5, 6, 4, 4, 
		3, 5, 2, 6, 2, 5, 4, 4, 3, 1, 3, 9, 3])


@pytest.mark.parametrize("dim, length", [(0, 7), (1, 25)])
def test_count_annotations_dim(annotations, dim, length):
	X0 = count_annotations(annotations)
	X = count_annotations(annotations, dim=dim)

	assert X.shape == (length,)
	assert X.sum() == 100
	assert_array_almost_equal(X, X0.sum(dim=dim))

	X = count_annotations(annotations, dim=dim, shape=(30, 30))
	assert X.shape == (30,)
	assert_array_almost_equal(X[:length], X0.sum(dim=dim))


def test_count_annotations_dtype(annotations):
	X0 = count_annotations(annotations)
	assert X0.dtype == torch.uint8

	X = count_annotations(annotations, dtype=torch.int64)
	assert X.dtype == torch.int64
	assert torch.equal(X, X0.type(torch.int64))

	X = count_annotations(annotations, dtype=torch.float32)
	assert X.dtype == torch.float32
	assert torch.equal(X, X0.type(torch.float32))


def test_count_annotations_shape(annotations):
	X0 = count_annotations(annotations)
	assert X0.shape == (25, 7)

	X = count_annotations(annotations, shape=(30, 30))
	assert X.shape == (30, 30)
	assert torch.equal(X[:25, :7], X0)
	assert X[25:].sum() == 0
	assert X[:, 7:].sum() == 0

	assert_raises(RuntimeError, count_annotations, annotations, shape=(3, 3))
	assert_raises(RuntimeError, count_annotations, annotations, shape=(3, 10))
	assert_raises(RuntimeError, count_annotations, annotations, shape=(39, 3))


@pytest.mark.parametrize("dim, shape", [(None, (3, 4)), (0, (4,)), (1, (3,))])
def test_count_annotations_empty(dim, shape):
	X = torch.zeros((0, 2), dtype=torch.int64)
	y = count_annotations(X, shape=(3, 4), dim=dim)

	assert torch.equal(y, torch.zeros(shape, dtype=torch.uint8))

	with pytest.raises(ValueError, match="at least one annotation"):
		count_annotations(X, dim=dim)


@pytest.mark.parametrize("dtype, max_count", [(torch.uint8, 255),
	(torch.int8, 127), (torch.float16, 2048)])
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_count_annotations_overflow(dtype, max_count, dim):
	# The largest count each dtype holds is returned, and one more raises.
	X = torch.zeros((max_count + 1, 2), dtype=torch.int64)
	X[-1] = 1

	y = count_annotations(X, dtype=dtype, dim=dim)
	assert y.dtype == dtype
	assert y.max() == max_count

	X[-1] = 0
	with pytest.raises(ValueError, match="does not fit"):
		count_annotations(X, dtype=dtype, dim=dim)

	y = count_annotations(X, dtype=torch.int32, dim=dim)
	assert y.max() == max_count + 1


def test_count_annotations_overflow_dim():
	# Each example holds the annotation once; their sum does not fit.
	X = torch.stack([torch.arange(300), torch.zeros(300, dtype=torch.int64)],
		dim=1)

	assert (count_annotations(X) == 1).all()
	with pytest.raises(ValueError, match="does not fit"):
		count_annotations(X, dim=0)


@pytest.mark.parametrize("dim", [None, 0, 1])
def test_count_annotations_device(annotations, device, dim):
	y = count_annotations(annotations.to(device), dim=dim)

	assert y.device.type == "cpu"
	assert torch.equal(y, count_annotations(annotations, dim=dim))


@pytest.mark.parametrize("func", [count_annotations, pairwise_annotations])
def test_annotations_raises(annotations, func):
	assert_raises(ValueError, func, annotations - 10)
	assert_raises(ValueError, func, annotations.T)
	assert_raises(ValueError, func, torch.randn(100, 2))
	assert_raises(ValueError, func, torch.cat([annotations, annotations],
		dim=1))


###


def test_pairwise_annotations_small():
	X = torch.Tensor([[0, 0], [0, 0], [0, 1], [1, 0], [1, 1]]).type(torch.int8)
	y = pairwise_annotations(X)
	assert_array_almost_equal(y, [[0, 2], [2, 0]])

	y = pairwise_annotations(X, unique=False)
	assert_array_almost_equal(y, [[1, 3], [3, 0]])


def test_pairwise_annotations(annotations):
	y = pairwise_annotations(annotations)

	assert y.shape == (7, 7)
	assert y.dtype == torch.int64

	assert_array_almost_equal(y, [
		[0, 8, 7, 4, 6, 4, 7],
		[8, 0, 6, 4, 7, 6, 4],
		[7, 6, 0, 3, 7, 6, 3],
		[4, 4, 3, 0, 7, 3, 2],
		[6, 7, 7, 7, 0, 5, 3],
		[4, 6, 6, 3, 5, 0, 3],
		[7, 4, 3, 2, 3, 3, 0]
	])

	y = pairwise_annotations(annotations, unique=False)

	assert_array_almost_equal(y, [
		[ 4, 12, 10,  5,  8, 12, 12],
		[12,  3,  8,  5,  9, 15,  5],
		[10,  8,  2,  4,  9, 11,  4],
		[ 5,  5,  4,  1, 10,  6,  2],
		[ 8,  9,  9, 10,  4, 11,  3],
		[12, 15, 11,  6, 11, 6,  3],
		[12,  5,  4,  2,  3,  3,  2]
	])


def test_pairwise_annotations_shape(annotations):
	y0 = pairwise_annotations(annotations)
	assert y0.shape == (7, 7)

	y = pairwise_annotations(annotations, shape=20)
	assert y.shape == (20, 20)
	assert torch.equal(y[:7, :7], y0)
	assert y[7:].sum() == 0
	assert y[:, 7:].sum() == 0

	assert_raises(RuntimeError, pairwise_annotations, annotations, shape=3)


def test_count_annotations_tuple_input_numpy(annotations):
	X_tensor = count_annotations(annotations)

	np0 = annotations[:, 0].numpy()
	np1 = annotations[:, 1].numpy()
	X_list = count_annotations([np0, np1])

	assert_array_almost_equal(X_tensor, X_list)


###


@pytest.mark.parametrize("symmetric", [True, False])
def test_pairwise_annotations_spacing(symmetric):
	# (example_idx, annotation_idx, start, end)
	X = torch.tensor([
		[0, 0, 0, 5],
		[0, 1, 10, 15],
		[0, 1, 20, 25],
	], dtype=torch.int64)

	y = pairwise_annotations_spacing(X, symmetric=symmetric)

	assert y.shape == (2, 2, 100)
	assert y.dtype == torch.uint8

	assert int(y[0, 1, 5]) == 1
	assert int(y[1, 0, 5]) == int(symmetric)
	assert int(y[0, 1, 15]) == 1
	assert int(y[1, 0, 15]) == int(symmetric)
	assert int(y[1, 1, 5]) == 1

	assert int(y.sum()) == (5 if symmetric else 3)


def test_pairwise_annotations_spacing_at_max_distance():
	# A gap of exactly max_distance is one past the end of the distance axis,
	# so the pair is left out rather than indexed past the end.
	X = torch.tensor([
		[0, 0, 0, 5],       # ends at 5
		[0, 1, 105, 110],   # starts at 105 -> distance = 100
	], dtype=torch.int64)

	y = pairwise_annotations_spacing(X, max_distance=100)

	assert y.shape == (2, 2, 100)
	assert int(y.sum()) == 0


def test_pairwise_annotations_spacing_rejects_empty():
	# Empty annotations previously crashed inside the max() reduction.
	X = torch.zeros(0, 4, dtype=torch.int64)
	with pytest.raises(ValueError, match="at least one annotation"):
		pairwise_annotations_spacing(X)


def test_pairwise_annotations_spacing_multi_example():
	# Pairs that cross example boundaries should not be counted.
	X = torch.tensor([
		[0, 0, 0, 5],
		[0, 1, 10, 15],
		[1, 0, 0, 5],
		[1, 1, 10, 15],
	], dtype=torch.int64)

	y = pairwise_annotations_spacing(X)

	# One (0,1) pair in each example, distance 5 -> 2 counts; symmetric
	# adds 2 to (1,0). No cross-example pairs.
	assert int(y[0, 1, 5]) == 2
	assert int(y[1, 0, 5]) == 2
	assert int(y.sum()) == 4


def test_pairwise_annotations_spacing_dataframe_input():
	X = torch.tensor([
		[0, 0, 0, 5],
		[0, 1, 10, 15],
	], dtype=torch.int64)
	df = pandas.DataFrame(X.numpy(),
		columns=['example_idx', 'annotation_idx', 'start', 'end'])

	y_tensor = pairwise_annotations_spacing(X)
	y_df = pairwise_annotations_spacing(df)

	assert_array_almost_equal(y_tensor, y_df)


###


def test_annotate_seqlets_dict_motifs(X, gata_seqlets):
	motifs_dict = read_meme("tests/data/test.meme")
	idxs_d, pvals_d = annotate_seqlets(X, gata_seqlets, motifs_dict)
	idxs_s, pvals_s = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme")

	assert_array_almost_equal(idxs_d, idxs_s)
	assert_array_almost_equal(pvals_d, pvals_s)


def test_pairwise_annotations_spacing_rejects_overlapping():
	# Overlapping annotations give start1 - end0 < 0, which would index from
	# the far end of the distance axis and be indistinguishable from a pair
	# that is genuinely max_distance + d apart.
	X = torch.tensor([
		[0, 0, 10, 30],
		[0, 1, 20, 40],
	], dtype=torch.int64)

	with pytest.raises(ValueError, match="overlapping"):
		pairwise_annotations_spacing(X, max_distance=100)


def test_pairwise_annotations_spacing_allows_abutting():
	# Annotations that touch but do not overlap give a distance of exactly 0.
	X = torch.tensor([
		[0, 0, 10, 20],
		[0, 1, 20, 30],
	], dtype=torch.int64)

	y = pairwise_annotations_spacing(X, max_distance=100)

	assert int(y[0, 1, 0]) == 1
	assert int(y[1, 0, 0]) == 1
	assert int(y.sum()) == 2


def test_pairwise_annotations_spacing_overlap_across_examples_ok():
	# Spans that overlap in coordinate space but sit in different examples
	# are never paired, so they must not raise.
	X = torch.tensor([
		[0, 0, 10, 30],
		[1, 1, 20, 40],
	], dtype=torch.int64)

	y = pairwise_annotations_spacing(X, max_distance=100)

	assert int(y.sum()) == 0


def test_annotate_seqlets_packed_decodes_seqlets(X, gata_seqlets,
	monkeypatch):
	# With a PackedSequence, each seqlet given to TOMTOM holds only its own
	# positions, not a view into a decode of the whole sequence, so the
	# decodes are not all kept alive at once.
	import tangermeme.annotate

	seen = []
	tomtom = tangermeme.annotate.tomtom

	def spy(X_seqlets, *args, **kwargs):
		seen.extend(X_seqlets)
		return tomtom(X_seqlets, *args, **kwargs)

	monkeypatch.setattr(tangermeme.annotate, "tomtom", spy)
	annotate_seqlets(PackedSequence.from_one_hot(X), gata_seqlets,
		"tests/data/test.meme")

	assert len(seen) == len(gata_seqlets)
	for X_seqlet, (_, start, end) in zip(seen,
			gata_seqlets.iloc[:, :3].values):
		assert X_seqlet.shape == (4, end - start)
		assert X_seqlet.untyped_storage().nbytes() == X_seqlet.numel() * \
			X_seqlet.element_size()


def test_annotate_seqlets_few_threads():
	# The default n_jobs is capped by the threads numba allows, so a call with
	# the defaults works where numba allows fewer than four.
	import os
	import subprocess
	import sys

	import tangermeme

	code = ("import pandas, torch\n"
		"from tangermeme.annotate import annotate_seqlets\n"
		"X = torch.load('tests/data/X_gata.torch')\n"
		"seqlets = pandas.DataFrame({'example_idx': [0, 1], 'start': [1040, "
		"1030], 'end': [1060, 1050]})\n"
		"idxs, pvals = annotate_seqlets(X, seqlets, 'tests/data/test.meme')\n"
		"print(tuple(idxs.shape))\n")

	root = os.path.dirname(os.path.dirname(tangermeme.__file__))
	env = dict(os.environ, NUMBA_NUM_THREADS="2",
		PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
	result = subprocess.run([sys.executable, "-c", code], env=env,
		capture_output=True, text=True)

	assert result.returncode == 0, result.stderr[-2000:]
	assert result.stdout.strip() == "(2, 1)"


def test_annotate_seqlets_keeps_torch_threads():
	# memelite's tomtom sets numba's thread count, which launches numba's
	# pool and, under its OpenMP layer, sets torch's thread count to
	# NUMBA_NUM_THREADS. #137
	assert torch_threads_after(
		"import pandas\n"
		"from tangermeme.annotate import annotate_seqlets\n"
		"X = torch.load('tests/data/X_gata.torch')\n"
		"seqlets = pandas.DataFrame({'example_idx': [0, 1], 'start': [1040, "
		"1030], 'end': [1060, 1050]})\n"
		"annotate_seqlets(X, seqlets, 'tests/data/test.meme')\n") == 1


def test_annotate_seqlets_packed(X, gata_seqlets):
	idxs, pvals = annotate_seqlets(X, gata_seqlets, "tests/data/test.meme")
	idxs_packed, pvals_packed = annotate_seqlets(PackedSequence.from_one_hot(X),
		gata_seqlets, "tests/data/test.meme")

	assert torch.equal(idxs_packed, idxs)
	assert torch.equal(pvals_packed, pvals)


def test_annotate_seqlets_packed_raises_batch_axes(gata_seqlets):
	X = PackedSequence.from_one_hot(random_one_hot((6, 4, 40),
		random_state=1)).reshape(2, 3)
	with pytest.raises(ValueError, match="must have shape"):
		annotate_seqlets(X, gata_seqlets, "tests/data/test.meme")


###


@pytest.mark.parametrize("dtype, max_idx", [(torch.uint8, 255), (torch.int8, 127)])
def test_pairwise_annotations_narrow_integer_max_idx(dtype, max_idx):
	# Narrow integer inputs at the dtype maximum must not wrap +1 to 0 or -128
	# when sizing example and annotation axes.
	X_ex = torch.tensor([[max_idx, 0], [max_idx, 1]], dtype=dtype)
	y_ex = pairwise_annotations(X_ex)
	assert y_ex.shape == (2, 2)
	assert int(y_ex[0, 1]) == 1
	assert int(y_ex[1, 0]) == 1

	X_ann = torch.tensor([[0, 0], [0, max_idx]], dtype=dtype)
	y_ann = pairwise_annotations(X_ann)
	assert y_ann.shape == (max_idx + 1, max_idx + 1)
	assert int(y_ann[0, max_idx]) == 1
	assert int(y_ann[max_idx, 0]) == 1


def test_pairwise_annotations_spacing_narrow_integer_bounds_and_overlap():
	# uint8 inputs at example_idx=255 must not wrap 255+1 -> 0, and overlapping
	# uint8 spans must raise ValueError rather than wrapping start1 - end0 >= 0.
	X_ok = torch.tensor([
		[255, 0, 10, 15],
		[255, 1, 20, 25],
	], dtype=torch.uint8)
	y = pairwise_annotations_spacing(X_ok, max_distance=20)
	assert y.shape == (2, 2, 20)
	assert int(y[0, 1, 5]) == 1
	assert int(y[1, 0, 5]) == 1

	X_overlap = torch.tensor([
		[0, 0, 10, 30],
		[0, 1, 20, 40],
	], dtype=torch.uint8)
	with pytest.raises(ValueError, match="overlapping"):
		pairwise_annotations_spacing(X_overlap, max_distance=250)

	# A single [0, 255] uint8 row must size the annotation axes to 256 rather
	# than wrapping 255+1 -> 0, and tensor max_distance must be accepted.
	X_single_255 = torch.tensor([[0, 255]], dtype=torch.uint8)
	assert pairwise_annotations(X_single_255).shape == (256, 256)

	X_sp_255 = torch.tensor([[0, 255, 10, 15]], dtype=torch.uint8)
	assert pairwise_annotations_spacing(X_sp_255,
		max_distance=torch.tensor(20)).shape == (256, 256, 20)

	# Valid uint8 pair with max_distance > 256 must not wrap in d >= max_distance.
	X_valid_gap = torch.tensor([
		[0, 0, 0, 10],
		[0, 1, 60, 70],
	], dtype=torch.uint8)
	y_gap = pairwise_annotations_spacing(X_valid_gap, max_distance=300)
	assert int(y_gap[0, 1, 50]) == 1

	# INT64_MAX + 1 wraparound with explicit shape must raise IndexError cleanly.
	with pytest.raises(IndexError):
		pairwise_annotations(torch.tensor([[0, 2**63 - 1], [0, 0]]), shape=3)
	with pytest.raises(IndexError):
		pairwise_annotations_spacing(
			torch.tensor([[0, 2**63 - 1, 0, 5], [0, 0, 10, 15]]), shape=3)


@pytest.mark.parametrize("unique", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
def test_pairwise_annotations_unsorted_examples_and_dtypes(unique, symmetric):
	X = torch.tensor([
		[4, 2], [0, 1], [4, 0], [4, 2], [0, 1], [2, 3], [0, 0],
	], dtype=torch.int64)
	y64 = pairwise_annotations(X, unique=unique, symmetric=symmetric)
	yf16 = pairwise_annotations(X, dtype=torch.float16, unique=unique,
		symmetric=symmetric)
	assert yf16.dtype == torch.float16
	assert torch.equal(yf16.to(torch.int64), y64)

	if unique:
		assert int(y64.diagonal().sum()) == 0
		assert int(y64[0, 2]) == 1
		assert int(y64[2, 0]) == int(symmetric)
	else:
		assert int(y64[1, 1]) == 1
		assert int(y64[2, 2]) == 1
		if not symmetric:
			assert int(y64[1, 0]) == 2
			assert int(y64[0, 1]) == 0



def test_annotate_seqlets_X_device(device):
	X = random_one_hot((2, 4, 50), random_state=0).float()
	seqlets = pandas.DataFrame({'example_idx': [0, 1], 'start': [5, 20],
		'end': [15, 32]})
	torch.manual_seed(0)
	motifs = {"a": torch.rand(4, 8), "b": torch.rand(4, 9)}

	idxs, p_values = annotate_seqlets(X.to(device), seqlets, motifs)
	expected_idxs, expected_p_values = annotate_seqlets(X, seqlets, motifs)

	assert_array_almost_equal(idxs, expected_idxs)
	assert_array_almost_equal(p_values, expected_p_values)


@pytest.mark.parametrize("dtype", [torch.int64, torch.float16])
def test_pairwise_annotations_empty(dtype):
	"""No annotations give a matrix of zeros when `shape` says how large it
	is, as `count_annotations` does, and an error that says so otherwise."""

	X = torch.zeros((0, 2), dtype=torch.int64)

	y = pairwise_annotations(X, shape=3, dtype=dtype)
	assert y.shape == (3, 3)
	assert y.dtype == dtype
	assert (y == 0).all()

	with pytest.raises(ValueError, match="at least one annotation"):
		pairwise_annotations(X)
