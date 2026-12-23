# test_match.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import pathlib

import numpy
import torch
import pandas
import pytest

from tangermeme.utils import characters
from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot
from tangermeme.utils import TangermemeWarning

from tangermeme.io import extract_loci

from tangermeme.match import _calculate_char_perc
from tangermeme.match import _counts_from_coords
from tangermeme.match import _extract_and_filter_chrom
from tangermeme.match import _gc_n_percs
from tangermeme.match import extract_matching_loci

from .bigwig_writer import write_raw_bigwig

from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal



###


@pytest.mark.parametrize("seq, width, chars, expected", [
	('CAGCTCTAACTGATACTATCGAT', 5, ['C', 'G'], [0.6, 0.4, 0.2, 0.4]),
	('CAGCTCTAACTGATACTATCGAT', 5, ['A', 'T'], [0.4, 0.6, 0.8, 0.6]),
	('CAGCTCTAACTGATACTATCGAT', 5, ['N'], [0.0, 0.0, 0.0, 0.0]),
	('ATCGATAACTACTACTACTGACGT', 5, 'A', [0.4, 0.4, 0.4, 0.2]),
	('CCCCCCCCCCCCCCCCCCCCCCC', 5, ['C', 'G'], [1.0, 1.0, 1.0, 1.0]),
	('ACTATATGACACTCAGTAGCTNNNNNNNNCATCATACCATTACGACGTTCAAC', 10, ['N'],
		[0. , 0. , 0.8, 0. , 0.]),
	('ACTATATGACACTCAGTAGCTNNNNNNNNCATCATACCATTACGACGTTCAAC', 10, 'N',
		[0. , 0. , 0.8, 0. , 0.]),
	('ATCGATACGT', 10, ['C', 'G'], [0.4]),
	('ATCGATACGT', 10, ['A', 'T'], [0.6])
], ids=['gc', 'at', 'no_N', 'char', 'homopolymer', 'N_list', 'N_str',
	'short_gc', 'short_at'])
def test_calculate_char_perc(seq, width, chars, expected):
	perc = _calculate_char_perc(seq, width=width, chars=chars)

	assert perc.shape == (len(expected),)
	assert perc.dtype == numpy.float64
	assert_array_almost_equal(perc, expected)


###


# A max_n_perc of None leaves it at its default.
@pytest.mark.parametrize("chrom, in_window, max_n_perc, expected", [
	('chr1', 10, None, {
		25: [0, 1, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 18, 22, 25, 26, 27],
		20: [2, 4, 9, 15, 16, 17, 19, 20, 21, 23, 24]
	}),
	('chr1', 20, None, {
		25: [0, 3, 5, 6, 13],
		23: [1, 2, 4, 7, 9, 11, 12],
		20: [8, 10]
	}),
	('chr5', 10, None, {
		30: [9, 14],
		25: [0, 4, 8],
		20: [2, 3, 15],
		15: [1, 7, 10, 11, 12],
		10: [13]
	}),
	('chr4', 10, None, {
		15: [1, 7, 8],
		30: [2],
		20: [3, 20],
		25: [4, 5, 6, 16, 21, 22],
		10: [23]
	}),
	('chr4', 10, 0.2, {
		15: [1, 7, 8, 15],
		30: [2],
		20: [3, 20],
		25: [4, 5, 6, 16, 21, 22],
		10: [23]
	}),
	('chr4', 10, 1, {
		15: [0, 1, 7, 8, 15],
		30: [2],
		20: [3, 20],
		25: [4, 5, 6, 16, 21, 22],
		10: [23],
		5: [17],
		0: [9, 10, 11, 12, 13, 14, 18, 19]
	})
], ids=['chr1_10', 'chr1_20', 'some_N', 'many_N', 'higher_N_filter',
	'no_N_filter'])
def test_extract_and_filter_chrom(chrom, in_window, max_n_perc, expected):
	kwargs = {} if max_n_perc is None else {'max_n_perc': max_n_perc}
	regions = _extract_and_filter_chrom("tests/data/test.fa", chrom=chrom,
		in_window=in_window, out_window=in_window, **kwargs)

	assert isinstance(regions, dict)
	assert regions == expected


@pytest.mark.parametrize("chunk", [1, 100, 10 ** 6])
def test_gc_n_percs(tmp_path, monkeypatch, chunk):
	# The fractions are bitwise those of counting the characters of each
	# upper-cased window, for lower case and characters other than ACGTN, and
	# with either kind of line end.
	monkeypatch.setattr("tangermeme.utils._CHUNK_POSITIONS", chunk)
	rng = numpy.random.RandomState(0)
	sequences = {chrom: ''.join(rng.choice(list('ACGTNacgtnRYk*-'), length))
		for chrom, length in (('a', 500), ('b', 301))}

	chroms = rng.choice(['a', 'b'], 60).tolist()
	starts = [rng.randint(0, len(sequences[chrom]) - 36) for chrom in chroms]
	windows = [sequences[chrom][start:start+37].upper() for chrom, start in
		zip(chroms, starts)]

	for end in '\n', '\r\n':
		path = tmp_path / "{}.fa".format(len(end))
		path.write_bytes(''.join('>' + chrom + end + ''.join(
			sequence[i:i+50] + end for i in range(0, len(sequence), 50))
			for chrom, sequence in sequences.items()).encode())

		gc, n = _gc_n_percs(str(path), chroms, starts, 37)
		assert gc.tolist() == [(w.count('G') + w.count('C')) / 37 for w in
			windows]
		assert n.tolist() == [w.count('N') / 37 for w in windows]

	gc, n = _gc_n_percs(str(path), [], [], 37)
	assert gc.shape == n.shape == (0,)


def test_extract_and_filter_chrom_gc_content():
	regions = _extract_and_filter_chrom("tests/data/test.fa", 
		chrom='chr1', in_window=20, out_window=20, gc_bin_width=0.05)

	for key, values in regions.items():
		chroms = ['chr1']*len(values)
		start = numpy.array(values)*20
		end = (numpy.array(values)+1)*20

		df = pandas.DataFrame({'chrom': chroms, 'start': start, 'end': end})
		X = extract_loci(df, "tests/data/test.fa", in_window=20)
		X = X.type(torch.float32)

		assert_array_almost_equal(X[:, [1, 2]].mean(axis=-1).sum(axis=1), 
			[key * 0.05]*X.shape[0])


def test_extract_and_filter_chrom_N_in_windows_multiples_of_5():
	for window in range(10, 81, 5):
		regions = _extract_and_filter_chrom("tests/data/test.fa", 
			chrom='chr7', in_window=window, out_window=10, 
			gc_bin_width=1./window)

		for key, values in regions.items():
			chroms = ['chr7']*len(values)
			start = numpy.array(values)*window
			end = (numpy.array(values)+1)*window

			df = pandas.DataFrame({'chrom': chroms, 'start': start, 'end': end})

			X = extract_loci(df, "tests/data/test.fa", in_window=window)
			X = X.type(torch.float32)
				
			assert_array_almost_equal(X[:, [1, 2]].mean(axis=-1).sum(axis=1), 
				[key * 1./window]*X.shape[0])


# The 14 windows of chr1 have signal sums from 11.6 to 21.5, so 10 keeps none
# and 30 keeps all of them.
@pytest.mark.parametrize("signal_threshold, n_windows", [(10, 0), (15, 9),
	(21, 13), (30, 14)])
def test_extract_and_filter_chrom_signal_threshold(signal_threshold, n_windows):
	regions = _extract_and_filter_chrom("tests/data/test.fa", 
		chrom='chr1', in_window=20, out_window=18, gc_bin_width=1.1,
		bigwig="tests/data/test.bw", signal_threshold=signal_threshold)

	assert sum(len(values) for values in regions.values()) == n_windows

	for key, values in regions.items():
		chroms = ['chr1']*len(values)
		start = numpy.array(values)*20
		end = (numpy.array(values)+1)*20

		df = pandas.DataFrame({'chrom': chroms, 'start': start, 'end': end})
		_, y = extract_loci(df, "tests/data/test.fa", ["tests/data/test.bw"], 
			in_window=20, out_window=18)

		assert len(y) == n_windows
		assert all(y.sum(axis=-1) <= signal_threshold)


###


def test_extract_matching_loci():
	regions = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa", 
		chroms=['chr1'], in_window=10, out_window=10, random_state=0)

	assert isinstance(regions, pandas.DataFrame)
	assert regions.shape == (3, 3)
	assert tuple(regions.columns) == ('chrom', 'start', 'end')

	assert numpy.unique(regions['chrom']).shape[0] == 1
	assert numpy.unique(regions['chrom']) == ('chr1',)
	assert tuple(regions['start']) == (70, 190, 240)
	assert tuple(regions['end']) == (80, 200, 250)

	X0 = extract_loci("tests/data/test.bed", "tests/data/test.fa", chroms=['chr1'], in_window=10)
	X1 = extract_loci(regions, "tests/data/test.fa", in_window=10)

	assert X0[:, [1, 2]].sum() == 13
	assert X1[:, [1, 2]].sum() == 13


def test_extract_matching_loci_int_chroms():
	# Genomes whose chromosomes are named "1", "2", etc. would otherwise get
	# read in as integers by pandas and fail to match the string names used
	# by pyfaidx.
	regions = extract_matching_loci("tests/data/test_int.bed",
		"tests/data/test_int_chroms.fa", chroms=['1'], in_window=10,
		out_window=10, random_state=0)

	regions0 = extract_matching_loci("tests/data/test.bed",
		"tests/data/test.fa", chroms=['chr1'], in_window=10, out_window=10,
		random_state=0)

	assert regions.shape == (3, 3)
	assert tuple(regions.columns) == ('chrom', 'start', 'end')
	assert tuple(numpy.unique(regions['chrom'])) == ('1',)
	assert tuple(regions['start']) == tuple(regions0['start'])
	assert tuple(regions['end']) == tuple(regions0['end'])

	# Integer chromosome names are coerced to strings as well
	regions = extract_matching_loci("tests/data/test_int.bed",
		"tests/data/test_int_chroms.fa", chroms=[1], in_window=10,
		out_window=10, random_state=0)

	assert tuple(numpy.unique(regions['chrom'])) == ('1',)
	assert tuple(regions['start']) == tuple(regions0['start'])


def test_extract_matching_loci_int_chroms_df():
	loci = pandas.read_csv("tests/data/test_int.bed", sep='\t', header=None)

	regions = extract_matching_loci(loci, "tests/data/test_int_chroms.fa",
		chroms=['1'], in_window=10, out_window=10, random_state=0)

	assert regions.shape == (3, 3)
	assert tuple(numpy.unique(regions['chrom'])) == ('1',)


def test_extract_matching_loci_int_chroms_default():
	# When chroms is None the set is derived from the loci themselves, so the
	# coercion has to happen before numpy.unique rather than only on a
	# user-provided chroms list.
	regions = extract_matching_loci("tests/data/test_int.bed",
		"tests/data/test_int_chroms.fa", in_window=10, out_window=10,
		random_state=0)

	regions0 = extract_matching_loci("tests/data/test.bed",
		"tests/data/test.fa", in_window=10, out_window=10, random_state=0)

	assert tuple(numpy.unique(regions['chrom'])) == ('1', '2')
	assert tuple(regions['start']) == tuple(regions0['start'])
	assert tuple(regions['end']) == tuple(regions0['end'])


@pytest.mark.parametrize("starts, ends, in_window, n_regions", [
	([0, 15, 30], [10, 25, 40], 10, 3),
	([0, 15, 30], [10, 25, 40], 15, 2),
	([260, 270, 280], [270, 280, 290], 10, 2),
	([260, 270, 280], [270, 280, 290], 20, 1)
], ids=['start_10', 'start_15', 'end_10', 'end_20'])
def test_extract_matching_loci_edges(starts, ends, in_window, n_regions):
	peaks = pandas.DataFrame({
		'chrom': ['chr1', 'chr1', 'chr1'],
		'start': starts,
		'end': ends
	})

	regions = extract_matching_loci(peaks, "tests/data/test.fa",
		chroms=['chr1'], in_window=in_window, out_window=10, random_state=0)
	assert regions.shape == (n_regions, 3)


def test_extract_matching_loci_bin_0_spillover(tmp_path):
	# Bin 0, the lowest GC bin, used to get no spillover from higher bins.
	# The only backgrounds here have GC 0 and the lone peak has GC 1.
	fa_path = tmp_path / "tiny.fa"
	fa_path.write_text(">chr1\n" + "A"*100 + "G"*10 + "A"*90 + "\n")

	peaks = pandas.DataFrame({
		'chrom': ['chr1'],
		'start': [100],
		'end':   [110],
	})

	regions = extract_matching_loci(peaks, str(fa_path), in_window=10,
		out_window=10, max_n_perc=1.0, random_state=0)

	assert regions.shape == (1, 3)


def test_extract_matching_loci_some_N():
	peaks = pandas.DataFrame({
		'chrom': ['chr4', 'chr4', 'chr4'],
		'start': [0, 15, 30],
		'end': [10, 15, 30]
	})

	regions = extract_matching_loci(peaks, "tests/data/test.fa", 
		chroms=['chr4'], in_window=10, out_window=10, random_state=0)

	assert isinstance(regions, pandas.DataFrame)
	assert regions.shape == (2, 3)
	assert tuple(regions.columns) == ('chrom', 'start', 'end')

	assert numpy.unique(regions['chrom']).shape[0] == 1
	assert numpy.unique(regions['chrom']) == ('chr4',)
	assert tuple(regions['start']) == (20, 80)
	assert tuple(regions['end']) == (30, 90)

	X0 = extract_loci(peaks, "tests/data/test.fa", in_window=10)
	X1 = extract_loci(regions, "tests/data/test.fa", in_window=10)

	assert X0[:, [1, 2]].sum() == 12
	assert X1[:, [1, 2]].sum() == 9


@pytest.mark.parametrize("max_n_perc, chroms, starts, ends", [
	(None, (), (), ()),
	(1.1, ('chr4', 'chr4', 'chr4'), (70, 120, 140), (80, 130, 150))
], ids=['default', 'allow_N'])
def test_extract_matching_loci_N(max_n_perc, chroms, starts, ends):
	peaks = pandas.DataFrame({
		'chrom': ['chr4', 'chr4', 'chr4'],
		'start': [0, 90, 100],
		'end': [10, 100, 110]
	})

	kwargs = {} if max_n_perc is None else {'max_n_perc': max_n_perc}
	regions = extract_matching_loci(peaks, "tests/data/test.fa",
		chroms=['chr4'], in_window=10, out_window=10, random_state=0, **kwargs)

	assert isinstance(regions, pandas.DataFrame)
	assert regions.shape == (len(chroms), 3)
	assert tuple(regions.columns) == ('chrom', 'start', 'end')

	assert tuple(regions['chrom']) == chroms
	assert tuple(regions['start']) == starts
	assert tuple(regions['end']) == ends


def test_extract_matching_loci_max_n_perc_boundary():
	# A locus with exactly max_n_perc unknown characters is kept, as a
	# background region is. Every window on chr1 has none.
	kwargs = dict(chroms=['chr1'], in_window=10, out_window=10, random_state=0)
	regions = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		max_n_perc=0, **kwargs)
	regions0 = extract_matching_loci("tests/data/test.bed",
		"tests/data/test.fa", **kwargs)

	assert len(regions) == 3
	pandas.testing.assert_frame_equal(regions, regions0)


def test_extract_matching_loci_too_few(tmp_path):
	# Ten 10 bp windows, of which loci cover all but the last two.
	path = tmp_path / "few.fa"
	path.write_text(">chr1\n" + "ACGTTGCATC" * 10 + "\n")
	loci = pandas.DataFrame({'chrom': 'chr1', 'start': range(0, 70, 10),
		'end': range(10, 80, 10)})

	with pytest.warns(TangermemeWarning, match="Only 2 matching loci were "
		"found for 7 loci") as record:
		regions = extract_matching_loci(loci, str(path), in_window=10,
			out_window=10, random_state=0)

	assert tuple(regions['start']) == (80, 90)
	assert record[0].filename == __file__


@pytest.mark.filterwarnings("error::tangermeme.utils.TangermemeWarning")
@pytest.mark.parametrize("gc_bin_width", [0.02, 0.03, 0.035, 0.06, 0.6, 1.0])
def test_extract_matching_loci_gc_bin_width(tmp_path, gc_bin_width):
	# The highest bin holds a GC content of 1 for any width.
	path = tmp_path / "gc.fa"
	path.write_text(">chr1\n" + "G" * 50 + "A" * 50 + "\n")
	loci = pandas.DataFrame({'chrom': ['chr1'], 'start': [0], 'end': [10]})

	regions = extract_matching_loci(loci, str(path), in_window=10,
		out_window=10, gc_bin_width=gc_bin_width, random_state=0)
	assert len(regions) == 1
	if gc_bin_width < 0.6:
		assert regions['start'].item() < 50


def test_extract_matching_loci_paths_and_headers(tmp_path):
	# Paths are taken as strings are, and the lines of a BED file that hold no
	# locus are skipped.
	kwargs = dict(chroms=['chr1'], in_window=10, out_window=10, random_state=0)
	regions0 = extract_matching_loci("tests/data/test.bed",
		"tests/data/test.fa", **kwargs)

	bed = pathlib.Path("tests/data/test.bed")
	path = tmp_path / "header.bed"
	path.write_text('track name="x"\nbrowser position chr1:1-9\n# comment\n' +
		bed.read_text())

	for loci in bed, path, str(path):
		pandas.testing.assert_frame_equal(regions0, extract_matching_loci(loci,
			pathlib.Path("tests/data/test.fa"), **kwargs))


###


def test_extract_matching_loci_n_jobs_parallel():
	regions0 = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		chroms=['chr1'], in_window=10, out_window=10, random_state=0,
		n_jobs=1)
	regions1 = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		chroms=['chr1'], in_window=10, out_window=10, random_state=0,
		n_jobs=2)

	pandas.testing.assert_frame_equal(
		regions0.reset_index(drop=True), regions1.reset_index(drop=True))


def test_extract_matching_loci_chroms_none():
	# Without chroms, the loci are matched on the chromosomes of the peaks,
	# chr1 alone here, as when chroms names them.
	peaks = pandas.DataFrame({
		'chrom': ['chr1', 'chr1', 'chr1'],
		'start': [10, 50, 100],
		'end': [20, 60, 110],
	})

	regions = extract_matching_loci(peaks, "tests/data/test.fa",
		in_window=10, out_window=10, random_state=0)

	assert isinstance(regions, pandas.DataFrame)
	assert tuple(regions.columns) == ('chrom', 'start', 'end')
	assert tuple(regions['chrom']) == ('chr1', 'chr1', 'chr1')
	assert tuple(regions['start']) == (80, 250, 260)
	assert tuple(regions['end']) == (90, 260, 270)

	pandas.testing.assert_frame_equal(regions, extract_matching_loci(peaks,
		"tests/data/test.fa", chroms=['chr1'], in_window=10, out_window=10,
		random_state=0))


##
# Signal from a bigWig whose chr2 is shorter than the FASTA's, chr3 absent,
# and chr6 with a NaN and an infinite interval. Expected values are float64
# sums of the bases written, skipping the bases without a value.
##


@pytest.mark.parametrize("chunk", [1, 50, 10 ** 6])
def test_extract_and_filter_chrom_signal_bitwise(tmp_path, monkeypatch, chunk):
	# Each window's signal is the float64 sum of its middle out_window bases.
	# The values span more than 2**29, so that sum depends on the order, and a
	# window is kept at a threshold of exactly its sum and not just below it.
	import figwig

	monkeypatch.setattr("tangermeme.utils._CHUNK_POSITIONS", chunk)
	rng = numpy.random.RandomState(3)
	track = (rng.choice([-1, 1], size=280) * 10 ** rng.uniform(-12, 12,
		size=280)).astype(numpy.float32)
	path = str(tmp_path / "wide.bw")
	figwig.write_bigwig(path, {'chr1': 280}, 'chr1', [0], track[None])

	for i in range(7):
		total = numpy.sum(track[i*40+5:i*40+35].astype(numpy.float64))
		for threshold, kept in ((total, True), (numpy.nextafter(total,
			-numpy.inf), False)):
			regions = _extract_and_filter_chrom("tests/data/test.fa", "chr1",
				40, 30, bigwig=path, signal_threshold=threshold)
			assert (i in sum(regions.values(), [])) == kept


@pytest.fixture(scope="module")
def match_bigwig(tmp_path_factory):
	rng = numpy.random.RandomState(0)
	sizes = {'chr1': 284, 'chr2': 150, 'chr4': 240, 'chr5': 160, 'chr6': 80}

	tracks, sections = {}, []
	for chrom, length in sizes.items():
		track = numpy.full(length, numpy.nan, dtype=numpy.float32)
		rows, pos = [], 0
		while True:
			pos += int(rng.randint(0, 6))
			width = int(rng.randint(1, 10))
			if pos + width > length:
				break
			rows.append((pos, pos + width, float(numpy.float32(rng.uniform(-2,
				6)))))
			pos += width

		if chrom == 'chr6':
			rows[0] = (rows[0][0], rows[0][1], float('nan'))
			rows[1] = (rows[1][0], rows[1][1], float('inf'))

		for start, end, value in rows:
			track[start:end] = value

		sections += [(chrom, 1, 0, 0, rows[k:k+20]) for k in range(0, len(rows),
			20)]
		tracks[chrom] = track

	path = str(tmp_path_factory.mktemp("match") / "signal.bw")
	write_raw_bigwig(path, sizes, sections)
	return path, tracks


def _expected_counts(tracks, coords):
	return numpy.array([numpy.nansum(tracks[chrom][start:end].astype(
		numpy.float64)) if chrom in tracks else numpy.nan
		for chrom, start, end in coords])


def test_counts_from_coords(match_bigwig):
	# Covers windows without signal (0), past the bigWig's chromosome end,
	# on a chromosome the bigWig lacks (NaN), over NaN values (skipped), and
	# of different widths, including 0, in one call.
	path, tracks = match_bigwig
	rng = numpy.random.RandomState(1)

	coords = []
	for chrom in ['chr1', 'chr2', 'chr3', 'chr4', 'chr6']:
		for _ in range(40):
			start = int(rng.randint(0, 200 if chrom != 'chr6' else 70))
			coords.append((chrom, start, start + int(rng.randint(0, 50))))
	coords += [('chr2', 140, 170), ('chr2', 150, 160), ('chr2', 155, 156),
		('chr6', 0, 20)]

	counts = _counts_from_coords(path, coords)
	expected = _expected_counts(tracks, coords)

	assert counts.dtype == numpy.float64
	assert counts.shape == (len(coords),)
	assert counts.tobytes() == expected.tobytes()
	assert numpy.isnan(counts[[c == 'chr3' for c, _, _ in coords]]).all()
	assert numpy.isinf(counts[-1])


def test_counts_from_coords_past_chrom_end_bitwise(tmp_path):
	# A region past the chromosome end sums the bases before the end, in the
	# order a slice does. A float64 sum of float32 values is exact in any
	# order unless they span more than about 2**29, as these values do.
	import figwig

	rng = numpy.random.RandomState(2)
	track = (rng.choice([-1, 1], size=1000) * 10 ** rng.uniform(-12, 12,
		size=1000)).astype(numpy.float32)
	path = str(tmp_path / "wide.bw")
	figwig.write_bigwig(path, {'chr1': 1000}, 'chr1', [0], track[None])

	coords = [('chr1', start, start + width) for start in (0, 300, 700, 990)
		for width in (700, 1500, 2114)]
	counts = _counts_from_coords(path, coords)
	expected = _expected_counts({'chr1': track}, coords)
	assert counts.tobytes() == expected.tobytes()


def test_counts_from_coords_generator(match_bigwig):
	path, tracks = match_bigwig
	coords = [('chr1', 10, 30), ('chr4', 100, 101), ('chr3', 5, 9)]

	counts = _counts_from_coords(path, (c for c in coords))
	assert counts.tobytes() == _expected_counts(tracks, coords).tobytes()


@pytest.mark.parametrize("chrom", ["chr1", "chr6"])
@pytest.mark.parametrize("in_window, out_window", [(20, 20), (20, 18), (10, 4),
	(9, 9), (9, 2)])
@pytest.mark.parametrize("threshold", [0.0, 10.0])
def test_extract_and_filter_chrom_bigwig(match_bigwig, chrom, in_window,
	out_window, threshold):
	# The windows kept are those without the signal filter whose middle
	# out_window bases sum to at most the threshold.
	path, tracks = match_bigwig
	regions = _extract_and_filter_chrom("tests/data/test.fa", chrom, in_window,
		out_window, max_n_perc=1.0, bigwig=path, signal_threshold=threshold)
	unfiltered = _extract_and_filter_chrom("tests/data/test.fa", chrom,
		in_window, out_window, max_n_perc=1.0)

	left = (in_window - out_window) // 2
	counts = _expected_counts(tracks, [(chrom, i * in_window + left, i *
		in_window + left + out_window) for i in range(len(tracks[chrom]) //
		in_window)])

	expected = {gc: [i for i in idxs if counts[i] <= threshold]
		for gc, idxs in unfiltered.items()}
	assert regions == {gc: idxs for gc, idxs in expected.items() if idxs}


def test_extract_and_filter_chrom_bigwig_shorter_chrom(match_bigwig):
	# The bigWig's chr2 is 150 bases and the FASTA's 211, so the windows past
	# 150 have no signal. This used to fail to broadcast.
	path, tracks = match_bigwig
	regions = _extract_and_filter_chrom("tests/data/test.fa", "chr2", 10, 4,
		max_n_perc=1.0, bigwig=path, signal_threshold=0.0)
	unfiltered = _extract_and_filter_chrom("tests/data/test.fa", "chr2", 10, 4,
		max_n_perc=1.0)

	track = numpy.full(211, numpy.nan, dtype=numpy.float32)
	track[:150] = tracks['chr2']
	counts = _expected_counts({'chr2': track}, [('chr2', i * 10 + 3, i * 10 + 7)
		for i in range(21)])

	expected = {gc: [i for i in idxs if counts[i] <= 0.0]
		for gc, idxs in unfiltered.items()}
	assert regions == {gc: idxs for gc, idxs in expected.items() if idxs}
	assert any(i >= 15 for idxs in regions.values() for i in idxs)


def test_extract_and_filter_chrom_bigwig_missing_chrom(match_bigwig):
	# A chromosome the bigWig lacks has no windows to draw from.
	path, _ = match_bigwig
	assert _extract_and_filter_chrom("tests/data/test.fa", "chr3", 10, 4,
		bigwig=path, signal_threshold=1e9) == {}


@pytest.mark.parametrize("in_window, out_window", [(10, 4), (20, 18)])
def test_extract_matching_loci_bigwig_no_filter(tmp_path, in_window,
	out_window):
	# With 1.0 at every base, a large signal_beta puts the threshold above
	# every window's signal, so the loci match those drawn without a bigWig.
	import figwig

	sizes = {'chr1': 284, 'chr2': 211, 'chr4': 240, 'chr6': 80}
	path = str(tmp_path / "ones.bw")
	figwig.write_bigwig(path, sizes, list(sizes), [0] * len(sizes),
		numpy.ones(len(sizes)), ends=list(sizes.values()))

	kwargs = dict(in_window=in_window, out_window=out_window, max_n_perc=1.0,
		chroms=list(sizes), random_state=0)

	expected = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		**kwargs)
	result = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		bigwig=path, signal_beta=2.0, **kwargs)

	assert len(result) > 0
	pandas.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("in_window, out_window", [(10, 4), (10, 10)])
def test_extract_matching_loci_bigwig_filter(match_bigwig, in_window,
	out_window):
	# With signal_beta of 0 the threshold is 0, so every locus drawn has no
	# positive signal in its middle out_window bases.
	path, tracks = match_bigwig
	result = extract_matching_loci("tests/data/test.bed", "tests/data/test.fa",
		in_window=in_window, out_window=out_window, max_n_perc=1.0, bigwig=path,
		signal_beta=0.0, chroms=['chr1', 'chr2', 'chr4', 'chr6'],
		random_state=0)

	left = (in_window - out_window) // 2
	assert len(result) > 0
	counts = _expected_counts(tracks, [(chrom, start + left,
		start + left + out_window) for chrom, start in zip(result['chrom'],
		result['start'])])
	assert (counts <= 0).all()

