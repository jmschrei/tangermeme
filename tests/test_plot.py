# test_plot.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>


import matplotlib
matplotlib.use("Agg")

import warnings

import numpy
import torch
import pytest
import pandas

import matplotlib.pyplot as plt

from tangermeme.utils import one_hot_encode
from tangermeme.utils import TangermemeWarning

from tangermeme.plot import plot_logo
from tangermeme.plot import plot_pwm
from tangermeme.plot import interactive_logo
from tangermeme.plot import _base_path
from tangermeme.plot import get_glyph_path
from tangermeme.plot import _format_tooltip_value


@pytest.fixture(autouse=True)
def _close_figures():
	yield
	plt.close("all")


@pytest.fixture
def X_attr():
	torch.manual_seed(0)
	return torch.randn(4, 50)


###


def test_plot_logo_smoke_onehot():
	# One glyph per position, since the zeros fall below the height threshold,
	# in the default color of its character.
	sequence = "ACGTACGTACGTACGTACGT"
	X = one_hot_encode(sequence).type(torch.float32)
	ax = plot_logo(X)

	assert len(ax.collections) >= 1
	assert len(ax.collections[0].get_paths()) == 20

	colors = {'A': [0, .5, 0], 'C': [0, 0, 1], 'G': [1, .65, 0], 'T': [1, 0, 0]}
	numpy.testing.assert_array_equal(ax.collections[0].get_facecolors()[:, :3],
		[colors[char] for char in sequence])


def test_plot_logo_smoke_random_attributions(X_attr):
	ax = plot_logo(X_attr)

	assert ax is not None
	ylo, yhi = ax.get_ylim()
	assert ylo < 0 < yhi


def test_plot_logo_numpy_input(X_attr):
	ax = plot_logo(X_attr.numpy())
	_, ax_tensor = plt.subplots()
	plot_logo(X_attr, ax=ax_tensor)

	paths = ax.collections[0].get_paths()
	paths_tensor = ax_tensor.collections[0].get_paths()
	assert len(paths) == len(paths_tensor)
	for path, path_tensor in zip(paths, paths_tensor):
		numpy.testing.assert_array_equal(path.vertices, path_tensor.vertices)

	numpy.testing.assert_array_equal(ax.collections[0].get_facecolors(),
		ax_tensor.collections[0].get_facecolors())


def test_plot_logo_start_end_slicing(X_attr):
	ax = plot_logo(X_attr, start=10, end=40)
	_, ax_slice = plt.subplots()
	plot_logo(X_attr[:, 10:40], ax=ax_slice)

	assert ax.get_xlim() == (-0.1, 30)

	paths = ax.collections[0].get_paths()
	paths_slice = ax_slice.collections[0].get_paths()
	assert len(paths) == len(paths_slice)
	for path, path_slice in zip(paths, paths_slice):
		numpy.testing.assert_array_equal(path.vertices, path_slice.vertices)

	numpy.testing.assert_array_equal(ax.collections[0].get_facecolors(),
		ax_slice.collections[0].get_facecolors())


def _drawn(ax):
	"""The limits, glyphs, colors, labels and bars drawn on an axes."""

	glyphs = ax.collections[0]
	return (ax.get_xlim(), ax.get_ylim(),
		[path.vertices.tolist() for path in glyphs.get_paths()],
		glyphs.get_facecolors().tolist(),
		[(text.get_text(), text.get_position()) for text in ax.texts],
		[line.get_xydata().tolist() for line in ax.lines])


@pytest.mark.parametrize("func", [plot_logo, interactive_logo])
@pytest.mark.parametrize("window, full", [
	({'start': 10}, {'start': 10, 'end': 50}),
	({'end': 40}, {'start': 0, 'end': 40}),
	({'start': 0}, {}),
	({'end': 50}, {}),
])
def test_logo_one_sided_window(X_attr, func, window, full):
	"""Leaving out `start` or `end` is the same as giving that end of the
	sequence."""

	if func is interactive_logo:
		pytest.importorskip("mpld3")

	annotations = pandas.DataFrame({'motif_name': ['a', 'b'],
		'start': [12, 30], 'end': [20, 38], 'score': [1.0, 2.0]})
	color = numpy.arange(50.0)
	_, ax = plt.subplots()
	_, ax_full = plt.subplots()

	func(X_attr, ax=ax, annotations=annotations, color=color, **window)
	func(X_attr, ax=ax_full, annotations=annotations, color=color, **full)

	length = full.get('end', 50) - full.get('start', 0)
	assert ax.get_xlim() == (-0.1, length)
	assert len(ax.texts) == 2
	assert _drawn(ax) == _drawn(ax_full)


@pytest.mark.parametrize("layout", [None, 'tight'])
def test_plot_logo_annotation_draws(X_attr, monkeypatch, layout):
	"""The figure is drawn once however many annotations there are, but for
	every label and bar when a layout engine can move the axes."""

	from matplotlib.backends.backend_agg import FigureCanvasAgg

	draws = []
	draw = FigureCanvasAgg.draw
	monkeypatch.setattr(FigureCanvasAgg, "draw",
		lambda self: (draws.append(1), draw(self)))

	annotations = pandas.DataFrame({'motif_name': ['a', 'b', 'c'],
		'start': [5, 6, 30], 'end': [12, 14, 38], 'score': [1.0, 2.0, 3.0]})
	_, ax = plt.subplots(layout=layout)
	plot_logo(X_attr, ax=ax, annotations=annotations)

	assert len(ax.texts) == len(ax.lines) == 3
	assert len(draws) == (1 if layout is None else 6)


def test_plot_logo_all_zero_attributions():
	X = torch.zeros(4, 30)
	ax = plot_logo(X)
	assert ax is not None


def test_plot_logo_color_string(X_attr):
	ax = plot_logo(X_attr, color="red")
	facecolors = ax.collections[0].get_facecolors()

	assert len(facecolors) > 0
	numpy.testing.assert_array_equal(facecolors,
		numpy.tile(matplotlib.colors.to_rgba('red'), (len(facecolors), 1)))


def test_plot_logo_ax_passed():
	X = one_hot_encode("ACGT" * 10).type(torch.float32)

	fig, ax_in = plt.subplots()
	ax_out = plot_logo(X, ax=ax_in)
	assert ax_out is ax_in


def test_plot_logo_alphabet_custom():
	# A character outside A, C, G and T is drawn gray by the default coloring.
	alphabet = ['A', 'C', 'G', 'T', 'N']
	X = torch.zeros(5, 20)
	X[0, :] = 1.0
	X[4, :10] = 0.5

	ax = plot_logo(X, alphabet=alphabet)
	facecolors = ax.collections[0].get_facecolors()[:, :3]
	assert len(facecolors) == 30
	assert (facecolors == [0.5, 0.5, 0.5]).all(axis=1).sum() == 10
	assert (facecolors == [0, 0.5, 0]).all(axis=1).sum() == 20


@pytest.mark.parametrize("color, expected", [
	(["red"] * 10 + ["blue"] * 10, numpy.concatenate([
		numpy.tile([1.0, 0.0, 0.0, 1.0], (10, 1)),
		numpy.tile([0.0, 0.0, 1.0, 1.0], (10, 1))])),
	(numpy.tile([0.2, 0.4, 0.6, 1.0], (20, 1)),
		numpy.tile([0.2, 0.4, 0.6, 1.0], (20, 1))),
	(numpy.tile([0.2, 0.4, 0.6], (20, 1)),
		numpy.tile([0.2, 0.4, 0.6, 1.0], (20, 1)))
], ids=["name_list", "rgba_array", "rgb_without_alpha"])
def test_plot_logo_color_per_position(color, expected):
	X = one_hot_encode("ACGT" * 5).type(torch.float32)

	ax = plot_logo(X, color=color)
	facecolors = ax.collections[0].get_facecolors()

	assert len(facecolors) == 20
	numpy.testing.assert_array_almost_equal(facecolors, expected)


@pytest.mark.parametrize("kwargs, vmin, vmax", [
	({}, 0.0, 1.0),
	({"color_vmin": -1.0, "color_vmax": 2.0}, -1.0, 2.0)
], ids=["default", "vmin_vmax"])
def test_plot_logo_color_per_position_scalar_cmap(kwargs, vmin, vmax):
	X = one_hot_encode("ACGT" * 5).type(torch.float32)
	values = numpy.linspace(0.0, 1.0, 20)

	ax = plot_logo(X, color=values, color_cmap="viridis", **kwargs)
	facecolors = ax.collections[0].get_facecolors()

	cmap = plt.get_cmap("viridis")
	norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
	expected = cmap(norm(values))

	numpy.testing.assert_array_almost_equal(facecolors, expected)


def test_plot_logo_color_per_position_sliced():
	X = one_hot_encode("ACGT" * 5).type(torch.float32)
	colors = ["red"] * 5 + ["blue"] * 10 + ["green"] * 5

	ax = plot_logo(X, color=colors, start=5, end=15)
	facecolors = ax.collections[0].get_facecolors()

	assert len(facecolors) == 10
	numpy.testing.assert_array_almost_equal(facecolors,
		numpy.tile([0.0, 0.0, 1.0, 1.0], (10, 1)))


def test_plot_logo_color_dict_still_per_character():
	X = one_hot_encode("ACGT").type(torch.float32)
	color = {'A': 'red', 'C': 'blue', 'G': 'green', 'T': 'black'}

	ax = plot_logo(X, color=color)
	facecolors = ax.collections[0].get_facecolors()

	expected = numpy.array([
		matplotlib.colors.to_rgba('red'),
		matplotlib.colors.to_rgba('blue'),
		matplotlib.colors.to_rgba('green'),
		matplotlib.colors.to_rgba('black'),
	])
	numpy.testing.assert_array_almost_equal(facecolors, expected)


def test_plot_logo_color_length_mismatch_warns_and_falls_back():
	X = one_hot_encode("ACGT" * 5).type(torch.float32)

	with pytest.warns(TangermemeWarning):
		ax = plot_logo(X, color=["red"] * 5)

	facecolors = ax.collections[0].get_facecolors()
	assert len(facecolors) == 20

	# Falls back to the standard per-character coloring, not a single red.
	assert not numpy.allclose(facecolors,
		numpy.tile([1.0, 0.0, 0.0, 1.0], (20, 1)))


def test_plot_logo_color_array_matching_alphabet_length_is_per_position():
	# A length-4 array on a length-4 sequence is treated as per-position
	# coloring (not a single RGBA color) and must not warn.
	X = one_hot_encode("ACGT").type(torch.float32)
	colors = ["red", "green", "blue", "black"]

	with warnings.catch_warnings():
		warnings.simplefilter("error")
		ax = plot_logo(X, color=colors)

	facecolors = ax.collections[0].get_facecolors()
	expected = numpy.array([matplotlib.colors.to_rgba(c) for c in colors])
	numpy.testing.assert_array_almost_equal(facecolors, expected)


def test_interactive_logo_passes_per_position_color_through():
	pytest.importorskip("mpld3")
	X = one_hot_encode("ACGT" * 5).type(torch.float32)
	colors = ["red"] * 20

	ax = interactive_logo(X, color=colors)
	facecolors = ax.collections[0].get_facecolors()

	numpy.testing.assert_array_almost_equal(facecolors,
		numpy.tile([1.0, 0.0, 0.0, 1.0], (20, 1)))


def test_interactive_logo_forwards_color_cmap_and_bounds():
	pytest.importorskip("mpld3")
	X = one_hot_encode("ACGT" * 5).type(torch.float32)
	values = numpy.linspace(0.0, 1.0, 20)

	ax = interactive_logo(X, color=values, color_cmap="plasma",
		color_vmin=-1.0, color_vmax=2.0)
	facecolors = ax.collections[0].get_facecolors()

	cmap = plt.get_cmap("plasma")
	norm = matplotlib.colors.Normalize(vmin=-1.0, vmax=2.0)
	expected = cmap(norm(values))

	numpy.testing.assert_array_almost_equal(facecolors, expected)


###


def test_base_path_cache():
	verts0, codes0 = _base_path('A')
	verts1, codes1 = _base_path('A')

	assert verts0 is verts1
	assert codes0 is codes1


@pytest.mark.parametrize("char", ['A', 'C', 'G', 'T'])
def test_get_glyph_path_returns_path(char):
	# The glyph fills the box (x, y, x + width, y + height), and a flipped
	# glyph is its mirror image across the box's horizontal midline.
	from matplotlib.path import Path as MplPath
	x, y, width, height = 3.0, -2.0, 0.95, 1.5

	p = get_glyph_path(char, x=x, y=y, width=width, height=height)
	p_flip = get_glyph_path(char, x=x, y=y, width=width, height=height,
		flip=True)
	assert isinstance(p, MplPath)

	for path in p, p_flip:
		numpy.testing.assert_allclose(path.get_extents().extents,
			[x, y, x + width, y + height], atol=1e-12)

	numpy.testing.assert_array_equal(p_flip.vertices[:, 0], p.vertices[:, 0])
	numpy.testing.assert_allclose(p_flip.vertices[:, 1],
		2 * y + height - p.vertices[:, 1], atol=1e-12)


###


def test_plot_pwm_smoke():
	pwm = numpy.array([
		[0.7, 0.1, 0.1, 0.1],
		[0.1, 0.7, 0.1, 0.1],
		[0.1, 0.1, 0.7, 0.1],
		[0.1, 0.1, 0.1, 0.7],
	]).T
	ax = plot_pwm(pwm, name="toy")

	# Each column holds 2 - H(0.7, 0.1, 0.1, 0.1) bits, the height of the
	# tallest stack.
	p = numpy.array([0.7, 0.1, 0.1, 0.1])
	ic = 2 + numpy.sum(p * numpy.log2(p))

	assert ax.get_title() == "toy"
	assert ax.get_ylim() == pytest.approx((0, ic), abs=1e-5)


def test_plot_pwm_alphabet(monkeypatch):
	# The characters come from `alphabet`, and a position holding a single
	# character out of K has log2(K) bits.
	import tangermeme.plot

	drawn = []

	def spy(char, *args, **kwargs):
		drawn.append(char)
		return get_glyph_path(char, *args, **kwargs)

	monkeypatch.setattr(tangermeme.plot, "get_glyph_path", spy)

	for alphabet in ("ACGU", "ACDEF"):
		drawn.clear()
		_, ax = plt.subplots()
		plot_pwm(numpy.eye(len(alphabet)), ax=ax, alphabet=list(alphabet))

		assert drawn == list(alphabet)
		assert ax.get_ylim() == pytest.approx((0, numpy.log2(len(alphabet))),
			abs=1e-5)


def test_place_new_box_does_not_mutate_input():
	from tangermeme.plot import place_new_box
	from matplotlib.transforms import Bbox

	box = Bbox.from_extents(0.0, 0.0, 10.0, 5.0)
	original = (box.x0, box.y0, box.x1, box.y1)

	# A new box goes one box height below `box`, then a height lower for each
	# step until it overlaps no box in the list.
	height = 5.0

	# Empty box_list path.
	new_box, steps = place_new_box(box, [])
	assert (box.x0, box.y0, box.x1, box.y1) == original, \
		"place_new_box mutated the caller's box on the empty path"
	assert new_box is not box, "expected a fresh Bbox to be returned"
	assert tuple(new_box.extents) == (0.0, -height, 10.0, 0.0)
	assert steps == 0

	# Non-empty box_list path: same guarantee under the overlap loop.
	overlap = Bbox.from_extents(0.0, -5.0, 10.0, 0.0)
	box2 = Bbox.from_extents(0.0, 0.0, 10.0, 5.0)
	original2 = (box2.x0, box2.y0, box2.x1, box2.y1)
	new_box, steps = place_new_box(box2, [overlap])
	assert (box2.x0, box2.y0, box2.x1, box2.y1) == original2
	assert tuple(new_box.extents) == (0.0, -2 * height, 10.0, -height)
	assert steps == 1


def test_place_new_bar_does_not_mutate_input():
	from tangermeme.plot import place_new_bar
	from matplotlib.transforms import Bbox

	box = Bbox.from_extents(0.0, 5.0, 10.0, 5.0)
	original = (box.x0, box.y0, box.x1, box.y1)

	# A bar stays where it is unless it shares its height with a bar that it
	# overlaps along x, and then moves down y_step for each step.
	new_box, steps = place_new_bar(box, [], y_step=1.0)
	assert (box.x0, box.y0, box.x1, box.y1) == original
	assert new_box is not box
	assert tuple(new_box.extents) == original
	assert steps == 0

	new_box, steps = place_new_bar(box, [Bbox.from_extents(*original)],
		y_step=1.0)
	assert (box.x0, box.y0, box.x1, box.y1) == original
	assert tuple(new_box.extents) == (0.0, 5.0 - 1.0, 10.0, 5.0 - 1.0)
	assert steps == 1


def test_plot_categorical_scatter_respects_ax():
	from tangermeme.plot import plot_categorical_scatter

	X = torch.tensor([
		[1.0, 0.0, 0.0, 0.0, 0.5],
		[0.0, 1.0, 0.0, 0.0, 0.0],
		[0.0, 0.0, 1.0, 0.0, 0.0],
		[0.0, 0.0, 0.0, 1.0, 0.5],
	])

	fig, (ax1, ax2) = plt.subplots(2, 1)
	returned = plot_categorical_scatter(X, ax=ax2)

	assert returned is ax2, "function did not return the passed ax"
	assert len(ax2.collections) > 0, "expected scatter on ax2"
	assert len(ax1.collections) == 0, "ax1 should be untouched"


def test_plot_categorical_scatter_defaults_to_gca():
	from tangermeme.plot import plot_categorical_scatter

	X = torch.tensor([
		[1.0, 0.0, 0.5],
		[0.0, 1.0, 0.0],
		[0.0, 0.0, 0.0],
		[0.0, 0.0, 0.5],
	])

	fig, ax = plt.subplots()
	plt.sca(ax)
	returned = plot_categorical_scatter(X)
	assert returned is ax


def test_plot_categorical_scatter_colors():
	from tangermeme.plot import plot_categorical_scatter

	colors = ['red', 'blue', 'black', 'green']
	_, ax = plt.subplots()
	plot_categorical_scatter(torch.eye(4), ax=ax, colors=colors)

	assert len(ax.collections) == 4
	for points, color in zip(ax.collections, colors):
		numpy.testing.assert_array_equal(points.get_facecolors(),
			[matplotlib.colors.to_rgba(color)])


def test_plot_pwm_respects_ax():
	pwm = numpy.full((4, 6), 0.25)

	fig, (ax1, ax2) = plt.subplots(2, 1)
	returned = plot_pwm(pwm, ax=ax2)

	assert returned is ax2, "plot_pwm did not return the passed ax"
	# A uniform PWM has zero IC, but plot_logo still sets the axis labels.
	assert ax2.get_ylabel() == "Information Content (Bits)"
	assert ax1.get_ylabel() == ""


def test_plot_pwm_defaults_to_gca():
	pwm = numpy.full((4, 6), 0.25)

	fig, ax = plt.subplots()
	plt.sca(ax)
	returned = plot_pwm(pwm)
	assert returned is ax


def test_plot_pwm_does_not_call_show(monkeypatch):
	# plot_pwm no longer calls plt.show() unconditionally.
	called = []
	monkeypatch.setattr(plt, "show", lambda *a, **k: called.append(True))

	pwm = numpy.full((4, 6), 0.25)
	fig, ax = plt.subplots()
	plot_pwm(pwm, ax=ax)

	assert called == [], "plot_pwm should not call plt.show()"


def test_plot_attributions_uses_provided_func():
	# func used to be ignored in favor of a hard-coded deep_lift_shap.
	from tangermeme.plot import plot_attributions

	calls = []

	def fake_attribute(model, X, **kwargs):
		calls.append((model, tuple(X.shape)))
		return X * 0.0

	from tests.toy_models import FlattenDense
	torch.manual_seed(0)
	model = FlattenDense()
	X = torch.zeros(1, 4, 20)
	X[0, 0] = 1.0

	axs, X_attrs = plot_attributions(model, X, func=fake_attribute)

	assert len(calls) == 1, "fake_attribute should have been called once"
	assert calls[0][0] is model
	assert X_attrs.shape == X.shape
	assert torch.equal(X_attrs, torch.zeros(1, 4, 20))


###
# interactive_logo
###


@pytest.fixture
def annotations():
	return pandas.DataFrame({
		'name': ['GATA2', 'TAL1', 'SP1'],
		'start': [5, 20, 35],
		'end': [12, 28, 42],
		'strand': ['+', '-', '+'],
		'attribution': [0.42, 0.31, 0.9],
		'p-value': [1e-5, 3.2e-3, 1e-12],
		'annotation_p-value': [2e-4, 1e-2, 5e-9],
	})


def test_format_tooltip_value_float():
	assert _format_tooltip_value(1e-12) == "1e-12"
	assert _format_tooltip_value(numpy.float64(3.2e-3)) == "0.0032"


def test_format_tooltip_value_non_float():
	assert _format_tooltip_value("+") == "+"
	assert _format_tooltip_value(7) == "7"


def test_interactive_logo_returns_ax(X_attr, annotations):
	pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	returned = interactive_logo(X_attr, ax=ax, annotations=annotations)
	assert returned is ax


def test_interactive_logo_draws_one_box_per_annotation(X_attr, annotations):
	pytest.importorskip("mpld3")
	from matplotlib.collections import PatchCollection

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations)

	patch_collections = [c for c in ax.collections
		if isinstance(c, PatchCollection)]
	assert len(patch_collections) == 1
	assert len(patch_collections[0].get_paths()) == len(annotations)


def test_interactive_logo_draws_corner_labels(X_attr, annotations):
	pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations)

	texts = [t.get_text() for t in ax.texts]
	assert "GATA2" in texts
	assert "TAL1" in texts
	assert "SP1" in texts


def test_interactive_logo_tooltip_contents(X_attr, annotations):
	mpld3 = pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations)

	html = mpld3.fig_to_html(fig)
	assert "htmltooltip" in html
	assert "GATA2" in html
	assert "length:" in html
	# All extra columns are surfaced, including both p-values.
	assert "1e-12" in html
	assert "5e-09" in html or "5e-9" in html
	assert "strand:" in html
	# The seqlet caller's bare columns are relabeled in the tooltip.
	assert "seqlet attribution:" in html
	assert "seqlet p-value:" in html


def test_interactive_logo_none_annotations_draws_no_boxes(X_attr):
	pytest.importorskip("mpld3")
	from matplotlib.collections import PatchCollection

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=None)

	patch_collections = [c for c in ax.collections
		if isinstance(c, PatchCollection)]
	assert len(patch_collections) == 0


def test_interactive_logo_filters_out_of_view_annotations(X_attr, annotations):
	pytest.importorskip("mpld3")
	from matplotlib.collections import PatchCollection

	fig, ax = plt.subplots()
	# Window [15, 50) drops GATA2 (start 5) and keeps TAL1 and SP1.
	interactive_logo(X_attr, ax=ax, annotations=annotations, start=15, end=50)

	patch_collections = [c for c in ax.collections
		if isinstance(c, PatchCollection)]
	assert len(patch_collections[0].get_paths()) == 2

	texts = [t.get_text() for t in ax.texts]
	assert "GATA2" not in texts
	assert "TAL1" in texts


def test_interactive_logo_box_alpha(X_attr, annotations):
	pytest.importorskip("mpld3")
	from matplotlib.collections import PatchCollection

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations, box_alpha=0.5)

	pc = [c for c in ax.collections if isinstance(c, PatchCollection)][0]
	facecolors = pc.get_facecolors()
	assert numpy.allclose(facecolors[:, 3], 0.5)


def test_plot_logo_respects_ylim(X_attr, annotations):
	fig, ax = plt.subplots()
	plot_logo(X_attr, ax=ax, ylim=(-2, 3))
	assert ax.get_ylim() == (-2, 3)

	fig, ax = plt.subplots()
	plot_logo(X_attr, ax=ax, annotations=annotations, score_key='attribution',
		ylim=(-2, 3))
	assert ax.get_ylim() == (-2, 3)

	fig, ax = plt.subplots()
	plot_logo(X_attr, ax=ax, annotations=annotations, score_key='attribution',
		ylim=2)
	assert ax.get_ylim() == (-2, 2)


def test_interactive_logo_respects_ylim(X_attr, annotations):
	pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations, ylim=(-2, 2))
	assert ax.get_ylim() == (-2, 2)


@pytest.mark.parametrize("kwargs, background", [
	({}, "background: rgba(255, 255, 255"),
	({"tooltip_css": ".mpld3-tooltip { background: black; }"},
		"background: black")
], ids=["default", "custom"])
def test_interactive_logo_tooltip_css(X_attr, annotations, kwargs, background):
	mpld3 = pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations, **kwargs)

	html = mpld3.fig_to_html(fig)
	assert ".mpld3-tooltip" in html
	assert background in html
	if kwargs:
		assert "background: rgba(255, 255, 255" not in html


@pytest.mark.parametrize("grid", [True, False])
def test_interactive_logo_overrides_dark_rcparam_grid(X_attr, annotations,
	grid, monkeypatch):
	mpld3 = pytest.importorskip("mpld3")
	# Under a style with a default grid, the x grid is cleared and the y grid
	# is drawn only with grid, which defaults to True.
	monkeypatch.setitem(matplotlib.rcParams, "axes.grid", True)

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations,
		**({} if grid else {"grid": False}))

	xgrid = ax.xaxis.get_gridlines()
	ygrid = ax.yaxis.get_gridlines()
	assert all(not line.get_visible() for line in xgrid)
	assert all(line.get_visible() == grid for line in ygrid)

	# mpld3 does not apply the grid color to gridlines, so the function
	# injects a light stroke as CSS when the grid is drawn.
	html = mpld3.fig_to_html(fig)
	assert (".mpld3-ygrid .tick line" in html) == grid
	if grid:
		assert "stroke: #c4c4c4 !important" in html


@pytest.mark.parametrize("despine", [True, False])
def test_interactive_logo_despine(X_attr, annotations, despine):
	mpld3 = pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations,
		**({} if despine else {"despine": False}))

	# Left spine hidden on the matplotlib side; mpld3 axis lines hidden via CSS.
	# The default is despine=True.
	assert ax.spines['left'].get_visible() == (not despine)
	html = mpld3.fig_to_html(fig)
	assert (".mpld3-xaxis path" in html) == despine
	if despine:
		assert "display: none !important" in html


@pytest.mark.parametrize("kwargs, linewidth", [({}, 0),
	({"box_linewidth": 2}, 2)], ids=["default", "positive"])
def test_interactive_logo_box_linewidth(X_attr, annotations, kwargs,
	linewidth):
	pytest.importorskip("mpld3")
	from matplotlib.collections import PatchCollection

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations, **kwargs)

	pc = [c for c in ax.collections if isinstance(c, PatchCollection)][0]
	assert numpy.allclose(pc.get_linewidth(), linewidth)


def test_interactive_logo_coordinates_have_commas_no_scientific():
	mpld3 = pytest.importorskip("mpld3")
	# In a typical genomic window, float positions over 1000 would render in
	# scientific notation (e.g. 1.03e+03) under the default formatter.
	X_attr = torch.randn(4, 3000)
	annot = pandas.DataFrame({
		'motif_name': ['GATA2'],
		'start': [1030.0],
		'end': [1085.0],
		'p-value': [1e-12],
	})

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annot)

	html = mpld3.fig_to_html(fig)
	assert "start: 1,030" in html
	assert "end: 1,085" in html
	assert "1.03e+03" not in html
	# length still comma-formatted, p-values still scientific.
	assert "length: 55" in html
	assert "1e-12" in html


def test_interactive_logo_index_labels_without_name():
	mpld3 = pytest.importorskip("mpld3")
	# A seqlet-caller frame (no `name` column): boxes are labeled by index and
	# the bare columns are relabeled in the tooltip.
	X_attr = torch.randn(4, 50)
	annot = pandas.DataFrame({
		'start': [5, 25],
		'end': [12, 33],
		'attribution': [0.42, 0.91],
		'p-value': [1e-5, 1e-9],
	})

	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annot)

	texts = [t.get_text() for t in ax.texts]
	assert "0" in texts
	assert "1" in texts

	html = mpld3.fig_to_html(fig)
	assert "seqlet attribution:" in html
	assert "seqlet p-value:" in html


def test_interactive_logo_label_false_draws_no_corner_text(X_attr, annotations):
	mpld3 = pytest.importorskip("mpld3")
	fig, ax = plt.subplots()
	interactive_logo(X_attr, ax=ax, annotations=annotations, label=False)

	assert len(ax.texts) == 0
	html = mpld3.fig_to_html(fig)
	assert "htmltooltip" in html
	assert "GATA2" in html


def test_plot_attributions_packed():
	from tangermeme.plot import plot_attributions
	from tangermeme.utils import PackedSequence
	from tangermeme.utils import random_one_hot

	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 3, 5), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(3 * 26, 1))
	X = random_one_hot((2, 4, 30), random_state=0).float()
	kwargs = {"n_shuffles": 3, "random_state": 0, "device": "cpu"}

	_, X_attrs = plot_attributions(model, X, attribute_kwargs=kwargs)
	_, X_attrs_packed = plot_attributions(model, PackedSequence.from_one_hot(X),
		attribute_kwargs=kwargs)
	assert torch.equal(X_attrs_packed, X_attrs)

	_, X_attrs = plot_attributions([model, model], X[0],
		attribute_kwargs=kwargs)
	_, X_attrs_packed = plot_attributions([model, model],
		PackedSequence.from_one_hot(X[0]), attribute_kwargs=kwargs)
	assert torch.equal(X_attrs_packed, X_attrs)
	plt.close('all')


def test_plot_attributions_packed_user_func():
	# A func of the user's is given the int8 one-hot encoding of a packed X.
	from tangermeme.plot import plot_attributions
	from tangermeme.utils import PackedSequence
	from tangermeme.utils import random_one_hot

	seen = []

	def func(model, X, **kwargs):
		seen.append(X.dtype)
		return X.float() * 2

	X = random_one_hot((2, 4, 30), random_state=0)
	_, X_attrs = plot_attributions([None, None], X[0], func=func)
	axs, X_attrs_packed = plot_attributions([None, None],
		PackedSequence.from_one_hot(X[0]), func=func)

	assert seen[2:] == [torch.int8, torch.int8]
	assert torch.equal(X_attrs, (X[0].float() * 2).repeat(2, 1, 1))
	assert torch.equal(X_attrs_packed, X_attrs)

	# Each logo draws one glyph of height 2 at each position.
	for ax in axs:
		assert ax.get_ylim() == (0.0, 2.0)


@pytest.mark.parametrize("func", [plot_logo, interactive_logo])
@pytest.mark.parametrize("window", [{}, {'start': 10, 'end': 40}])
def test_logo_draws_annotations_at_window_edges(X_attr, func, window):
	"""An annotation that starts at the first position drawn or ends at the
	last one lies inside the window, so it is drawn. One that crosses an edge
	is not."""

	if func is interactive_logo:
		pytest.importorskip("mpld3")

	start, end = window.get('start', 0), window.get('end', 50)
	annotations = pandas.DataFrame({
		'name': ['first', 'middle', 'last', 'before', 'after'],
		'start': [start, 20, end - 6, start - 1, end - 5],
		'end': [start + 6, 28, end, start + 5, end + 1],
		'score': [1.0, 2.0, 3.0, 4.0, 5.0]})

	_, ax = plt.subplots()
	func(X_attr, ax=ax, annotations=annotations, **window)

	names = {text.get_text().split("\n")[0] for text in ax.texts}
	assert names == {'first', 'middle', 'last'}


def test_plot_logo_integer_scores(X_attr):
	"""Integer scores are written as the same floats are."""

	labels = []
	for dtype in int, float:
		annotations = pandas.DataFrame({'motif_name': ['a', 'b'],
			'start': [5, 30], 'end': [12, 38],
			'score': numpy.array([3, 12], dtype=dtype)})
		_, ax = plt.subplots()
		plot_logo(X_attr, ax=ax, annotations=annotations)
		labels.append([text.get_text() for text in ax.texts])

	assert labels[0] == labels[1]
	assert len(labels[0]) == 2
