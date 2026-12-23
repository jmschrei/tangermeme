# test_deep_lift_shap.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(0)


import numpy
import pytest
import warnings
import types

from functools import partial

from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence

from tangermeme.ersatz import substitute
from tangermeme.ersatz import shuffle
from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.ersatz import local_dinucleotide_shuffle

from tangermeme.deep_lift_shap import hypothetical_attributions
from tangermeme.deep_lift_shap import deep_lift_shap
from tangermeme.pisa import pisa
from tangermeme.deep_lift_shap import _captum_deep_lift_shap
from tangermeme.deep_lift_shap import _f_hook
from tangermeme.deep_lift_shap import _b_hook
from tangermeme._deep_lift_utils import _nonlinear
from tangermeme._deep_lift_utils import _maxpool
from tangermeme._deep_lift_utils import _windows_overlap
from tangermeme._deep_lift_utils import _is_dilated
from tangermeme._deep_lift_utils import _bilinear
from tangermeme._deep_lift_utils import _glu
from tangermeme._deep_lift_utils import _build_nonlinear_ops
from tangermeme._deep_lift_utils import _softmax
from tangermeme._deep_lift_utils import _log_softmax
from tangermeme._deep_lift_utils import _layernorm
from tangermeme._deep_lift_utils import _layer_normalization_helper
from tangermeme._deep_lift_utils import _layer_normalization_stats
from tangermeme._deep_lift_utils import _layer_normalization_terms
from tangermeme._deep_lift_utils import _layer_normalization_grad
from tangermeme._deep_lift_utils import _rescale
from tangermeme._deep_lift_utils import _rmsnorm
from tangermeme._deep_lift_utils import _HookState
from tangermeme._deep_lift_utils import _disable_hooks
from tangermeme._deep_lift_utils import _hooks_disabled
from tangermeme.deep_lift_shap import integrated_gradients_op

from .toy_models import SoftmaxModel
from .toy_models import SumModel
from .toy_models import FlattenDense
from .toy_models import Conv
from .toy_models import ConvBatchNorm
from .toy_models import ConvRNN
from .toy_models import BufferScore
from .toy_models import Scatter
from .toy_models import ConvDense
from .toy_models import ConvAvgDense
from .toy_models import ConvPoolDense
from .toy_models import SmallDeepSEA
from .toy_models import SharedActivation
from .toy_models import SharedPool
from .toy_models import SharedBranch
from .toy_models import SharedRuleSeq
from .toy_models import ResidualConv
from .toy_models import Conv2DExpand
from .toy_models import CustomLinear
from .toy_models import CustomSqrt
from .toy_models import CustomSqrtModule
from .toy_models import DilatedConv
from .toy_models import MultiActivation
from .toy_models import DropoutConv
from .toy_models import MultiInputMultiOutput
from .toy_models import ConvLayerNorm
from .toy_models import ConvRMSNorm
from .toy_models import ConvSoftmax
from .toy_models import ConvLogSoftmax
from .toy_models import ConvGLU
from .toy_models import ConvBilinear
from .toy_models import ConvBilinearMatmul
from .toy_models import ConvBilinearEinsum
from .toy_models import ConvCustomGate
from .toy_models import CustomGate
from .toy_models import ConvScaledTanh
from .toy_models import ScaledTanhModule
from .toy_models import MultiHeadAttention
from .toy_models import TransformerBlock
from .toy_models import Transformer
from .toy_models import AttentionPool
from .toy_models import ConvAttentionPool

from tangermeme.deep_lift_shap import BilinearOp
from .toy_models import AttributeNameConv
from ._packed import assert_packed_equal
from ._packed import MixedReferences
from ._packed import soft_references

from numpy.testing import assert_raises
from numpy.testing import assert_allclose
from numpy.testing import assert_array_almost_equal


@pytest.fixture
def X():
	X_ = random_one_hot((16, 4, 100), random_state=0).type(torch.float32)
	X_ = substitute(X_, "ACGTACGT")
	return X_


@pytest.fixture
def references(X):
	return shuffle(X, n=5, random_state=0)


###


def test_hypothetical_attributions_ones(X):
	gradients = torch.ones_like(X)
	refs = shuffle(X, random_state=0)[:, 0]

	attributions = hypothetical_attributions((gradients,), (X,), (refs,))

	assert isinstance(attributions, tuple)
	assert len(attributions) == 1
	assert attributions[0].shape == X.shape
	assert_array_almost_equal(attributions[0], torch.zeros_like(X))


@pytest.mark.parametrize("dtype,decimal", [(torch.float32, 4),
	(torch.float16, 2)])
def test_hypothetical_attributions(X, dtype, decimal):
	torch.manual_seed(0)
	gradients = torch.randn_like(X)
	refs = shuffle(X, random_state=0)[:, 0]

	attributions = hypothetical_attributions((gradients.type(dtype),),
		(X.type(dtype),), (refs.type(dtype),))

	assert attributions[0].dtype == dtype
	assert isinstance(attributions, tuple)
	assert len(attributions) == 1
	assert attributions[0].shape == X.shape
	assert_array_almost_equal(attributions[0][:3, :, :3], [
		[[ 1.4875,  0.5441, -0.0223],
         [ 0.0000,  0.0000,  0.0000],
         [ 2.5389,  0.6043,  0.6203],
         [ 4.0762,  1.0760,  1.2166]],

        [[-0.6003,  0.0000,  0.0000],
         [ 0.0000, -1.2123, -1.1973],
         [ 0.3125,  2.1779,  1.1614],
         [ 2.0122, -2.6358,  0.2413]],

        [[ 0.0000, -1.3459,  0.3138],
         [-0.7441, -0.1906,  0.6102],
         [ 1.7111,  0.0000,  0.5598],
         [ 1.5918,  0.4912,  0.0000]]], decimal)


def test_hypothetical_attributions_independence(X):
	torch.manual_seed(0)
	gradients = torch.randn_like(X)
	refs = shuffle(X, random_state=0)[:, 0]

	attributions0 = hypothetical_attributions((gradients,), (X,), (refs,))
	attributions1 = hypothetical_attributions((gradients[:1],), (X[:1],), 
		(refs[:1],))

	assert isinstance(attributions1, tuple)
	assert len(attributions1) == 1
	assert attributions1[0].shape == X[:1].shape
	assert_array_almost_equal(attributions1[0][:, :, :3], [
		[[ 1.4875,  0.5441, -0.0223],
         [ 0.0000,  0.0000,  0.0000],
         [ 2.5389,  0.6043,  0.6203],
         [ 4.0762,  1.0760,  1.2166]]], 4)
	assert_array_almost_equal(attributions0[0][:1], attributions1[0])


def test_hypothetical_attributions_raises(X):
	gradients = torch.ones_like(X)
	refs = shuffle(X, random_state=0)[:, 0]


	assert_raises(ValueError, hypothetical_attributions, gradients, (X,), 
		(refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), X, 
		(refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), (X,), 
		refs)

	assert_raises(ValueError, hypothetical_attributions, (gradients, gradients), 
		(X,), (refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), (X, X), 
		(refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), (X,), 
		(refs, refs))

	assert_raises(ValueError, hypothetical_attributions, (gradients.numpy(),), 
		(X,), (refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), 
		(X.numpy(),), (refs,))
	assert_raises(ValueError, hypothetical_attributions, (gradients,), (X,), 
		(refs.numpy(),))

	with pytest.raises(ValueError, match="Shape of all tensors must match."):
		hypothetical_attributions((gradients,), (X[:3],), (refs,))


###


class LambdaWrapper(torch.nn.Module):
	"""Wrapper that runs a given forward function instead of the default.

	Several of the classes in toy_models.py return multiple outputs but the
	attributions from deep_lift_shap require that there's only one output per
	example to explain. This class helps overcome the issues with having
	multiple outputs by slicing out the output we're interested in.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model that we want to use.

	forward: function
		A function that takes in a model and a batch of sequences and returns
		some output. Usually this is just running the forward function of the
		model and then slicing out an output.
	"""

	def __init__(self, model, forward):
		super(LambdaWrapper, self).__init__()
		self.model = model
		self._forward = forward

	def forward(self, X, *args):
		return self._forward(self.model, X, *args)


def test_deep_lift_shap(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_attr1 = deep_lift_shap(model, X[:4], device=device, n_shuffles=3, 
		random_state=0, batch_size=1)
	X_attr2 = deep_lift_shap(model, X[:4], device=device, n_shuffles=3, 
		random_state=0, batch_size=4)

	assert X_attr1.shape == X[:4].shape
	assert X_attr1.dtype == torch.float32

	assert_array_almost_equal(X_attr1, X_attr2)
	assert_array_almost_equal(X_attr1[:, :, :5], [
				[[ 0.0000, -0.0000, -0.0000, -0.0006, -0.0000],
         [ 0.0000,  0.0000, -0.0025, -0.0000,  0.0000],
         [ 0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
         [-0.0000, -0.0004,  0.0000,  0.0000, -0.0014]],

        [[ 0.0000, -0.0000,  0.0006,  0.0000,  0.0020],
         [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
         [-0.0000,  0.0012,  0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0000, -0.0000, -0.0020,  0.0000]],

        [[ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
         [-0.0000,  0.0027,  0.0000,  0.0044,  0.0033],
         [-0.0000, -0.0000, -0.0014,  0.0000,  0.0000]],

        [[-0.0000, -0.0008, -0.0000,  0.0029, -0.0000],
         [ 0.0000, -0.0000,  0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0000, -0.0003,  0.0000, -0.0000]]], 4)


def test_deep_lift_shap_convergence(X, device):
	# fp32 attribution residuals on CUDA are a few orders of magnitude larger
	# than on CPU, so the convergence threshold is loosened for the cuda pass.
	threshold = 1e-7 if device == "cpu" else 1e-4
	torch.manual_seed(0)
	model = SmallDeepSEA()

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		deep_lift_shap(model, X[:4], device=device, n_shuffles=3, random_state=0,
			warning_threshold=threshold)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X[:4],
			device=device, n_shuffles=3, random_state=0, warning_threshold=1e-10)


def test_deep_lift_shap_hypothetical(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr = deep_lift_shap(model, X, hypothetical=True, device=device, 
		random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32

	assert_array_almost_equal(X_attr[:2, :, :10], [
				[[ 0.0000, -0.0005, -0.0098, -0.0326,  0.0027,  0.0137,  0.0069,
           0.0236, -0.0124,  0.0117],
         [ 0.0474,  0.0063,  0.0095, -0.0084, -0.0257, -0.0006, -0.0298,
          -0.0546, -0.0107,  0.0059],
         [ 0.0025,  0.0049, -0.0065, -0.0302, -0.0071,  0.0353, -0.0101,
           0.0262,  0.0102,  0.0048],
         [-0.0237, -0.0184,  0.0054,  0.0157,  0.0318, -0.0368,  0.0162,
           0.0053,  0.0119, -0.0079]],

        [[-0.0474, -0.0007, -0.0085, -0.0107, -0.0015,  0.0108,  0.0151,
           0.0152, -0.0211,  0.0107],
         [ 0.0000,  0.0062,  0.0109,  0.0135, -0.0299, -0.0035, -0.0216,
          -0.0630, -0.0194,  0.0050],
         [-0.0449,  0.0047, -0.0051, -0.0082, -0.0113,  0.0324, -0.0019,
           0.0177,  0.0014,  0.0038],
         [-0.0712, -0.0185,  0.0067,  0.0377,  0.0275, -0.0397,  0.0244,
          -0.0032,  0.0031, -0.0088]]], 4)


def test_deep_lift_shap_independence(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr = deep_lift_shap(model, X, device=device, random_state=0)
	X_attr0 = deep_lift_shap(model, X[0:1], device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X[5:6], device=device, random_state=0)
	X_attr2 = deep_lift_shap(model, X[8:10], device=device, random_state=0)
	X_attr3 = deep_lift_shap(model, X[0:10], device=device, random_state=0)

	assert_array_almost_equal(X_attr[0:1], X_attr0)
	assert_array_almost_equal(X_attr[5:6], X_attr1)
	assert_array_almost_equal(X_attr[8:10], X_attr2)
	assert_array_almost_equal(X_attr[0:10], X_attr3)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr2, 
		X_attr3[:2])


def test_deep_lift_shap_random_state(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X, device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X[0:10], device=device, random_state=1)
	X_attr2 = deep_lift_shap(model, X[0:10], device=device, random_state=2)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0[:10],
		X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0[:10],
		X_attr2)


def test_deep_lift_shap_random_state_references(X, device):
	# Reference k of example e is the shuffle seeded with random_state + k,
	# however the batches split an example's references.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	expected = torch.stack([torch.cat([dinucleotide_shuffle(X[e:e+1], n=1,
		random_state=5+k)[:, 0] for k in range(6)]) for e in range(len(X))])

	for batch_size in 1, 4, 6, 7, 32:
		_, refs = deep_lift_shap(model, X, n_shuffles=6, random_state=5,
			batch_size=batch_size, return_references=True, device=device)
		assert (refs == expected).all()


def test_deep_lift_shap_reference_tensor(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	references = shuffle(X, n=20, random_state=0)

	X_attr0 = deep_lift_shap(model, X, references=references, device=device, 
		random_state=0)
	X_attr1 = deep_lift_shap(model, X[0:10], references=references[:10], 
		device=device, random_state=1)
	X_attr2 = deep_lift_shap(model, X[0:10], references=references[:10], 
		device=device, random_state=2)

	assert_array_almost_equal(X_attr0[:10], X_attr1)
	assert_array_almost_equal(X_attr0[:10], X_attr2)
	assert_array_almost_equal(X_attr0[:2, :, :10], [
		[[-0.0070,  0.0000, -0.0000, -0.0177,  0.0000,  0.0000,  0.0000,
           0.0000, -0.0000,  0.0000],
         [ 0.0000,  0.0000,  0.0085,  0.0000, -0.0000,  0.0000, -0.0000,
          -0.0000, -0.0115,  0.0000],
         [-0.0000,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000,
           0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0125,  0.0000,  0.0000,  0.0390, -0.0310,  0.0152,
           0.0005,  0.0000, -0.0105]],

        [[ 0.0000,  0.0000, -0.0074, -0.0000, -0.0044,  0.0000,  0.0081,
           0.0000, -0.0000,  0.0045],
         [ 0.0488,  0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.0108, -0.0000, -0.0000, -0.0000,  0.0288, -0.0000,
           0.0000,  0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0258,  0.0000, -0.0000,  0.0000,
          -0.0055,  0.0078, -0.0000]]], 4)


def test_deep_lift_shap_local_dinucleotide_shuffle_references(device):
	"""`local_dinucleotide_shuffle` satisfies the `references=` contract.

	It is called with `n=1` and, when seeded, with `random_state=`, and has
	to return `(batch, 1, *X.shape[1:])`. The sequences are 2048bp because
	the default `bin_size` of 1024 must be shorter than the sequence.
	"""

	torch.manual_seed(0)
	X_ = random_one_hot((2, 4, 2048), random_state=0).type(torch.float32)
	model = torch.nn.Sequential(
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		TorchSum()
	)

	# `TorchSum` sums eight channels over 2044 positions, so the output, and
	# with it the floating-point residual, is larger than the 100bp models'.
	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr = deep_lift_shap(model, X_,
			references=local_dinucleotide_shuffle, n_shuffles=2,
			device=device, random_state=0,
			warning_threshold=1e-3 if device == "cpu" else 1e-2)

	assert X_attr.shape == X_.shape
	assert X_attr.dtype == torch.float32

	X_attr_ = deep_lift_shap(model, X_,
		references=local_dinucleotide_shuffle, n_shuffles=2, device=device,
		random_state=0)
	assert_array_almost_equal(X_attr, X_attr_, 6)


def test_deep_lift_shap_local_dinucleotide_shuffle_bin_size(X, device):
	# A window shorter than one bin raises from inside the shuffle, which is
	# every sequence under 1024bp at the default `bin_size`.
	assert_raises(ValueError, deep_lift_shap, torch.nn.Sequential(TorchSum()),
		X, references=local_dinucleotide_shuffle, n_shuffles=2, device=device)


def test_deep_lift_shap_all_zeros_reference(X, device):
	"""An all-zeros baseline has to work through both `references=` paths.

	The tensor path used to reject it while the callable path, whose output
	is not validated, accepted it.
	"""

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	def zeros(X, n, random_state=None):
		return torch.zeros(X.shape[0], n, *X.shape[1:])

	X_attr = deep_lift_shap(model, X, references=torch.zeros(X.shape[0], 1,
		*X.shape[1:]), n_shuffles=1, device=device, random_state=0)
	X_attr_ = deep_lift_shap(model, X, references=zeros, n_shuffles=1,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert torch.equal(X_attr, X_attr_)

	# With nothing subtracted, a linear model's attributions are its weights
	# at the observed characters.
	assert_array_almost_equal(X_attr,
		model.dense.weight.detach().reshape(4, 100) * X, 6)


def test_deep_lift_shap_non_ohe_reference_tensor_raises(X, device):
	# Allowing an all-zero column must not also allow a multi-hot column or a
	# value that is neither zero nor one.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	uniform = torch.full((X.shape[0], 1, *X.shape[1:]), 0.25)
	multi_hot = torch.ones(X.shape[0], 1, *X.shape[1:])

	assert_raises(ValueError, deep_lift_shap, model, X, references=uniform,
		device=device)
	assert_raises(ValueError, deep_lift_shap, model, X, references=multi_hot,
		device=device)


def test_deep_lift_shap_batch_size(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X, device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X, batch_size=1, device=device, 
		random_state=0)
	X_attr2 = deep_lift_shap(model, X, batch_size=100000, device=device, 
		random_state=0)
	X_attr3 = deep_lift_shap(model, X, batch_size=20, device=device, 
		random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr0, X_attr2)
	assert_array_almost_equal(X_attr0, X_attr3)


def test_deep_lift_shap_n_shuffles(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X, n_shuffles=1, device=device, 
		random_state=0)
	X_attr1 = deep_lift_shap(model, X, n_shuffles=1, batch_size=1, device=device, 
		random_state=0)
	X_attr2 = deep_lift_shap(model, X, n_shuffles=30, batch_size=100000, 
		device=device, random_state=2)
	X_attr3 = deep_lift_shap(model, X, n_shuffles=30, batch_size=1, 
		device=device, random_state=2)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr2, X_attr3)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr3)


def test_deep_lift_shap_input_type(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X, device=device, 
		n_shuffles=5, random_state=0)
	X_attr1 = deep_lift_shap(model, X.type(torch.int8), device=device, 
		n_shuffles=5, random_state=0)
	X_attr2 = deep_lift_shap(model, X.type(torch.int16), device=device,
		n_shuffles=5, random_state=0)
	X_attr3 = deep_lift_shap(model, X.type(torch.float16), device=device,
		n_shuffles=5, random_state=0)
	X_attr4 = deep_lift_shap(model, X.type(torch.bfloat16), device=device,
		n_shuffles=5, random_state=0)
	X_attr5 = deep_lift_shap(model, X.type(torch.int32), device=device,
		n_shuffles=5, random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr0, X_attr2)
	assert_array_almost_equal(X_attr0, X_attr3)
	assert_array_almost_equal(X_attr0, X_attr4)
	assert_array_almost_equal(X_attr0, X_attr5)
	
	for X_attr in X_attr1, X_attr2, X_attr3, X_attr4, X_attr5:
		assert X_attr.dtype == torch.float32


def test_deep_lift_shap_shuffle_ordering(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	X = X[:1]

	references = dinucleotide_shuffle(X, n=1, random_state=0)

	X_attr0 = deep_lift_shap(model, X, n_shuffles=1, device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X, device=device, references=references)

	assert_array_almost_equal(X_attr0, X_attr1)


def test_deep_lift_shap_raw_output(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_attr0, refs = deep_lift_shap(model, X, device=device, raw_outputs=True, 
		random_state=0, return_references=True)
	X_attr1 = deep_lift_shap(model, X, device=device, random_state=0)

	assert X_attr0.shape == (16, 20, 4, 100)
	assert X_attr1.shape == (16, 4, 100)

	assert_array_almost_equal(X_attr0[:2, :4, :, :5], [
		[[[-1.2537e-03,  8.9214e-04, -1.7216e-03,  1.5525e-03, -3.6719e-04],
          [-3.8154e-05,  3.1158e-03, -2.1447e-03, -2.7676e-04, -8.2222e-04],
          [ 2.5748e-04, -1.9488e-03,  2.5187e-05, -8.2059e-04,  2.1972e-03],
          [-1.3317e-03,  3.2600e-03, -1.1217e-03,  3.2719e-03, -2.3754e-03]],

         [[-4.1715e-04, -1.9015e-04, -2.3618e-04, -2.2531e-03, -4.3028e-05],
          [-2.2356e-04,  1.0974e-03, -2.0263e-03, -1.3769e-03,  2.0427e-03],
          [ 5.0492e-05,  1.0809e-04,  7.8811e-05,  2.5151e-03, -1.7192e-03],
          [-6.9432e-04, -3.1055e-04,  1.3494e-03, -2.7921e-03,  1.0637e-03]],

         [[ 5.5009e-04, -2.1254e-03,  8.3236e-04, -3.1150e-03,  3.4247e-04],
          [-8.2968e-04,  2.1356e-04, -2.9452e-03, -1.2408e-03,  1.2951e-03],
          [ 1.0232e-03, -1.2134e-03, -2.7766e-03,  3.2607e-03,  8.7921e-04],
          [-1.3670e-03,  1.4417e-04,  3.1089e-04, -2.6112e-03, -2.8219e-04]],

         [[-6.9273e-04,  8.5304e-04, -5.0310e-04,  6.1833e-04, -5.7676e-04],
          [-6.7235e-04,  2.2613e-03, -1.9021e-03, -9.0644e-04, -1.2571e-03],
          [ 1.8075e-04, -1.4490e-03, -3.9057e-04,  4.8862e-04,  3.4969e-03],
          [-1.0567e-03,  1.7016e-03, -3.3688e-04,  2.5392e-03, -2.1464e-03]]],


        [[[ 1.2693e-03, -1.0453e-03,  8.5213e-04,  1.8026e-03,  1.5205e-03],
          [ 2.0764e-03, -1.2293e-03, -4.5820e-04, -1.9499e-03, -2.0205e-04],
          [-2.1099e-04,  2.3054e-03,  2.5276e-04, -5.3881e-05,  6.6704e-04],
          [-1.3540e-03, -1.2551e-03, -7.0425e-04, -2.6836e-04,  3.1554e-03]],

         [[ 2.5604e-03, -2.7140e-03, -6.2686e-04, -1.4910e-03,  1.7278e-03],
          [-3.7230e-04, -3.5285e-03,  9.6826e-04,  1.6442e-03, -2.0139e-03],
          [-1.6076e-03,  3.1758e-03,  1.5919e-03,  3.7206e-03, -6.1896e-05],
          [-2.0704e-03, -4.3150e-03, -2.1066e-03, -2.9208e-03, -5.4428e-04]],

         [[ 9.2629e-04, -2.9686e-03,  6.0008e-04,  1.8710e-04,  1.9386e-04],
          [ 2.1494e-03, -2.2024e-03, -2.6531e-03, -4.2187e-04, -1.9708e-03],
          [-9.0424e-06,  3.1170e-04,  3.2218e-04,  2.8626e-03, -2.1286e-03],
          [-2.7281e-03, -1.5426e-03, -1.5072e-03, -2.7889e-03,  3.0662e-03]],

         [[ 1.7860e-03,  3.3834e-05,  2.8281e-03, -1.5901e-03,  1.5896e-03],
          [-2.2288e-03, -1.3378e-03,  2.1684e-03, -4.2975e-04, -4.2876e-03],
          [ 5.8548e-04,  2.8428e-03,  3.0198e-04,  1.1508e-03,  2.5912e-04],
          [ 9.2957e-05, -7.6795e-04, -1.2443e-04, -3.7598e-04, -9.3731e-04]]]], 
        4)

	X_attr2 = hypothetical_attributions((X_attr0.reshape(-1, 4, 100),), 
		(X.repeat_interleave(20, dim=0),), (refs.reshape(-1, 4, 100),))[0]
	X_attr2 = X_attr2.reshape(X.shape[0], 20, 4, 100)
	X_attr2 = torch.mean(X_attr2 * X.unsqueeze(1), dim=1)

	assert_array_almost_equal(X_attr2, X_attr1, 4)


def test_deep_lift_shap_return_references(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	attr, refs = deep_lift_shap(model, X, n_shuffles=1, return_references=True,
		device=device, random_state=0)

	assert attr.shape == X.shape
	assert refs.shape == (16, 1, 4, 100)
	assert refs.dtype == torch.float32
	assert refs[:, 0].sum(dim=1).max() == 1

	assert_array_almost_equal(refs[:4, :, :, :10], [
		[[[1., 0., 0., 0., 0., 0., 0., 0., 1., 0.],
          [0., 1., 0., 0., 1., 0., 0., 0., 0., 0.],
          [0., 0., 1., 0., 0., 0., 0., 0., 0., 1.],
          [0., 0., 0., 1., 0., 1., 1., 1., 0., 0.]]],


        [[[0., 0., 0., 1., 1., 0., 0., 0., 1., 0.],
          [1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
          [0., 0., 0., 0., 0., 0., 1., 0., 0., 0.],
          [0., 1., 1., 0., 0., 1., 0., 1., 0., 1.]]],


        [[[0., 0., 0., 0., 1., 0., 0., 0., 0., 0.],
          [1., 0., 1., 0., 0., 0., 0., 1., 1., 1.],
          [0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
          [0., 0., 0., 1., 0., 1., 1., 0., 0., 0.]]],


        [[[0., 1., 0., 1., 0., 0., 0., 0., 1., 1.],
          [1., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
          [0., 0., 0., 0., 1., 1., 0., 1., 0., 0.],
          [0., 0., 0., 0., 0., 0., 1., 0., 0., 0.]]]])


	_, refs2 = deep_lift_shap(model, X, n_shuffles=3, return_references=True,
		device=device, random_state=0)

	assert_array_almost_equal(refs, refs2[:, 0:1])


def test_deep_lift_shap_args(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	X_attr0 = deep_lift_shap(model, X, device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X, args=(alpha,), device=device, 
		random_state=0)
	X_attr2 = deep_lift_shap(model, X, args=(alpha, beta), device=device, 
		random_state=0)

	assert X.shape == X_attr0.shape
	assert X.shape == X_attr1.shape
	assert X.shape == X_attr2.shape

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr2)

	assert_array_almost_equal(X_attr2[:2, :, :10], [
		[[ 0.0000, -0.0000, -0.0000, -0.0320,  0.0000,  0.0000,  0.0000,
           0.0000, -0.0000,  0.0000],
         [ 0.0000,  0.0000,  0.0093, -0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0105,  0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000,
           0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0180,  0.0000,  0.0000,  0.0312, -0.0361,  0.0159,
           0.0052,  0.0000, -0.0077]],

        [[ 0.0000,  0.0000,  0.0090,  0.0000,  0.0016, -0.0000, -0.0161,
          -0.0000,  0.0000, -0.0114],
         [ 0.0000, -0.0000, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000,
           0.0000,  0.0000, -0.0000],
         [ 0.0000, -0.0051,  0.0000,  0.0000,  0.0000, -0.0346,  0.0000,
          -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0401, -0.0000,  0.0000, -0.0000,
           0.0034, -0.0033,  0.0000]]], 4)


def test_deep_lift_shap_raises(X, references, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	assert_raises(ValueError, deep_lift_shap, model, X[0], device=device)
	assert_raises(ValueError, deep_lift_shap, model, X.unsqueeze(1), 
		device=device)
	assert_raises(RuntimeError, deep_lift_shap, model, X, n_shuffles=0, 
		device=device)
	assert_raises(ValueError, deep_lift_shap, model, X[0], device=device)

	assert_raises(IndexError, deep_lift_shap, model, X, args=(alpha[:10],),
		device=device)
	assert_raises(IndexError, deep_lift_shap, model, X, args=(alpha, beta[:3]),
		device=device)
	assert_raises(IndexError, deep_lift_shap, model, X, args=(alpha[:5], 
		beta[:3]), device=device)
	assert_raises(IndexError, deep_lift_shap, model, X, args=(alpha, beta[:3]),
		device=device)
	
	assert_raises(ValueError, deep_lift_shap, model, X, 
		references=references[:10], device=device)
	assert_raises(ValueError, deep_lift_shap, model, X, 
		references=references[:, :, :2], device=device)
	assert_raises(ValueError, deep_lift_shap, model, X, 
		references=references[:, :, :, :10], device=device)


### Test a bunch of different models with different configurations/operations


def test_deep_lift_shap_flattendense(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, device=device, random_state=0, 
			warning_threshold=1e-5)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X, device=device,
			random_state=0, warning_threshold=1e-8)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32

	assert_array_almost_equal(X_attr[:2, :, :10], [
		[[ 0.0000, -0.0000, -0.0000, -0.0326,  0.0000,  0.0000,  0.0000,
           0.0000, -0.0000,  0.0000],
         [ 0.0000,  0.0000,  0.0095, -0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0107,  0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000,
           0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0184,  0.0000,  0.0000,  0.0318, -0.0368,  0.0162,
           0.0053,  0.0000, -0.0079]],

        [[-0.0000, -0.0000, -0.0085, -0.0000, -0.0015,  0.0000,  0.0151,
           0.0000, -0.0000,  0.0107],
         [ 0.0000,  0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0000,  0.0000],
         [-0.0000,  0.0047, -0.0000, -0.0000, -0.0000,  0.0324, -0.0000,
           0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0377,  0.0000, -0.0000,  0.0000,
          -0.0032,  0.0031, -0.0000]]], 4)


def test_deep_lift_shap_convdense_conv_wrapper(X, device):
	torch.manual_seed(0)
	model = LambdaWrapper(ConvDense(n_outputs=1), 
		lambda model, X: model(X)[0].sum(dim=(-1, -2)).unsqueeze(-1))

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, device=device, random_state=0, 
			warning_threshold=1e-4)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X, device=device, 
			random_state=0, warning_threshold=1e-8)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32

	assert_array_almost_equal(X_attr[:2, :, :10], [
				[[ 0.0000, -0.0000, -0.0000, -0.6734, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0000, -1.0909, -0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.8449, -0.0000],
         [ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
           0.0000,  0.0000,  0.0000],
         [ 0.0000,  0.9606,  0.0000,  0.0000,  0.5665,  0.6879,  0.3987,
           0.7660,  0.0000,  0.4161]],

        [[-0.0000, -0.0000, -0.7982, -0.0000, -0.7982, -0.0000, -0.7027,
          -0.0000, -0.0000, -0.9312],
         [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000,
          -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.9682,  0.0000,  0.0000,  0.0000,  0.6486,  0.0000,
           0.0000,  0.0000,  0.0000],
         [ 0.0000,  0.0000,  0.0000,  0.6645,  0.0000,  0.0000,  0.0000,
           0.2482,  0.0919,  0.0000]]], 4)


### Now test some custom models with weird architectures just to check


class TorchSum(torch.nn.Module):
	def __init__(self):
		super(TorchSum, self).__init__()

	def forward(self, X):
		if len(X.shape) == 2:
			return torch.sum(X, dim=-1, keepdims=True)
		else:
			return torch.sum(X, dim=(-1, -2)).unsqueeze(-1)


class Unsqueeze(torch.nn.Module):
	"""Add the height axis a Conv2d takes, so a 2D pool can be tested."""

	def forward(self, X):
		return X.unsqueeze(1)


class SumAll(torch.nn.Module):
	"""Reduce whatever shape it is handed to `(batch, 1)`."""

	def forward(self, X):
		return X.reshape(X.shape[0], -1).sum(dim=-1, keepdims=True)


# ReLU commutes with max-pooling and does nothing to a one-hot input or to
# a ReLU's output, so five of the models below are one function.
CONV_RELU_POOL_ATTR = [
	[[ 0.0000,  0.0000,  0.0000,  0.1021, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
	 [-0.0000, -0.0000, -0.0643, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.1375, -0.0000],
	 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
	 [-0.0000, -0.0408, -0.0000, -0.0000, -0.1820, -0.1912, -0.1507, -0.2448, -0.0000, -0.1143]],

	[[ 0.0000,  0.0000,  0.0591,  0.0000,  0.3041, -0.0000,  0.0826, -0.0000, -0.0000,  0.0267],
	 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
	 [-0.0000, -0.0806, -0.0000, -0.0000, -0.0000,  0.0403, -0.0000,  0.0000, -0.0000, -0.0000],
	 [-0.0000, -0.0000, -0.0000,  0.0013, -0.0000, -0.0000, -0.0000, -0.1534, -0.2105, -0.0000]]]

# Each entry is (layers, warning_threshold, X_attr[:2, :, :10]), with the
# layers built under one seed. A tuple threshold is (cpu, cuda).
SEQUENTIAL_MODELS = {
	"linear": (lambda: [
		torch.nn.Flatten(),
		torch.nn.Linear(400, 5),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000, -0.0562,  0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000,  0.0970,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0124, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000, -0.0000,  0.0000,  0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0495, -0.0000, -0.0000, -0.0207, -0.0280, -0.0184,  0.0326,  0.0000,  0.0357]],

		[[-0.0000,  0.0000,  0.0177, -0.0000,  0.0027,  0.0000,  0.0168,  0.0000, -0.0000, -0.0092],
		 [ 0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0136, -0.0000,  0.0000, -0.0000,  0.0353, -0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0122,  0.0000, -0.0000, -0.0000,  0.0083, -0.0053,  0.0000]]]),

	"linear_bias": (lambda: [
		torch.nn.Flatten(),
		torch.nn.Linear(400, 5, bias=False),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000, -0.0505,  0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000,  0.0934,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0117, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000, -0.0000,  0.0000,  0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0477, -0.0000, -0.0000, -0.0212, -0.0250, -0.0182,  0.0317,  0.0000,  0.0349]],

		[[-0.0000,  0.0000,  0.0136, -0.0000,  0.0016,  0.0000,  0.0150,  0.0000, -0.0000, -0.0073],
		 [ 0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0130, -0.0000,  0.0000, -0.0000,  0.0285, -0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0104,  0.0000, -0.0000, -0.0000,  0.0070, -0.0041,  0.0000]]]),

	"conv": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000,  0.9025, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.1260, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0379, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.6341, -0.0000, -0.0000, -0.0966, -0.1356, -0.1817, -0.1439, -0.0000, -0.3838]],

		[[ 0.0000,  0.0000,  0.4590,  0.0000,  0.6733, -0.0000,  0.5197, -0.0000, -0.0000,  0.3142],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.3457, -0.0000, -0.0000, -0.0000,  0.0731, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.2266, -0.0000, -0.0000, -0.0000, -0.3457, -0.1228, -0.0000]]]),

	"conv_dilated": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), dilation=5),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000,  0.5778,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0112, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.1658, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.1592, -0.0000, -0.0000,  0.0564, -0.2365, -0.1947, -0.2984, -0.0000,  0.0283]],

		[[ 0.0000,  0.0000,  0.3452,  0.0000,  0.3758,  0.0000,  0.7259,  0.0000,  0.0000,  0.6784],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.2153, -0.0000, -0.0000, -0.0000, -0.0166, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.1370, -0.0000, -0.0000, -0.0000, -0.0588, -0.0551, -0.0000]]]),

	"conv_stride": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), stride=5),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000,  0.0998, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.2351, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0290, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.2509, -0.0000,  0.0000, -0.0655, -0.1500, -0.0718, -0.0009, -0.0000, -0.0680]],

		[[ 0.0000,  0.0000,  0.0049, -0.0000, -0.0378,  0.0000,  0.1322, -0.0000, -0.0000, -0.1232],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0254, -0.0000,  0.0000, -0.0000, -0.0873,  0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000,  0.0000, -0.1044,  0.0000, -0.0000, -0.0000,  0.0755, -0.0991, -0.0000]]]),

	"conv_bias": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), bias=False),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-4, [
		[[ 0.0000,  0.0000,  0.0000,  0.8116, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.1397, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0176, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.5924, -0.0000, -0.0000, -0.1294, -0.2071, -0.2220, -0.2076, -0.0000, -0.4544]],

		[[ 0.0000,  0.0000,  0.4262,  0.0000,  0.5746, -0.0000,  0.3762, -0.0000, -0.0000,  0.3317],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.3874, -0.0000, -0.0000, -0.0000,  0.2103, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.3004, -0.0000, -0.0000, -0.0000, -0.4046, -0.2499, -0.0000]]]),

	"conv_padding": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), padding=5),
		torch.nn.ReLU(),
		TorchSum()
	], (1e-4, 1e-2), [
		[[ 0.0000, -0.0000,  0.0000,  0.7698, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.3090, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0379, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.4021, -0.0000, -0.0000, -0.0966, -0.1356, -0.1817, -0.1439, -0.0000, -0.3838]],

		[[-0.0000,  0.0000,  0.3432,  0.0000,  0.6733, -0.0000,  0.5197, -0.0000, -0.0000,  0.3142],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.2294, -0.0000, -0.0000, -0.0000,  0.0731, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.2165, -0.0000, -0.0000, -0.0000, -0.3457, -0.1228, -0.0000]]]),

	"conv_padding_same": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), padding='same'),
		torch.nn.Flatten(),
		torch.nn.ReLU(),
		torch.nn.Linear(800, 1)
	], 1e-5, [
		[[ 0.0000, -0.0000, -0.0000,  0.0002, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0012, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000, -0.0006, -0.0000],
		 [ 0.0000, -0.0000,  0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0130,  0.0000,  0.0000, -0.0099, -0.0026, -0.0080,  0.0025,  0.0000, -0.0021]],

		[[-0.0000,  0.0000, -0.0049, -0.0000, -0.0027,  0.0000,  0.0167,  0.0000, -0.0000,  0.0043],
		 [ 0.0000, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000,  0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0031, -0.0000,  0.0000,  0.0000, -0.0019, -0.0000,  0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0123, -0.0000, -0.0000, -0.0000, -0.0069, -0.0056, -0.0000]]]),

	"max_pool": (lambda: [
		torch.nn.MaxPool1d(4),
		TorchSum()
	], 1e-5, [
		[[ 0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000,  0.2000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.2000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0500, -0.0000,  0.0000, -0.5500, -0.7000, -0.4500, -0.1000, -0.0000,  0.1000]],

		[[-0.0000, -0.0000,  0.3000, -0.0000,  0.3000, -0.0000, -0.2000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000,  0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.2000, -0.0000, -0.0000, -0.0000, -0.0500, -0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.5500, -0.0000, -0.0000, -0.0000,  0.1500, -0.3500, -0.0000]]]),

	"conv_relu_pool": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		TorchSum()
	], 1e-5, CONV_RELU_POOL_ATTR),

	"conv_tanh_pool": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.Tanh(),
		torch.nn.MaxPool1d(4),
		TorchSum()
	], 1e-5, [
		[[ 0.0000, -0.0000, -0.0000,  0.1069, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0354, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.2147, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0738, -0.0000, -0.0000, -0.3306, -0.4012, -0.2828, -0.4270, -0.0000, -0.1415]],

		[[ 0.0000,  0.0000,  0.0031, -0.0000,  0.2630, -0.0000,  0.0245, -0.0000, -0.0000, -0.0002],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0908, -0.0000, -0.0000, -0.0000,  0.1219, -0.0000,  0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0304, -0.0000, -0.0000, -0.0000, -0.1598, -0.2506, -0.0000]]]),

	"conv_elu_pool": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ELU(),
		torch.nn.MaxPool1d(4),
		TorchSum()
	], 1e-5, [
		[[ 0.0000, -0.0000,  0.0000,  0.1168, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0512, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.2202, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0742, -0.0000, -0.0000, -0.3211, -0.3888, -0.2736, -0.4213, -0.0000, -0.1462]],

		[[ 0.0000,  0.0000,  0.0247, -0.0000,  0.2891, -0.0000,  0.0166, -0.0000, -0.0000, -0.0036],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0936, -0.0000, -0.0000, -0.0000,  0.1040, -0.0000,  0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0296, -0.0000, -0.0000, -0.0000, -0.1684, -0.2534, -0.0000]]]),

	"conv_relu_pool_relu": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, CONV_RELU_POOL_ATTR),

	"relu_conv_relu_pool_relu": (lambda: [
		torch.nn.ReLU(),
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, CONV_RELU_POOL_ATTR),

	"relu_conv_pool_relu": (lambda: [
		torch.nn.ReLU(),
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.MaxPool1d(4),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, CONV_RELU_POOL_ATTR),

	"relu_conv_pool_relu_relu": (lambda: [
		torch.nn.ReLU(),
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.MaxPool1d(4),
		torch.nn.ReLU(),
		torch.nn.ReLU(),
		TorchSum()
	], 1e-5, CONV_RELU_POOL_ATTR),

	"conv_relu_tanh_pool": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.Tanh(),
		torch.nn.MaxPool1d(4),
		TorchSum()
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000,  0.0922, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0539, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.1299, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0344, -0.0000, -0.0000, -0.1765, -0.1837, -0.1488, -0.2312, -0.0000, -0.1048]],

		[[ 0.0000,  0.0000,  0.0408,  0.0000,  0.2812, -0.0000,  0.1009, -0.0000, -0.0000,  0.0331],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0769, -0.0000, -0.0000, -0.0000,  0.0481, -0.0000,  0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0038, -0.0000, -0.0000, -0.0000, -0.1424, -0.2023, -0.0000]]]),

	"conv_relu_pool_linear": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.Flatten(),
		torch.nn.Linear(192, 1)
	], 1e-5, [
		[[ 0.0000,  0.0000,  0.0000,  0.0011, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0000, -0.0010, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000,  0.0024, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000],
		 [-0.0000,  0.0009, -0.0000,  0.0000, -0.0076, -0.0049, -0.0026, -0.0039, -0.0000, -0.0029]],

		[[-0.0000, -0.0000,  0.0086,  0.0000,  0.0153,  0.0000,  0.0036,  0.0000, -0.0000, -0.0041],
		 [ 0.0000, -0.0000, -0.0000,  0.0000, -0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0006, -0.0000, -0.0000, -0.0000, -0.0054, -0.0000,  0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0021, -0.0000, -0.0000, -0.0000, -0.0028, -0.0025,  0.0000]]]),

	"conv_relu_pool_linear_linear": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.Flatten(),
		torch.nn.Linear(192, 10),
		torch.nn.Linear(10, 1)
	], 1e-5, [
		[[ 0.0000, -0.0000, -0.0000, -0.0013,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0000, -0.0010,  0.0000,  0.0000, -0.0000, -0.0000, -0.0000, -0.0009, -0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0002,  0.0000, -0.0000, -0.0002, -0.0020, -0.0013, -0.0047, -0.0000, -0.0009]],

		[[ 0.0000,  0.0000, -0.0074, -0.0000, -0.0044, -0.0000,  0.0029,  0.0000,  0.0000,  0.0001],
		 [ 0.0000, -0.0000, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0011,  0.0000,  0.0000,  0.0000, -0.0014, -0.0000, -0.0000, -0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0000, -0.0016,  0.0000, -0.0000, -0.0000, -0.0004,  0.0009, -0.0000]]]),

	"conv_relu_pool_linear_relu_linear": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.Flatten(),
		torch.nn.Linear(192, 10),
		torch.nn.ReLU(),
		torch.nn.Linear(10, 1)
	], 1e-5, [
		[[ 0.0000,  0.0000, -0.0000, -0.0001, -0.0000, -0.0000,  0.0000,  0.0000,  0.0000,  0.0000],
		 [-0.0000,  0.0000, -0.0010, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000,  0.0003,  0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0004, -0.0000,  0.0000, -0.0017, -0.0009, -0.0004, -0.0014, -0.0000, -0.0012]],

		[[-0.0000, -0.0000, -0.0031,  0.0000, -0.0002,  0.0000,  0.0016,  0.0000,  0.0000, -0.0006],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0004, -0.0000,  0.0000, -0.0000,  0.0001, -0.0000, -0.0000, -0.0000,  0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0001, -0.0000, -0.0000, -0.0000, -0.0000,  0.0001, -0.0000]]]),
}


@pytest.mark.parametrize("layers,threshold,expected",
	list(SEQUENTIAL_MODELS.values()), ids=list(SEQUENTIAL_MODELS))
def test_deep_lift_shap_sequential(X, device, layers, threshold, expected):
	if isinstance(threshold, tuple):
		threshold = threshold[0] if device == "cpu" else threshold[1]

	torch.manual_seed(0)
	model = torch.nn.Sequential(*layers())

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr = deep_lift_shap(model, X, device=device, random_state=0,
			warning_threshold=threshold)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :10], expected, 4)


def _deep_lift_by_layer(model, X, references, device):
	"""DeepLIFT through a Sequential one layer at a time, without hooks.

	A ReLU takes the rescale rule. A max pool routes the change in each
	window's max to the positions that won it in the observed input and in
	the reference, and divides by each position's change, taking the
	ordinary gradient where that is zero. The routing uses the pool's own
	gradient, so this oracle is independent of `_unpool` and `max_unpool`.
	"""

	n, k = references.shape[:2]
	x = X.repeat_interleave(k, dim=0).to(device)
	r = references.reshape(n * k, *X.shape[1:]).to(device)
	model = model.to(device)

	inputs, h = [], torch.cat([x, r])
	with torch.no_grad():
		for layer in model:
			inputs.append(h)
			h = layer(h)

	m = torch.ones(n * k, 1, device=device)
	for layer, h in zip(reversed(model), reversed(inputs)):
		hx, hr = h.chunk(2)
		delta = hx - hr

		hx, hr = hx.clone().requires_grad_(), hr.clone().requires_grad_()
		yx, yr = layer(hx), layer(hr)
		grad, = torch.autograd.grad(yx, hx, m, retain_graph=True)

		if isinstance(layer, torch.nn.ReLU):
			m = torch.where(delta.abs() < 1e-6, grad, m * (yx - yr) / delta)
		elif isinstance(layer, (torch.nn.MaxPool1d, torch.nn.MaxPool2d)):
			y = torch.maximum(yx, yr)
			routed_x, = torch.autograd.grad(yx, hx, m * (y - yr))
			routed_r, = torch.autograd.grad(yr, hr, m * (yx - y))
			m = torch.where(delta == 0, grad, (routed_x + routed_r) / delta)
		else:
			m = grad

		m = m.detach()

	X_attr = hypothetical_attributions((m,), (x,), (r,))[0].cpu()
	return X_attr.reshape(n, k, *X.shape[1:]).mean(dim=1) * X


# Max-pool layers whose windows overlap, skip positions, or are stacked. Each
# entry is (layers, length of X, seed, n_shuffles, n_outside), where the last
# n_outside positions fall outside every window and so get no attribution.
MAX_POOL_1D = {
	# MaxPool1d with kernel_size > stride makes the pooling windows overlap,
	# so one input position can be the argmax of several output positions.
	"overlapping_max_pool": (lambda: [
		torch.nn.MaxPool1d(4, 2),
		TorchSum()
	], 100, 0, 20, 0),

	"conv_relu_overlapping_pool": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(10, 5),
		TorchSum()
	], 100, 0, 20, 0),

	# A stride of 3 does not divide 100: the final window ends at 97, so the
	# last two positions fall outside every window.
	"overlapping_max_pool_nondivisor_stride": (lambda: [
		torch.nn.MaxPool1d(5, 3),
		TorchSum()
	], 100, 0, 20, 2),

	# `ceil_mode` keeps a final, partial window, which pools fewer positions
	# than the rest.
	"overlapping_max_pool_ceil_mode": (lambda: [
		torch.nn.MaxPool1d(5, 3, ceil_mode=True),
		TorchSum()
	], 100, 0, 20, 0),

	# Padding shifts every window left, so the indices the pool reports no
	# longer line up with the positions a window would cover unpadded.
	"overlapping_max_pool_padding": (lambda: [
		torch.nn.MaxPool1d(5, 3, padding=2),
		TorchSum()
	], 100, 0, 20, 0),

	# Dilated but not overlapping: the span, dilation * (kernel_size - 1) + 1,
	# is 3 and fits inside the stride of 3. Routing it to `max_unpool1d`, which
	# has no dilation argument, raised `ValueError: invalid output_size`.
	"dilated_max_pool": (lambda: [
		torch.nn.MaxPool1d(2, 3, dilation=2),
		TorchSum()
	], 20, 0, 20, 0),

	# The same layer with a stride shorter than the dilated span, so the
	# windows overlap as well as skipping positions.
	"dilated_overlapping_max_pool": (lambda: [
		torch.nn.MaxPool1d(3, 2, dilation=2),
		TorchSum()
	], 20, 0, 20, 0),

	# Three overlapping pools in one model, so the corrected multipliers of
	# one have to feed the rule of the next.
	"stacked_overlapping_max_pools": (lambda: [
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4, 2),
		torch.nn.Conv1d(8, 8, (3,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(5, 3),
		torch.nn.MaxPool1d(3, 2),
		TorchSum()
	], 100, 0, 20, 0),

	# Stacked pools that do not overlap. The first pool's rule reads both
	# halves of the gradient the second returns, so the halves must agree even
	# where the second's denominator is zero and it falls back.
	"stacked_max_pool_zero_denominator": (lambda: [
		torch.nn.Conv1d(4, 8, (5,), bias=False),
		torch.nn.MaxPool1d(2),
		torch.nn.Conv1d(8, 8, (3,), bias=False),
		torch.nn.MaxPool1d(2),
		torch.nn.Flatten(),
		torch.nn.Linear(184, 1)
	], 100, 11, 5, 0),
}


@pytest.mark.parametrize("layers,length,seed,n_shuffles,n_outside",
	list(MAX_POOL_1D.values()), ids=list(MAX_POOL_1D))
def test_deep_lift_shap_max_pool_1d(X, device, no_tf32, layers, length, seed,
	n_shuffles, n_outside):
	torch.manual_seed(seed)
	model = torch.nn.Sequential(*layers())
	X = X[:, :, :length]

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr, references = deep_lift_shap(model, X, device=device,
			random_state=0, n_shuffles=n_shuffles, warning_threshold=1e-5,
			return_references=True)

	# Convergence is a sum over positions, so it cannot tell which position a
	# window's change was routed to. The oracle matches to the last bit on
	# the CPU; on a GPU its larger batch may run different kernels.
	assert X_attr.shape == (16, 4, length)
	assert_array_almost_equal(X_attr, _deep_lift_by_layer(model, X,
		references, device), 6 if device == "cpu" else 4)

	if n_outside > 0:
		assert_array_almost_equal(X_attr[:, :, -n_outside:],
			torch.zeros(16, 4, n_outside), 4)


@pytest.mark.parametrize("kernel_size,stride", [
	(2, None), ((3, 3), (3, 1)), ((2, 4), (2, 2)), ((3, 3), (1, 1)),
])
def test_deep_lift_shap_max_pool_2d(X, device, kernel_size, stride):
	# `_unpool` flattens both spatial axes to scatter into, and where windows
	# overlap one position can win several windows on either axis.
	torch.manual_seed(0)

	model = torch.nn.Sequential(
		Unsqueeze(),
		torch.nn.Conv2d(1, 4, (2, 3), padding='same'),
		torch.nn.ReLU(),
		torch.nn.MaxPool2d(kernel_size, stride),
		SumAll()
	)

	# `SumAll` sums four channels over 400 positions, so the output and its
	# residual are a couple of orders of magnitude larger than the 1D models'.
	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr, references = deep_lift_shap(model, X, device=device,
			random_state=0, warning_threshold=1e-4, return_references=True)

	assert X_attr.shape == X.shape
	assert_array_almost_equal(X_attr, _deep_lift_by_layer(model, X,
		references, device), 6 if device == "cpu" else 4)


def test_maxpool_rule_returns_the_same_multiplier_for_both_halves(device):
	# A pooling rule further up reads both halves, so the substitute taken
	# where the denominator is exactly zero has to agree across them too.
	torch.manual_seed(0)

	pool = torch.nn.MaxPool1d(2).to(device)
	X = torch.randn(8, 4, 20, device=device)

	# Half the rows mirror the other half, so most denominators are exactly
	# zero; every third position is perturbed so some are not.
	X[4:] = X[:4]
	X[4:, :, ::3] += 1.0

	pool.input = X
	pool.output = pool(X)

	grad_input = (torch.randn_like(X),)
	grad_output = (torch.randn_like(pool.output),)

	grad, = _maxpool(pool, grad_input, grad_output)
	observed, reference = grad.chunk(2)

	assert_array_almost_equal(observed.cpu(), reference.cpu(), 6)


@pytest.mark.parametrize("kernel_size,stride,dilation,overlap", [
	(4, 4, 1, False), (3, 3, 1, False), (2, 2, 1, False), (15, 15, 1, False),
	(3, 5, 1, False), (4, None, 1, False),
	(4, 2, 1, True), (5, 3, 1, True), (10, 5, 1, True), (20, 3, 1, True),
	(3, 3, 2, True), (2, 3, 3, True),
	(2, 3, 2, False), (3, 5, 2, False), (2, 4, 3, False),
])
def test_windows_overlap_1d(kernel_size, stride, dilation, overlap):
	# Which routing primitive the max-pool rule may use turns on this, and
	# picking the cheaper one when the windows do overlap is a wrong answer.
	pool = torch.nn.MaxPool1d(kernel_size, stride, dilation=dilation)
	assert _windows_overlap(pool) == overlap


@pytest.mark.parametrize("kernel_size,stride,overlap", [
	((3, 3), (3, 3), False), ((2, 2), (2, 2), False), ((1, 4), (1, 4), False),
	((3, 3), (3, 1), True), ((3, 3), (1, 3), True), ((4, 2), (2, 2), True),
	(3, None, False),
])
def test_windows_overlap_2d(kernel_size, stride, overlap):
	# A 2D pool overlaps if either axis does, so both are checked.
	pool = torch.nn.MaxPool2d(kernel_size, stride)
	assert _windows_overlap(pool) == overlap


@pytest.mark.parametrize("pool,dilated", [
	(torch.nn.MaxPool1d(4), False),
	(torch.nn.MaxPool1d(2, 3, dilation=2), True),
	(torch.nn.MaxPool2d(3), False),
	(torch.nn.MaxPool2d(3, dilation=(1, 2)), True),
	(torch.nn.MaxPool2d(3, dilation=(2, 2)), True),
])
def test_is_dilated(pool, dilated):
	# `max_unpool` takes no dilation argument, so this decides whether the
	# rule may use it at all, independently of whether the windows overlap.
	assert _is_dilated(pool) == dilated


###


CAPTUM_MODELS = {
	"summodel": lambda: LambdaWrapper(SumModel(),
		lambda model, X: model(X)[:, 0:1]),
	"flattendense": lambda: FlattenDense(n_outputs=1),
	"scatter": lambda: LambdaWrapper(Scatter(),
		lambda model, X: model(X)[:, 0, 0:1]),
	"conv": lambda: LambdaWrapper(Conv(),
		lambda model, X: model(X).sum(dim=(-1, -2)).unsqueeze(-1)),
	"conv_first_position": lambda: LambdaWrapper(Conv(),
		lambda model, X: model(X).sum(dim=1)[:, 0:1]),
}


@pytest.mark.parametrize("kwargs,decimal", [({}, 5), ({"batch_size": 1}, 6)],
	ids=["default", "batch_size_1"])
@pytest.mark.parametrize("model", list(CAPTUM_MODELS.values()),
	ids=list(CAPTUM_MODELS))
def test_captum_deep_lift_shap(X, references, device, model, kwargs, decimal):
	torch.manual_seed(0)
	model = model()

	X_attr0 = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)
	X_attr1 = _captum_deep_lift_shap(model, X, references=references,
		device=device, random_state=0, **kwargs)

	assert X_attr0.shape == X_attr1.shape
	assert X_attr0.dtype == X_attr1.dtype
	assert_array_almost_equal(X_attr0, X_attr1, decimal)


def test_captum_deep_lift_shap_n_shuffles(X, references, device):
	_SumModel = LambdaWrapper(SumModel(), lambda model, X: model(X)[:, 0:1])
	_Scatter = LambdaWrapper(Scatter(), lambda model, X: model(X)[:, 0, 0:1])
	_Conv = LambdaWrapper(Conv(), lambda model, X: model(X).sum(dim=1)[:, 0:1])

	for model in _SumModel, FlattenDense(n_outputs=1), _Scatter, _Conv:
		torch.manual_seed(0)

		X_attr0 = deep_lift_shap(model, X[:4], references=references[:4], 
			n_shuffles=3, batch_size=1, device=device, random_state=0)
		X_attr1 = _captum_deep_lift_shap(model, X[:4], references=references[:4],
			n_shuffles=3, batch_size=1, device=device, random_state=0)

		assert X_attr0.shape == X_attr1.shape
		assert X_attr0.dtype == X_attr1.dtype
		assert_array_almost_equal(X_attr0, X_attr1)


def test_captum_deep_lift_shap_return_references(X, references, device):
	from tangermeme.results import AttributionReferencesResult

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	result = _captum_deep_lift_shap(model, X, references=references,
		return_references=True, device=device, random_state=0)

	assert isinstance(result, AttributionReferencesResult)
	assert isinstance(result, tuple)

	attr, refs = result
	assert attr.shape == X.shape
	assert refs.shape == references.shape
	assert_array_almost_equal(refs, references)

	attr_only = _captum_deep_lift_shap(model, X, references=references,
		return_references=False, device=device, random_state=0)

	assert isinstance(attr_only, torch.Tensor)
	assert_array_almost_equal(attr, attr_only)


def test_captum_deep_lift_shap_args(X, references, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	X_attr0 = deep_lift_shap(model, X, args=(alpha,), references=references, 
		device=device, random_state=0)
	X_attr1 = _captum_deep_lift_shap(model, X, args=(alpha,), 
		references=references, device=device, random_state=0)

	assert X_attr0.shape == X_attr1.shape
	assert X_attr0.dtype == X_attr1.dtype
	assert_array_almost_equal(X_attr0, X_attr1)


	X_attr0 = deep_lift_shap(model, X, args=(alpha, beta), 
		references=references, device=device, random_state=0)
	X_attr1 = _captum_deep_lift_shap(model, X, args=(alpha, beta), 
		references=references, device=device, random_state=0)

	assert X_attr0.shape == X_attr1.shape
	assert X_attr0.dtype == X_attr1.dtype
	assert_array_almost_equal(X_attr0, X_attr1)


###
# Tests for additional architectures.
#
# Models with a layer that has no registered rule are left out: DLS treats
# that layer as linear, so hardcoded values for it would be meaningless.


def test_deep_lift_shap_residual_conv(X, references, device):
	torch.manual_seed(0)
	model = ResidualConv()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[-0.0409, -0.0000, -0.0000, -0.0443],
		 [-0.0000,  0.0000, -0.0201,  0.0000],
		 [ 0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000, -0.0394,  0.0000,  0.0000]],

		[[-0.0000,  0.0000, -0.0313, -0.0000],
		 [-0.0345,  0.0000, -0.0000,  0.0000],
		 [ 0.0000, -0.0089,  0.0000,  0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0414]]], 4)


def test_deep_lift_shap_conv2d_expand(X, references, device):
	torch.manual_seed(0)
	model = Conv2DExpand()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0086,  0.0000,  0.0000,  0.0043],
		 [-0.0000, -0.0000,  0.0059, -0.0000],
		 [-0.0000, -0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0119, -0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0029, -0.0000],
		 [ 0.0016, -0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0079,  0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0000,  0.0036]]], 4)


def test_deep_lift_shap_layernorm_local_ig(X, references, device):
	threshold = 1e-4 if device == "cpu" else 1e-2
	torch.manual_seed(0)
	model = ConvLayerNorm(seq_len=X.shape[-1])
	ig_hook = integrated_gradients_op(K=8, name="layernorm")

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0, warning_threshold=threshold,
			additional_nonlinear_ops={torch.nn.LayerNorm: ig_hook})

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0124,  0.0000, -0.0000,  0.0053],
         [ 0.0000, -0.0000,  0.0768, -0.0000],
         [-0.0000,  0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0064, -0.0000,  0.0000]],

        [[ 0.0000,  0.0000, -0.0076,  0.0000],
         [ 0.0100,  0.0000,  0.0000, -0.0000],
         [-0.0000,  0.0195, -0.0000, -0.0000],
         [ 0.0000, -0.0000,  0.0000,  0.0022]]], 4)


def test_deep_lift_shap_rmsnorm_local_ig(X, references, device):
	# The local-IG hook and the analytic RMSNorm rule are different
	# attributions, so these values differ from RULE_REGRESSION's by 1.3e-2,
	# and more quadrature points do not close the gap.
	threshold = 1e-4 if device == "cpu" else 1e-2
	torch.manual_seed(0)
	model = ConvRMSNorm(seq_len=X.shape[-1])
	ig_hook = integrated_gradients_op(K=8, name="rmsnorm")

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0, warning_threshold=threshold,
			additional_nonlinear_ops={torch.nn.RMSNorm: ig_hook})

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0118,  0.0000, -0.0000,  0.0039],
         [ 0.0000, -0.0000,  0.0741, -0.0000],
         [-0.0000,  0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0051, -0.0000,  0.0000]],

        [[ 0.0000,  0.0000, -0.0074,  0.0000],
         [ 0.0099,  0.0000,  0.0000, -0.0000],
         [-0.0000,  0.0190, -0.0000, -0.0000],
         [ 0.0000, -0.0000,  0.0000,  0.0021]]], 4)


def test_deep_lift_shap_norm_completeness(X, references, device):
	"""The DeepLIFT rules must satisfy summation-to-delta for both norm types.

	Covers a non-identity gamma and beta, which the toy models leave at
	their defaults.
	"""
	for cls, seed in ((ConvLayerNorm, 0), (ConvRMSNorm, 1)):
		torch.manual_seed(seed)
		model = cls(seq_len=X.shape[-1])

		# Default init leaves the affine params as identity, so randomize them to
		# exercise the gamma-scaling path in the hooks.
		norm = model.ln if hasattr(model, "ln") else model.norm
		torch.nn.init.normal_(norm.weight)
		if getattr(norm, "bias", None) is not None:
			torch.nn.init.normal_(norm.bias)

		with warnings.catch_warnings():
			warnings.simplefilter("error", category=RuntimeWarning)

			X_attr = deep_lift_shap(model, X, references=references,
				device=device, random_state=0,
				warning_threshold=1e-4 if device == "cpu" else 1e-2)

		assert X_attr.shape == X.shape


def _paired(x, x_ref):
	"""Stand-in hooked module input: each example once per reference, then
	the references, flattened to (2 * pairs, ...)."""

	return torch.cat([x.expand_as(x_ref), x_ref]).flatten(0, 1)


def test_rescale_broadcasts_like_nonlinear():
	# One example broadcast against each of its references gives what
	# _nonlinear gives on the explicit (example, reference) pairs.
	torch.manual_seed(0)
	x = torch.randn(3, 1, 5, 7, dtype=torch.float64)
	x_ref = torch.randn(3, 4, 5, 7, dtype=torch.float64)
	x_ref[0, 1, 2] = x[0, 0, 2] + 1e-8  # below 1e-6: the plain gradient
	act = torch.nn.GELU(approximate="tanh")
	g = torch.randn(3, 4, 5, 7, dtype=torch.float64)
	g_plain = torch.randn(3, 4, 5, 7, dtype=torch.float64)

	ours = _rescale(x - x_ref, act(x) - act(x_ref), g_plain, g)

	module = types.SimpleNamespace(input=_paired(x, x_ref),
		output=_paired(act(x), act(x_ref)))
	grad = _nonlinear(module, (torch.cat([g_plain, g_plain]).flatten(0, 1),),
		(torch.cat([g, g]).flatten(0, 1),))[0]

	assert torch.equal(ours.flatten(0, 1), grad[:12])
	assert torch.equal(ours[0, 1, 2], g_plain[0, 1, 2])


@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
def test_layer_normalization_terms_broadcast_like_helper(norm_type):
	torch.manual_seed(0)
	x = torch.randn(3, 1, 5, 7, dtype=torch.float64) * 2 + 1
	x_ref = torch.randn(3, 4, 5, 7, dtype=torch.float64)
	g = torch.randn(3, 4, 5, 7, dtype=torch.float64)

	mu, v = _layer_normalization_stats(x, 2, 1e-3, norm_type)
	mu_ref, v_ref = _layer_normalization_stats(x_ref, 2, 1e-3, norm_type)
	terms = _layer_normalization_terms(x, mu, v, x_ref, mu_ref, v_ref, 2)
	ours = _layer_normalization_grad(g, *terms, 2, norm_type)

	if norm_type == "layernorm":
		assert mu.shape == (3, 1, 1, 1) and mu_ref.shape == (3, 4, 1, 1)
	else:
		assert mu is None and mu_ref is None

	module = types.SimpleNamespace(input=_paired(x, x_ref), eps=1e-3,
		normalized_shape=[5, 7], weight=None)
	grad = _layer_normalization_helper(module, None,
		(torch.cat([g, torch.zeros_like(g)]).flatten(0, 1),),
		norm_type=norm_type)[0]

	assert torch.equal(ours.flatten(0, 1), grad[:12])


def test_deep_lift_shap_rmsnorm_explicit_eps(X, references, device):
	"""An explicitly-set eps must be honored rather than replaced by finfo.eps.

	`torch.nn.RMSNorm.eps` defaults to None (meaning the dtype epsilon), so the
	hook must key off None instead of assuming every RMSNorm uses the default;
	otherwise the rule mismatches the forward pass and convergence deltas blow up.
	"""
	torch.manual_seed(0)
	model = ConvRMSNorm(seq_len=X.shape[-1])
	model.norm = torch.nn.RMSNorm([8, X.shape[-1]], eps=1e-2)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0,
			warning_threshold=1e-4 if device == "cpu" else 1e-2)

	assert X_attr.shape == X.shape


@pytest.mark.parametrize("model_cls,norm_cls,attr", [
	(ConvLayerNorm, torch.nn.LayerNorm, "ln"),
	(ConvRMSNorm, torch.nn.RMSNorm, "norm"),
])
def test_deep_lift_shap_norm_without_affine(X, references, device, model_cls,
	norm_cls, attr):
	"""`elementwise_affine=False` leaves `module.weight` as None.

	The rule scales the upstream gradient by the affine weight, so the
	no-affine layer takes the branch that substitutes a scalar one for it.
	Both norms default to carrying a weight, so nothing else here reaches it.
	"""

	torch.manual_seed(0)
	model = model_cls(seq_len=X.shape[-1])
	setattr(model, attr, norm_cls([8, X.shape[-1]], elementwise_affine=False))
	assert getattr(model, attr).weight is None

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0,
			warning_threshold=1e-4 if device == "cpu" else 1e-2)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32


def test_deep_lift_shap_softmax(X, references, device):
	threshold = 1e-4 if device == "cpu" else 1e-2
	torch.manual_seed(0)

	model = LambdaWrapper(SoftmaxModel(), lambda model, X: model(X)[:, 0, 0:1])

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0,
			warning_threshold=threshold)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 9.3886e-03, -0.0000e+00, -0.0000e+00, -1.0105e-04],
         [-0.0000e+00,  0.0000e+00,  7.2842e-05,  0.0000e+00],
         [-0.0000e+00,  0.0000e+00,  0.0000e+00,  0.0000e+00],
         [-0.0000e+00,  2.8212e-05,  0.0000e+00,  0.0000e+00]],

        [[ 0.0000e+00, -0.0000e+00, -4.8106e-05, -0.0000e+00],
         [ 0.0000e+00,  0.0000e+00,  0.0000e+00,  0.0000e+00],
         [ 0.0000e+00,  3.2071e-05,  0.0000e+00,  0.0000e+00],
         [ 0.0000e+00,  0.0000e+00,  0.0000e+00,  3.2071e-05]]], 4)


###
# The rules beyond the stock elementwise activations, and two user-defined ops
# that need `additional_nonlinear_ops`. Each model goes through one rule and
# takes `forward(X, alpha=0, beta=1)`, so one parametrized matrix covers all.
###


RULE_MODELS = [
	(ConvLayerNorm, None),
	(ConvRMSNorm, None),
	(ConvSoftmax, None),
	(ConvLogSoftmax, None),
	(ConvGLU, None),
	(ConvBilinear, None),
	(ConvBilinearMatmul, None),
	(ConvBilinearEinsum, None),
	(ConvScaledTanh, ScaledTanhModule),
	(ConvCustomGate, CustomGate),
]

RULE_IDS = ["layernorm", "rmsnorm", "softmax", "log_softmax", "glu",
	"bilinear_elementwise", "bilinear_matmul", "bilinear_einsum",
	"custom_nonlinear", "custom_bilinear"]

RULE_PARAMS = pytest.mark.parametrize("model_cls,op", RULE_MODELS, ids=RULE_IDS)


def _rule_model(model_cls, op, seed=0):
	"""Build a rule model and the kwargs that register its op, if any.

	The two user-defined ops are absent from the default table, so they have to
	be passed in; the built-in ones take an empty dict.
	"""

	torch.manual_seed(seed)
	model = model_cls()

	if op is None:
		return model, {}

	rule = _bilinear if op is CustomGate else _nonlinear
	return model, {"additional_nonlinear_ops": {op: rule}}


def _rule_threshold(device):
	return 1e-4 if device == "cpu" else 1e-2


@RULE_PARAMS
def test_deep_lift_shap_rules_batch_size(X, references, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)

	# Half the fixture: batch_size=1 runs one example-reference pair per pass,
	# so the full 16 would put the bilinear models over the runtime budget.
	X, references = X[:8], references[:8]

	X_attr0 = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X, references=references, batch_size=1,
		device=device, random_state=0, **kwargs)
	X_attr2 = deep_lift_shap(model, X, references=references, batch_size=100000,
		device=device, random_state=0, **kwargs)
	X_attr3 = deep_lift_shap(model, X, references=references, batch_size=20,
		device=device, random_state=0, **kwargs)

	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr0, X_attr2, 4)
	assert_array_almost_equal(X_attr0, X_attr3, 4)


@RULE_PARAMS
def test_deep_lift_shap_rules_n_shuffles(X, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)
	X = X[:4]

	X_attr0 = deep_lift_shap(model, X, n_shuffles=1, device=device,
		random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X, n_shuffles=1, batch_size=1, device=device,
		random_state=0, **kwargs)
	X_attr2 = deep_lift_shap(model, X, n_shuffles=5, batch_size=100000,
		device=device, random_state=2, **kwargs)
	X_attr3 = deep_lift_shap(model, X, n_shuffles=5, batch_size=1, device=device,
		random_state=2, **kwargs)

	# The shuffle count must not interact with the batching.
	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr2, X_attr3, 4)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr3)


@RULE_PARAMS
def test_deep_lift_shap_rules_independence(X, references, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)
	X_attr0 = deep_lift_shap(model, X[0:1], references=references[0:1],
		device=device, random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X[5:6], references=references[5:6],
		device=device, random_state=0, **kwargs)
	X_attr2 = deep_lift_shap(model, X[8:10], references=references[8:10],
		device=device, random_state=0, **kwargs)

	# An example's attribution must not depend on what it is batched with. A
	# normalization rule that leaked across the batch axis would break here.
	assert_array_almost_equal(X_attr[0:1], X_attr0, 4)
	assert_array_almost_equal(X_attr[5:6], X_attr1, 4)
	assert_array_almost_equal(X_attr[8:10], X_attr2, 4)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr1)


@RULE_PARAMS
def test_deep_lift_shap_rules_random_state(X, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)
	X = X[:4]

	X_attr0 = deep_lift_shap(model, X, device=device, random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X, device=device, random_state=0, **kwargs)
	X_attr2 = deep_lift_shap(model, X, device=device, random_state=1, **kwargs)

	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr2)


@RULE_PARAMS
def test_deep_lift_shap_rules_reference_tensor(X, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)
	references = shuffle(X, n=20, random_state=0)

	X_attr0 = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X[0:10], references=references[:10],
		device=device, random_state=1, **kwargs)

	# An explicit reference tensor makes the result independent of the seed.
	assert_array_almost_equal(X_attr0[:10], X_attr1, 4)


@RULE_PARAMS
def test_deep_lift_shap_rules_raw_outputs(X, references, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)

	multipliers = deep_lift_shap(model, X, references=references,
		raw_outputs=True, device=device, random_state=0, **kwargs)

	# `raw_outputs` hands back one set of multipliers per reference, before
	# `hypothetical_attributions` projects them onto the alphabet.
	assert multipliers.shape == (X.shape[0], references.shape[1], *X.shape[1:])
	assert multipliers.dtype == torch.float32

	n, k = X.shape[0], references.shape[1]
	X_flat = X.unsqueeze(1).expand(-1, k, -1, -1).reshape(n * k, *X.shape[1:])
	ref_flat = references.reshape(n * k, *X.shape[1:])
	mult_flat = multipliers.cpu().reshape(n * k, *X.shape[1:])

	X_hyp = hypothetical_attributions((mult_flat,), (X_flat,), (ref_flat,))[0]
	X_hyp = X_hyp.reshape(n, k, *X.shape[1:]).mean(dim=1)

	# Projecting by hand and averaging over references has to reproduce both
	# the hypothetical and the observed outputs.
	X_attr_hyp = deep_lift_shap(model, X, references=references,
		hypothetical=True, device=device, random_state=0, **kwargs)
	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)

	assert X_attr_hyp.shape == X.shape
	assert X_attr_hyp.dtype == torch.float32

	assert_array_almost_equal(X_hyp, X_attr_hyp.cpu(), 4)
	assert_array_almost_equal(X_hyp * X, X_attr.cpu(), 4)

	assert_array_almost_equal(X_attr_hyp * X.to(X_attr_hyp.device), X_attr, 4)


@RULE_PARAMS
def test_deep_lift_shap_rules_args(X, references, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)
	X, references = X[:4], references[:4]

	torch.manual_seed(0)
	alpha = torch.randn(4, 1)
	beta = torch.randn(4, 1)

	X_attr0 = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, **kwargs)
	X_attr1 = deep_lift_shap(model, X, references=references, args=(alpha,),
		device=device, random_state=0, **kwargs)
	X_attr2 = deep_lift_shap(model, X, references=references, args=(alpha, beta),
		device=device, random_state=0, **kwargs)

	assert X_attr1.shape == X.shape
	assert X_attr2.shape == X.shape

	# An additive shift leaves attributions alone; a multiplicative one scales
	# them.
	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr2)
	assert_array_almost_equal(X_attr0 * beta.reshape(-1, 1, 1).to(X_attr2.device),
		X_attr2, 4)



# Attributions for the first two examples, first four positions, with the
# `references` fixture pinned. Regenerating these means the rule changed.
RULE_REGRESSION = {
	"ConvLayerNorm": [
		[[ 0.0114,  0.0000, -0.0000,  0.0050],
		 [ 0.0000, -0.0000,  0.0695, -0.0000],
		 [-0.0000,  0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0054, -0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0063,  0.0000],
		 [ 0.0092,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0183, -0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0023]]],

	"ConvRMSNorm": [
		[[ 0.0108,  0.0000, -0.0000,  0.0037],
		 [ 0.0000, -0.0000,  0.0670, -0.0000],
		 [-0.0000,  0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0042, -0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0062,  0.0000],
		 [ 0.0092,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0178, -0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0022]]],

	"ConvSoftmax": [
		[[ 0.0023, -0.0000, -0.0000,  0.0149],
		 [ 0.0000,  0.0000,  0.0391, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0078,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0164,  0.0000],
		 [-0.0007,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0145,  0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0052]]],

	"ConvLogSoftmax": [
		[[ 0.0007, -0.0000, -0.0000,  0.0173],
		 [-0.0000,  0.0000,  0.0382, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0099,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0157,  0.0000],
		 [ 0.0002,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0128,  0.0000, -0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0078]]],

	"ConvGLU": [
		[[-0.0011,  0.0000, -0.0000,  0.0102],
		 [ 0.0000,  0.0000,  0.0088, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0103,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0091,  0.0000],
		 [ 0.0046,  0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0011,  0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0055]]],

	"ConvBilinear": [
		[[-0.0004,  0.0000,  0.0000,  0.0040],
		 [ 0.0000,  0.0000,  0.0051, -0.0000],
		 [-0.0000, -0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0020, -0.0000,  0.0000]],

		[[-0.0000,  0.0000, -0.0054,  0.0000],
		 [ 0.0011, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0050,  0.0000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0014]]],

	"ConvBilinearMatmul": [
		[[ 0.0080,  0.0000,  0.0000,  0.0113],
		 [-0.0000, -0.0000, -0.1176, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0385,  0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0468,  0.0000],
		 [-0.0301, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.1420, -0.0000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0034]]],

	"ConvBilinearEinsum": [
		[[ 0.0080,  0.0000,  0.0000,  0.0113],
		 [-0.0000, -0.0000, -0.1176, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0385,  0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0468,  0.0000],
		 [-0.0301, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.1420, -0.0000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0034]]],

	"ConvScaledTanh": [
		[[ 0.0024, -0.0000, -0.0000,  0.0339],
		 [-0.0000,  0.0000,  0.0717, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0243,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0276,  0.0000],
		 [-0.0021,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0347,  0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0090]]],

	"ConvCustomGate": [
		[[-0.0004,  0.0000,  0.0000,  0.0040],
		 [ 0.0000,  0.0000,  0.0051, -0.0000],
		 [-0.0000, -0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0020, -0.0000,  0.0000]],

		[[-0.0000,  0.0000, -0.0054,  0.0000],
		 [ 0.0011, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0050,  0.0000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0014]]]
}


@RULE_PARAMS
def test_deep_lift_shap_rules(X, references, device, model_cls, op):
	"""Summation-to-delta is the property every one of these rules exists for.

	A layer with no rule is silently treated as linear, so the convergence
	delta is what separates a correct rule from an absent one.
	"""

	model, kwargs = _rule_model(model_cls, op)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references, device=device,
			random_state=0, warning_threshold=_rule_threshold(device), **kwargs)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4],
		RULE_REGRESSION[model_cls.__name__], 4)


def test_deep_lift_shap_bilinear_matmul_matches_einsum(X, references, device):
	"""The matmul and einsum branches of BilinearOp contract the same way.

	ConvBilinearMatmul and ConvBilinearEinsum compute the same function and
	are built from the same seed.
	"""

	torch.manual_seed(0)
	matmul = ConvBilinearMatmul()

	torch.manual_seed(0)
	einsum = ConvBilinearEinsum()

	X_attr0 = deep_lift_shap(matmul, X, references=references, device=device,
		random_state=0)
	X_attr1 = deep_lift_shap(einsum, X, references=references, device=device,
		random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1, 4)


CUSTOM_OPS = [(ConvScaledTanh, ScaledTanhModule), (ConvCustomGate, CustomGate)]
CUSTOM_IDS = ["custom_nonlinear", "custom_bilinear"]


@pytest.mark.parametrize("model_cls,op", CUSTOM_OPS, ids=CUSTOM_IDS)
def test_deep_lift_shap_custom_op_requires_registration(X, references, device,
	model_cls, op):
	"""An unregistered op is silently treated as linear.

	Without its rule the convergence delta exceeds the threshold; with it,
	summation-to-delta holds.
	"""

	threshold = _rule_threshold(device)
	model, kwargs = _rule_model(model_cls, op)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X,
			references=references, device=device, random_state=0,
			warning_threshold=threshold)

		X_attr = deep_lift_shap(model, X, references=references, device=device,
			random_state=0, warning_threshold=threshold, **kwargs)

	assert X_attr.shape == X.shape


def test_deep_lift_shap_custom_bilinear_matches_builtin(X, references, device):
	"""A registered user-defined bilinear op matches the built-in BilinearOp.

	ConvCustomGate and ConvBilinear are the same function under one seed,
	differing only in whether `_bilinear` comes from the default table or
	from `additional_nonlinear_ops`.
	"""

	torch.manual_seed(0)
	builtin = ConvBilinear()

	torch.manual_seed(0)
	custom = ConvCustomGate()

	X_attr0 = deep_lift_shap(builtin, X, references=references, device=device,
		random_state=0)
	X_attr1 = deep_lift_shap(custom, X, references=references, device=device,
		random_state=0, additional_nonlinear_ops={CustomGate: _bilinear})

	assert_array_almost_equal(X_attr0, X_attr1, 4)


def test_deep_lift_shap_subclassed_op(X, references, device):
	"""A subclass of a registered op should inherit its rule."""

	class SubclassedGate(BilinearOp):
		pass

	torch.manual_seed(0)
	model = ConvBilinear()
	model.op = SubclassedGate("...,...->...")

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0)

	assert X_attr.shape == X.shape



def test_deep_lift_shap_custom_linear(X, references, device):
	"""A linear torch.autograd.Function does not need registration; attribution
	flows through it via the standard gradient chain rule."""
	torch.manual_seed(0)
	model = CustomLinear()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[-0.0177, -0.0000,  0.0000, -0.0008],
		 [-0.0000,  0.0000,  0.0220, -0.0000],
		 [ 0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0033,  0.0000,  0.0000]],

		[[-0.0000, -0.0000,  0.0011, -0.0000],
		 [-0.0083, -0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0334,  0.0000, -0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0266]]], 4)


def test_deep_lift_shap_custom_sqrt(X, references, device):
	"""A nonlinear custom op is registered via additional_nonlinear_ops so
	DeepLIFT can apply its rescale rule to it."""
	torch.manual_seed(0)
	model = CustomSqrt()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0,
		additional_nonlinear_ops={CustomSqrtModule: _nonlinear})

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[-0.0020,  0.0000, -0.0000, -0.0030],
		 [-0.0000,  0.0000,  0.0033,  0.0000],
		 [ 0.0000, -0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0005, -0.0000,  0.0000]],

		[[-0.0000, -0.0000, -0.0001, -0.0000],
		 [-0.0029,  0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0042,  0.0000, -0.0000],
		 [-0.0000,  0.0000, -0.0000,  0.0072]]], 4)


def test_deep_lift_shap_multi_activation(X, references, device):
	torch.manual_seed(0)
	model = MultiActivation()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[-0.0007,  0.0000,  0.0000, -0.0001],
		 [ 0.0000, -0.0000, -0.0009, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0005,  0.0000, -0.0000]],

		[[-0.0000,  0.0000,  0.0001,  0.0000],
		 [ 0.0009, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0016, -0.0000,  0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0006]]], 4)


def test_deep_lift_shap_dropout_conv(X, references, device):
	torch.manual_seed(0)
	model = DropoutConv()
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0038,  0.0000, -0.0000,  0.0013],
		 [ 0.0000, -0.0000,  0.0232, -0.0000],
		 [-0.0000,  0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0016, -0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0021,  0.0000],
		 [ 0.0031,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0062, -0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0008]]], 4)


def test_deep_lift_shap_multi_input_multi_output(X, references, device):
	"""MIMO has a tuple output; LambdaWrapper picks one scalar-per-example
	target so DLS can attribute against it."""
	torch.manual_seed(0)
	model = LambdaWrapper(MultiInputMultiOutput(),
		lambda model, X: model(X)[1][:, 0:1])
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0411, -0.0000,  0.0000, -0.0138],
		 [-0.0000,  0.0000,  0.0011, -0.0000],
		 [-0.0000,  0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0129, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0156, -0.0000],
		 [-0.0300,  0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0258, -0.0000,  0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0028]]], 4)


###
# Activation sweep: every pointwise activation in the rule table, through a
# residual block. GLU halves the channel count and cannot fit the residual
# stream; ReLU, the default, is `test_deep_lift_shap_residual_conv`.


# Each entry is (activation_class, expected X_attr[0, :, :4]).
_ACTIVATION_SWEEP = [
	(torch.nn.ReLU6, [
		[-0.0409, -0.0000, -0.0000, -0.0443],
		[-0.0000,  0.0000, -0.0201,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0394,  0.0000,  0.0000]]),
	(torch.nn.RReLU, [
		[-0.0414, -0.0000, -0.0000, -0.0455],
		[-0.0000,  0.0000, -0.0180,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0396,  0.0000,  0.0000]]),
	(torch.nn.SELU, [
		[-0.0450, -0.0000, -0.0000, -0.0528],
		[-0.0000,  0.0000, -0.0067,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0409,  0.0000,  0.0000]]),
	(torch.nn.CELU, [
		[-0.0432, -0.0000, -0.0000, -0.0490],
		[-0.0000,  0.0000, -0.0124,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0402,  0.0000,  0.0000]]),
	(torch.nn.GELU, [
		[-0.0415, -0.0000, -0.0000, -0.0448],
		[-0.0000,  0.0000, -0.0171,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0391,  0.0000,  0.0000]]),
	(torch.nn.SiLU, [
		[-0.0416, -0.0000, -0.0000, -0.0447],
		[-0.0000,  0.0000, -0.0162,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0389,  0.0000,  0.0000]]),
	(torch.nn.Mish, [
		[-0.0419, -0.0000, -0.0000, -0.0457],
		[-0.0000,  0.0000, -0.0159,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0394,  0.0000,  0.0000]]),
	(torch.nn.ELU, [
		[-0.0432, -0.0000, -0.0000, -0.0490],
		[-0.0000,  0.0000, -0.0124,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0402,  0.0000,  0.0000]]),
	(torch.nn.LeakyReLU, [
		[-0.0409, -0.0000, -0.0000, -0.0444],
		[-0.0000,  0.0000, -0.0200,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0394,  0.0000,  0.0000]]),
	(torch.nn.Sigmoid, [
		[-0.0411, -0.0000, -0.0000, -0.0418],
		[-0.0000,  0.0000, -0.0165,  0.0000],
		[ 0.0000, -0.0000,  0.0000,  0.0000],
		[ 0.0000, -0.0376,  0.0000,  0.0000]]),
	(torch.nn.Tanh, [
		[-0.0436, -0.0000, -0.0000, -0.0490],
		[-0.0000,  0.0000, -0.0106,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0399,  0.0000,  0.0000]]),
	(torch.nn.Softplus, [
		[-0.0417, -0.0000, -0.0000, -0.0445],
		[-0.0000,  0.0000, -0.0155,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0388,  0.0000,  0.0000]]),
	(torch.nn.Softshrink, [
		[-0.0398, -0.0000, -0.0000, -0.0401],
		[-0.0000,  0.0000, -0.0195,  0.0000],
		[ 0.0000, -0.0000,  0.0000,  0.0000],
		[ 0.0000, -0.0376,  0.0000,  0.0000]]),
	(torch.nn.LogSigmoid, [
		[-0.0420, -0.0000, -0.0000, -0.0443],
		[-0.0000,  0.0000, -0.0138,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0384,  0.0000,  0.0000]]),
	(torch.nn.PReLU, [
		[-0.0415, -0.0000, -0.0000, -0.0456],
		[-0.0000,  0.0000, -0.0178,  0.0000],
		[ 0.0000, -0.0000, -0.0000,  0.0000],
		[ 0.0000, -0.0396,  0.0000,  0.0000]]),
]


@pytest.mark.parametrize("activation,expected", _ACTIVATION_SWEEP,
	ids=[a.__name__ for a, _ in _ACTIVATION_SWEEP])
def test_deep_lift_shap_residual_conv_activation(X, references, device,
		activation, expected):
	torch.manual_seed(0)
	model = ResidualConv(activation=activation)
	X_attr = deep_lift_shap(model, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[0, :, :4], expected, 4)


###


def test_deep_lift_shap_single_sequence(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr = deep_lift_shap(model, X[:1], n_shuffles=10, batch_size=3,
		device=device, random_state=0)

	assert X_attr.shape == (1, 4, 100)
	assert X_attr.dtype == torch.float32

	X_attr_big = deep_lift_shap(model, X[:1], n_shuffles=10, batch_size=64,
		device=device, random_state=0)
	assert_array_almost_equal(X_attr, X_attr_big, 4)


def test_deep_lift_shap_print_convergence_deltas(X, device, capsys):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	deep_lift_shap(model, X[:4], n_shuffles=2, batch_size=8, device=device,
		random_state=0, print_convergence_deltas=True)

	captured = capsys.readouterr()
	assert captured.out.strip() != ""


def test_deep_lift_shap_only_warn(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	refs = shuffle(X, n=2, random_state=0)
	X_bad = X * 2.0

	assert_raises(ValueError, deep_lift_shap, model, X_bad, references=refs,
		device=device, random_state=0)

	X_attr = deep_lift_shap(model, X_bad, references=refs, device=device,
		random_state=0, only_warn=True)

	assert X_attr.shape == X_bad.shape


def test_deep_lift_shap_preserves_model_state(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	model.train()
	orig_device = next(model.parameters()).device

	deep_lift_shap(model, X[:4], n_shuffles=2, device=device, random_state=0)

	assert model.training, "training mode was not restored"
	assert next(model.parameters()).device == orig_device, \
		"device was not restored"
	for module in model.modules():
		assert not hasattr(module, "_NON_LINEAR_OPS"), \
			"_NON_LINEAR_OPS attribute leaked onto module"


def test_deep_lift_shap_preserves_frozen_modules(X, device):
	torch.manual_seed(0)
	model = ConvBatchNorm().train()
	frozen = [m for m in model.modules()
		if isinstance(m, torch.nn.BatchNorm1d)][0].eval()

	deep_lift_shap(model, X[:2], n_shuffles=2, device=device, random_state=0)

	assert not frozen.training
	assert all(m.training for m in model.modules() if m is not frozen)


def test_deep_lift_shap_buffers_only_device(X, device):
	model = BufferScore()

	deep_lift_shap(model, X[:2], n_shuffles=2, device=device, random_state=0)

	assert model.weight.device == torch.device("cpu")


def test_deep_lift_shap_user_backward_hook(X, references, device):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 1))
	X_attr0 = deep_lift_shap(model, X, references=references, device=device)

	# A hook of the user's own must not keep the rule from being attached.
	calls = []
	model[1].register_full_backward_hook(lambda *args: calls.append(1))
	X_attr1 = deep_lift_shap(model, X, references=references, device=device)

	assert len(calls) > 0
	assert len(model[1]._backward_hooks) == 1
	assert_array_almost_equal(X_attr0, X_attr1, 6)


def test_deep_lift_shap_preserves_user_handles(X, device):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 1))

	# A common name for a list of a model's own hook handles, on a module that
	# gets a rule and on one that does not.
	calls = []
	for module in model[0], model[1]:
		module.handles = [module.register_forward_hook(
			lambda *args: calls.append(1))]

	deep_lift_shap(model, X[:2], n_shuffles=2, device=device, random_state=0)

	calls.clear()
	model.cpu()(X[:2])
	assert len(calls) == 2
	assert len(model[0].handles) == len(model[1].handles) == 1
	assert len(model[1]._forward_hooks) == 1
	assert len(model[1]._backward_hooks) == 0


@pytest.mark.parametrize("cls", [torch.nn.LSTM, torch.nn.GRU])
def test_deep_lift_shap_rnn(X, references, device, cls):
	torch.manual_seed(0)
	model = ConvRNN(cls)

	# No rule covers an RNN, so the deltas are large.
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", category=RuntimeWarning)
		X_attr = deep_lift_shap(model, X, references=references,
			device=device)
		X_attr_cpu = deep_lift_shap(model, X, references=references,
			device="cpu")

	assert_array_almost_equal(X_attr, X_attr_cpu, 4)
	assert model.rnn.training
	assert model.rnn.dropout == 0.5


def test_deep_lift_shap_cleans_up_hooks_on_exception(X, device):
	class Boom(torch.nn.Module):
		def __init__(self):
			super().__init__()
			self.dense = torch.nn.Linear(100 * 4, 1)

		def forward(self, X):
			raise RuntimeError("intentional boom")

	model = Boom()

	with pytest.raises(RuntimeError):
		deep_lift_shap(model, X[:2], n_shuffles=1, device=device,
			random_state=0)

	for module in model.modules():
		assert not hasattr(module, "_NON_LINEAR_OPS"), \
			"_NON_LINEAR_OPS leaked after exception"


def test_deep_lift_shap_no_grad(X, references, device):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 1))
	expected = deep_lift_shap(model, X, references=references, device=device)

	with torch.no_grad():
		X_attr = deep_lift_shap(model, X, references=references, device=device)

	assert_array_almost_equal(X_attr, expected, 6)


def test_deep_lift_shap_dtype_param(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X[:4], n_shuffles=2, dtype=torch.float32,
		device=device, random_state=0)
	X_attr1 = deep_lift_shap(model, X[:4], n_shuffles=2, dtype="float32",
		device=device, random_state=0)
	X_attr2 = deep_lift_shap(model, X[:4], n_shuffles=2, dtype=None,
		device=device, random_state=0)

	assert X_attr0.dtype == torch.float32
	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr0, X_attr2, 4)


def test_deep_lift_shap_random_state_none_consistency(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr0 = deep_lift_shap(model, X[:4], n_shuffles=2, device=device,
		random_state=None)
	X_attr1 = deep_lift_shap(model, X[:4], n_shuffles=2, device=device,
		random_state=None)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr1)


def test_deep_lift_shap_invalid_target(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	assert_raises(IndexError, deep_lift_shap, model, X[:2], target=999,
		n_shuffles=2, device=device, random_state=0)


@pytest.mark.parametrize("n_trailing", [1, 2])
def test_deep_lift_shap_trailing_singleton_output(X, device, n_trailing,
	capsys):
	"""Trailing output axes of length 1 are dropped.

	A model ending in a global pool, such as `AdaptiveAvgPool1d(1)`, returns
	`(batch_size, n_targets, 1)`. The trailing axis used to broadcast the
	convergence deltas into a `(batch_size, batch_size)` matrix and raise
	spurious warnings (#106).
	"""

	torch.manual_seed(0)
	model = ConvAvgDense(n_outputs=3)

	def unsqueeze(model, X):
		y = model(X)
		return y.reshape(*y.shape, *([1] * n_trailing))

	X_attr0 = deep_lift_shap(model, X, target=1, device=device,
		random_state=0, print_convergence_deltas=True)
	deltas0 = capsys.readouterr().out

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr1 = deep_lift_shap(LambdaWrapper(model, unsqueeze), X, target=1,
			device=device, random_state=0, print_convergence_deltas=True)
	deltas1 = capsys.readouterr().out

	assert deltas1 == deltas0
	assert_array_almost_equal(X_attr1, X_attr0)


def test_deep_lift_shap_trailing_singleton_output_args(X, device, capsys):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=3)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	X_attr0 = deep_lift_shap(model, X, args=(alpha, beta), target=1,
		device=device, random_state=0, print_convergence_deltas=True)
	deltas0 = capsys.readouterr().out

	model1 = LambdaWrapper(model, lambda model, X, alpha, beta: model(X,
		alpha, beta).unsqueeze(-1))

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr1 = deep_lift_shap(model1, X, args=(alpha, beta), target=1,
			device=device, random_state=0, print_convergence_deltas=True)
	deltas1 = capsys.readouterr().out

	assert deltas1 == deltas0
	assert_array_almost_equal(X_attr1, X_attr0)


@pytest.mark.parametrize("shape", [(3, 2), (3, 1, 2), (3, 2, 1)])
def test_deep_lift_shap_multidimensional_output_raises(X, device, shape):
	"""An output axis longer than 1 after the targets raises a ValueError.

	A profile output, `(batch_size, n_targets, length)`, has no single value
	per target to explain. It used to raise a RuntimeError from broadcasting
	inside the convergence check.
	"""

	torch.manual_seed(0)
	model = LambdaWrapper(FlattenDense(n_outputs=6), lambda model, X: model(
		X).reshape(X.shape[0], *shape))

	assert_raises(ValueError, deep_lift_shap, model, X, n_shuffles=2,
		device=device, random_state=0)


def test_deep_lift_shap_empty_X(device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	X_empty = torch.zeros(0, 4, 100)

	assert_raises(ValueError, deep_lift_shap, model, X_empty,
		n_shuffles=2, device=device, random_state=0)


def test_deep_lift_shap_return_references_named_tuple(X, device):
	from tangermeme.results import AttributionReferencesResult

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	result = deep_lift_shap(model, X[:2], n_shuffles=2,
		return_references=True, device=device, random_state=0)

	attributions, references = result
	assert torch.equal(result.attributions, attributions)
	assert torch.equal(result.references, references)
	assert isinstance(result, AttributionReferencesResult)
	assert isinstance(result, tuple)

	refs = shuffle(X[:2], n=2, random_state=0)
	result = deep_lift_shap(model, X[:2], references=refs,
		return_references=True, device=device, random_state=0)
	assert torch.equal(result.references, refs)

	attr = deep_lift_shap(model, X[:2], n_shuffles=2,
		return_references=False, device=device, random_state=0)
	assert isinstance(attr, torch.Tensor)


def test_deep_lift_shap_verbose(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_quiet = deep_lift_shap(model, X[:2], n_shuffles=2, device=device,
		random_state=0, verbose=False)
	X_loud = deep_lift_shap(model, X[:2], n_shuffles=2, device=device,
		random_state=0, verbose=True)

	assert_array_almost_equal(X_quiet, X_loud)


# Every attribute `_clear_hooks` removes from a module.
CLEARED_ATTRIBUTES = ["_dls_handles", "_caches", "_fwd_counter",
	"_bw_idx", "_staged", "input", "output", "left", "right"]


def test_deep_lift_shap_clears_hook_caches_on_error(X, device):
	torch.manual_seed(0)
	model = ConvSoftmax(dim=0)

	# The softmax rule raises on the batch axis after `_b_hook` has put the
	# cached activations on the module, so the `finally` block must remove them.
	assert_raises(ValueError, deep_lift_shap, model, X[:2], n_shuffles=2,
		device=device, random_state=0)

	for module in model.modules():
		for name in CLEARED_ATTRIBUTES:
			assert name not in module.__dict__


def test_deep_lift_shap_softmax_channel_axis(X, references, device):
	"""The softmax rule follows whichever axis the module normalizes over.

	The rule used to reduce over a hardcoded last axis and refused a softmax
	over the channels of an (N, C, L) tensor.
	"""

	torch.manual_seed(0)
	model = ConvSoftmax(dim=1)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references, device=device,
			random_state=0, warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0032,  0.0000, -0.0000,  0.0071],
		 [ 0.0000,  0.0000,  0.0346, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000],
		 [ 0.0000, -0.0172,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0122,  0.0000],
		 [ 0.0022,  0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0179,  0.0000, -0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0134]]], 4)


def test_deep_lift_shap_softmax_axes_agree(X, references, device):
	# Normalizing over the length axis is reachable as both -1 and 2, and the
	# rule resolves the negative index rather than treating them differently.
	torch.manual_seed(0)
	neg = ConvSoftmax(dim=-1)

	torch.manual_seed(0)
	pos = ConvSoftmax(dim=2)

	X_attr0 = deep_lift_shap(neg, X, references=references, device=device,
		random_state=0)
	X_attr1 = deep_lift_shap(pos, X, references=references, device=device,
		random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1, 4)


def test_deep_lift_shap_softmax_peaked_logits(X, references, device):
	"""A peaked softmax still has to satisfy summation-to-delta.

	The product of `delta_a / delta_x` and `delta_log(a) / delta_a` is
	exactly one, so the rule folds them together. Peaked logits make most
	exponentials small enough that guarding each ratio with its own
	threshold fails, by an error that is not floating point and so remains
	in float64.
	"""

	torch.manual_seed(0)
	model = ConvSoftmax(logit_scale=25.0).double()

	X, references = X[:4].double(), references[:4].double()

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, warning_threshold=numpy.inf)

	with torch.no_grad():
		y = model(X)[:, 0]
		y_ref = model(references.reshape(-1, *X.shape[1:]))[:, 0]
		y_ref = y_ref.reshape(references.shape[:2]).mean(dim=-1)

	deltas = X_attr.sum(dim=(1, 2)).cpu() - (y - y_ref).cpu()
	assert_array_almost_equal(deltas, numpy.zeros(X.shape[0]), 4)


def test_deep_lift_shap_glu_length_axis(X, references, device):
	"""The rule follows `module.dim` rather than assuming the channel axis.

	`dim=-1` halves the length instead, which swaps which axis the two
	operands are split along and which one the output keeps.
	"""

	torch.manual_seed(0)
	model = ConvGLU(seq_len=X.shape[-1], dim=-1)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X, references=references,
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32


def test_glu_rule_batch_axis_raises(device):
	# Gating over the batch axis would pair an example with its own reference.
	# The rule is called directly because a model would have to be built to
	# survive the halved batch.
	torch.manual_seed(0)

	glu = torch.nn.GLU(dim=0).to(device)
	X_ = torch.randn(8, 4, 20, device=device)

	glu.input = X_
	glu.output = glu(X_)

	grad_input = (torch.randn_like(X_),)
	grad_output = (torch.randn_like(glu.output),)

	assert_raises(ValueError, _glu, glu, grad_input, grad_output)


def test_deep_lift_shap_glu_matches_explicit_gate(X, references, device):
	"""`_glu` must agree with the same gate written out of hookable modules.

	`a * sigmoid(b)` built from `torch.nn.Sigmoid` and `BilinearOp` goes
	through two other rules, so it is an independent check on `_glu`.
	"""

	class ExplicitGate(torch.nn.Module):
		def __init__(self, source):
			super().__init__()
			self.conv = source.conv
			self.sigmoid = torch.nn.Sigmoid()
			self.prod = BilinearOp("...,...->...")
			self.dense = source.dense

		def forward(self, X, alpha=0, beta=1):
			a, b = self.conv(X).chunk(2, dim=1)
			h = self.prod(a, self.sigmoid(b))
			return self.dense(h.reshape(h.shape[0], -1)) * beta + alpha

	torch.manual_seed(0)
	model = ConvGLU(seq_len=X.shape[-1])
	explicit = ExplicitGate(model)

	with torch.no_grad():
		assert torch.allclose(model(X), explicit(X), atol=1e-6)

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0)
	X_attr_ = deep_lift_shap(explicit, X, references=references,
		device=device, random_state=0)

	assert_array_almost_equal(X_attr, X_attr_, 5)


def test_deep_lift_shap_softmax_batch_axis_raises(X, references, device):
	"""Softmax over the batch axis is the one case that cannot be supported.

	DeepLIFT stacks each example with its reference along that axis, so
	normalizing over it mixes the two and the rule has no meaning.
	"""

	torch.manual_seed(0)
	model = ConvSoftmax(dim=0)

	assert_raises(ValueError, deep_lift_shap, model, X, references=references,
		device=device, random_state=0)


def _rule_grad(rule, x, x_ref, g, dim=-1):
	"""A softmax or log-softmax rule's gradient for the example half, with
	the upstream gradient g on both halves."""

	module = types.SimpleNamespace(input=torch.cat([x, x_ref]), dim=dim)
	grad, = rule(module, None, (torch.cat([g, g]),))
	return grad[:len(x)]


@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0])
def test_log_softmax_sums_to_the_change_in_output(scale):
	"""sum_j grad_j (x_j - x_ref_j) = sum_j g_j (y_j - y_ref_j), for logits
	far apart and close together, in float64."""

	gen = torch.Generator().manual_seed(0)
	x = torch.randn(6, 50, generator=gen, dtype=torch.float64) * 5
	x_ref = x + torch.randn(6, 50, generator=gen, dtype=torch.float64) * scale
	g = torch.randn(6, 50, generator=gen, dtype=torch.float64)

	grad = _rule_grad(_log_softmax, x, x_ref, g)
	lhs = (grad * (x - x_ref)).sum(dim=-1)
	rhs = (g * (torch.log_softmax(x, -1) - torch.log_softmax(x_ref, -1))).sum(
		dim=-1)
	torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-12)


def test_log_softmax_is_the_gradient_when_nothing_moves():
	"""At x = x_ref every secant falls back to the derivative at the
	reference, and the rule is the ordinary vector-Jacobian product."""

	gen = torch.Generator().manual_seed(1)
	x = torch.randn(4, 30, generator=gen, dtype=torch.float64)
	g = torch.randn(4, 30, generator=gen, dtype=torch.float64)

	expected = g - torch.softmax(x, -1) * g.sum(dim=-1, keepdim=True)
	torch.testing.assert_close(_rule_grad(_log_softmax, x, x.clone(), g), expected)


def test_log_softmax_does_not_underflow():
	"""A logit 1,000 below the others has a probability of exp(-1000), zero
	in float32, and the rule still sums to the change in output."""

	x = torch.zeros(1, 8)
	x[0, 0] = -1000.0
	x_ref = torch.zeros(1, 8)
	g = torch.ones(1, 8)

	grad = _rule_grad(_log_softmax, x, x_ref, g)
	assert bool(torch.isfinite(grad).all())

	dy = (g * (torch.log_softmax(x, -1) - torch.log_softmax(x_ref, -1))).sum()
	torch.testing.assert_close((grad * (x - x_ref)).sum(), dy)


@pytest.mark.parametrize("rule, op", [(_softmax, torch.softmax),
	(_log_softmax, torch.log_softmax)])
@pytest.mark.parametrize("gap", [100.0, 1000.0])
def test_softmax_rules_maxima_far_apart(rule, op, gap):
	"""When the example's and the reference's maxima differ by more than
	float32's exp range, every exponent of one half underflows, and the rule
	still sums to the change in output."""

	gen = torch.Generator().manual_seed(3)
	x = torch.randn(4, 1000, generator=gen)
	x_ref = torch.randn(4, 1000, generator=gen) + gap
	g = torch.randn(4, 1000, generator=gen)

	grad = _rule_grad(rule, x, x_ref, g)
	assert bool(torch.isfinite(grad).all())

	lhs = (grad * (x - x_ref)).sum(dim=-1).double()
	rhs = (g.double() * (op(x.double(), -1) - op(x_ref.double(), -1))).sum(
		dim=-1)
	torch.testing.assert_close(lhs, rhs, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("rule", [_softmax, _log_softmax])
def test_softmax_rules_fully_masked_row_is_finite(rule):
	"""An example row masked to -inf throughout has an underflowed sum and no
	finite log-sum-exp; the rule stays finite there and in the other rows."""

	gen = torch.Generator().manual_seed(4)
	x = torch.randn(3, 6, generator=gen)
	x_ref = torch.randn(3, 6, generator=gen)
	x[0] = float("-inf")
	g = torch.randn(3, 6, generator=gen)

	assert bool(torch.isfinite(_rule_grad(rule, x, x_ref, g)).all())


def test_log_softmax_keeps_half_precision_finite():
	gen = torch.Generator().manual_seed(2)
	x = torch.randn(4, 30, generator=gen).half()
	x_ref = torch.randn(4, 30, generator=gen).half()

	grad = _rule_grad(_log_softmax, x, x_ref, torch.ones_like(x))
	assert grad.dtype == torch.float32
	assert bool(torch.isfinite(grad).all())


def test_deep_lift_shap_log_softmax_peaked_logits(X, references, device):
	"""Peaked logits drive most probabilities toward zero, where a log of the
	softmax underflows, and summation-to-delta still holds."""

	torch.manual_seed(0)
	model = ConvLogSoftmax(logit_scale=25.0).double()

	X, references = X[:4].double(), references[:4].double()

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		random_state=0, warning_threshold=numpy.inf)

	with torch.no_grad():
		y = model(X)[:, 0]
		y_ref = model(references.reshape(-1, *X.shape[1:]))[:, 0]
		y_ref = y_ref.reshape(references.shape[:2]).mean(dim=-1)

	deltas = X_attr.sum(dim=(1, 2)).cpu() - (y - y_ref).cpu()
	assert_array_almost_equal(deltas, numpy.zeros(X.shape[0]), 4)


def test_deep_lift_shap_log_softmax_channel_axis(X, references, device):
	"""The rule follows the axis the module normalizes over, here the
	channels, reachable as both 1 and -2."""

	torch.manual_seed(0)
	pos = ConvLogSoftmax(dim=1)

	torch.manual_seed(0)
	neg = ConvLogSoftmax(dim=-2)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr0 = deep_lift_shap(pos, X, references=references,
			device=device, random_state=0, warning_threshold=_rule_threshold(
			device))

	X_attr1 = deep_lift_shap(neg, X, references=references, device=device,
		random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1, 4)


@pytest.mark.parametrize("dim", [0, None])
def test_deep_lift_shap_log_softmax_batch_axis_raises(X, references, device,
		dim):
	"""LogSoftmax over the batch axis cannot be supported, as for the
	softmax. With dim=None, torch normalizes a three-dimensional input over
	its first axis, the batch axis, and the rule follows torch rather than
	quietly normalizing over another."""

	torch.manual_seed(0)
	model = ConvLogSoftmax(dim=dim)

	with warnings.catch_warnings():
		# torch warns that the implicit dim of LogSoftmax(dim=None) is
		# deprecated.
		warnings.simplefilter("ignore", category=UserWarning)

		assert_raises(ValueError, deep_lift_shap, model, X,
			references=references, device=device, random_state=0)


@pytest.mark.parametrize("rule, op", [(_softmax, torch.nn.Softmax),
	(_log_softmax, torch.nn.LogSoftmax)])
@pytest.mark.parametrize("ndim", [2, 4])
def test_softmax_rules_dim_none_follow_torch(rule, op, ndim):
	"""With dim=None, torch normalizes an input of two or four dimensions
	over its second axis, and both rules do too."""

	gen = torch.Generator().manual_seed(5)
	shape = (6, 5, 7, 3)[:ndim]
	inp = torch.randn(*shape, generator=gen)
	g = torch.randn(*shape, generator=gen)

	with warnings.catch_warnings():
		# torch warns that the implicit dim is deprecated.
		warnings.simplefilter("ignore", category=UserWarning)
		torch.testing.assert_close(op(dim=None)(inp), op(dim=1)(inp))

	grad, = rule(types.SimpleNamespace(input=inp, dim=None), None, (g,))
	grad_, = rule(types.SimpleNamespace(input=inp, dim=1), None, (g,))
	assert torch.equal(grad, grad_)


@pytest.mark.parametrize("rule", [_softmax, _log_softmax])
def test_softmax_rules_dim_none_batch_axis_raises(rule):
	"""With dim=None, torch normalizes a three-dimensional input over its
	first axis, the batch axis, which both rules reject."""

	inp = torch.randn(4, 5, 7)
	module = types.SimpleNamespace(input=inp, dim=None)
	assert_raises(ValueError, rule, module, None, (torch.ones_like(inp),))


def test_deep_lift_shap_multihead_attention(X, references, device):
	"""Attention built from hookable modules satisfies summation-to-delta."""

	torch.manual_seed(0)
	model = MultiHeadAttention()

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X[:4], references=references[:4],
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X[:4].shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4], [
		[[ 0.0273, -0.0000, -0.0000,  0.0234],
		 [ 0.0000,  0.0000,  0.0085,  0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000],
		 [-0.0000, -0.0267,  0.0000, -0.0000]],

		[[ 0.0000, -0.0000, -0.0519,  0.0000],
		 [ 0.0453,  0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0841,  0.0000, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0091]]], 4)


def test_deep_lift_shap_transformer_functional_ops(X, references, device):
	"""torch's own TransformerEncoderLayer is not fully attributable.

	MultiheadAttention computes its softmax and matmuls functionally, so they
	get no rule and the convergence check fails. If functional ops gain
	support, this test has to change.
	"""

	torch.manual_seed(0)
	model = Transformer()

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X[:4],
			references=references[:4], device=device, random_state=0,
			warning_threshold=_rule_threshold(device))


###
# Transformer blocks: pre-norm and post-norm, GELU and SiLU feedforwards,
# stacks and a positional embedding, each a different graph for the rules.
###


TRANSFORMER_BLOCKS = [
	{},
	{"pre_norm": True},
	{"activation": "silu"},
	{"pre_norm": True, "activation": "silu"},
	{"n_blocks": 2},
	{"pre_norm": True, "n_blocks": 2},
	{"positional": True},
	{"pre_norm": True, "n_blocks": 2, "positional": True,
		"activation": "silu"},
]

TRANSFORMER_IDS = ["post_norm_gelu", "pre_norm_gelu", "post_norm_silu",
	"pre_norm_silu", "post_norm_stacked", "pre_norm_stacked",
	"learned_positional", "stacked_pre_norm_positional_silu"]

TRANSFORMER_PARAMS = pytest.mark.parametrize("kwargs,name",
	list(zip(TRANSFORMER_BLOCKS, TRANSFORMER_IDS)), ids=TRANSFORMER_IDS)

# First two examples, first four positions.
TRANSFORMER_REGRESSION = {
	"post_norm_gelu": [
		[[ 0.0282,  0.0000,  0.0000,  0.0244],
		 [ 0.0000,  0.0000, -0.0739, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0276, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0647,  0.0000],
		 [ 0.0221, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0705, -0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0141]]],
	"pre_norm_gelu": [
		[[ 0.0118, -0.0000,  0.0000,  0.0155],
		 [-0.0000,  0.0000, -0.0267, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0029, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0323,  0.0000],
		 [ 0.0043,  0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0123, -0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0050]]],
	"post_norm_silu": [
		[[ 0.0277,  0.0000,  0.0000,  0.0229],
		 [ 0.0000,  0.0000, -0.0752, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0286, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0639,  0.0000],
		 [ 0.0221, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0727, -0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0140]]],
	"pre_norm_silu": [
		[[ 0.0111,  0.0000,  0.0000,  0.0137],
		 [-0.0000,  0.0000, -0.0276, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0035, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0312,  0.0000],
		 [ 0.0036,  0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0134, -0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0047]]],
	"post_norm_stacked": [
		[[ 0.0025, -0.0000, -0.0000, -0.0671],
		 [ 0.0000,  0.0000,  0.0550,  0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0062,  0.0000,  0.0000]],

		[[ 0.0000,  0.0000, -0.0695, -0.0000],
		 [ 0.0122,  0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0094,  0.0000,  0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0619]]],
	"pre_norm_stacked": [
		[[ 0.0007,  0.0000, -0.0000, -0.0255],
		 [ 0.0000,  0.0000,  0.0244,  0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0017,  0.0000,  0.0000]],

		[[ 0.0000, -0.0000, -0.0332, -0.0000],
		 [ 0.0032, -0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0141,  0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0285]]],
	"learned_positional": [
		[[ 0.0335,  0.0000,  0.0000, -0.0149],
		 [ 0.0000, -0.0000, -0.0286, -0.0000],
		 [-0.0000,  0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0408, -0.0000,  0.0000]],

		[[ 0.0000,  0.0000,  0.0294, -0.0000],
		 [ 0.0298,  0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0051, -0.0000,  0.0000],
		 [ 0.0000, -0.0000, -0.0000,  0.0150]]],
	"stacked_pre_norm_positional_silu": [
		[[ 0.0132,  0.0000,  0.0000,  0.0200],
		 [-0.0000, -0.0000,  0.0070, -0.0000],
		 [-0.0000,  0.0000, -0.0000, -0.0000],
		 [ 0.0000, -0.0087, -0.0000,  0.0000]],

		[[ 0.0000,  0.0000,  0.0044,  0.0000],
		 [ 0.0036, -0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0211, -0.0000, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0012]]],
}


@TRANSFORMER_PARAMS
def test_deep_lift_shap_transformer_block(X, references, device, kwargs, name):
	"""Every arrangement must satisfy summation-to-delta end to end.

	A single unhooked op anywhere in the stack breaks the convergence
	guarantee for the whole model, so this is the check that the rules
	compose rather than only working one at a time.
	"""

	torch.manual_seed(0)
	model = TransformerBlock(**kwargs)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X[:4], references=references[:4],
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X[:4].shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:2, :, :4],
		TRANSFORMER_REGRESSION[name], 4)


ATTENTION_MASKS = [
	("causal", lambda v: torch.triu(torch.full((100, 100), v), diagonal=1)),
	("padding", lambda v: torch.cat([torch.zeros(100, 80),
		torch.full((100, 20), v)], dim=1)),
]
MASK_VALUES = [("neg1e9", -1e9), ("neginf", float("-inf"))]

MASK_PARAMS = pytest.mark.parametrize("mask_fn,value",
	[(fn, v) for _, fn in ATTENTION_MASKS for _, v in MASK_VALUES],
	ids=[f"{mn}_{vn}" for mn, _ in ATTENTION_MASKS for vn, _ in MASK_VALUES])


@MASK_PARAMS
def test_deep_lift_shap_attention_mask(X, references, device, mask_fn, value):
	"""A saturated attention mask must not produce NaN attributions.

	A masked weight underflows to exactly zero in both the example and the
	reference. A `1 / a_ref` fallback there used to give `0 * inf` and make
	every attribution in the batch NaN. Finiteness is asserted separately
	because `deltas > warning_threshold` is False for NaN.
	"""

	torch.manual_seed(0)
	model = TransformerBlock(mask=mask_fn(value))

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X[:4], references=references[:4],
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X[:4].shape
	assert torch.isfinite(X_attr).all()


@MASK_PARAMS
def test_transformer_block_attention_mask_changes_output(X, mask_fn, value):
	# The mask has to change the model's output, or the test above would pass
	# on a model that ignored it.
	torch.manual_seed(0)
	model = TransformerBlock(mask=mask_fn(value))

	with torch.no_grad():
		masked = model(X[:4])
		model.mask = None
		unmasked = model(X[:4])

	assert_raises(AssertionError, assert_array_almost_equal, masked, unmasked, 4)


def test_deep_lift_shap_attention_mask_value_independence(X, references, device):
	# -1e9 and -inf both saturate the softmax to the same weights, so the
	# attributions must not depend on which one the model used.
	mask = torch.triu(torch.ones(100, 100), diagonal=1)

	torch.manual_seed(0)
	a = deep_lift_shap(TransformerBlock(mask=mask * -1e9), X[:4],
		references=references[:4], device=device, random_state=0)

	torch.manual_seed(0)
	b = deep_lift_shap(TransformerBlock(mask=torch.where(mask.bool(),
		float("-inf"), 0.0)), X[:4], references=references[:4], device=device,
		random_state=0)

	assert_array_almost_equal(a, b, 4)


def test_deep_lift_shap_fully_masked_row(X, references, device):
	"""A query attending to nothing is only attributable if the model is.

	With a large finite mask the row softmaxes to a uniform distribution and
	attribution works. With -inf, torch's own forward pass returns NaN for
	that row, so NaN attributions are the correct result.
	"""

	mask = torch.zeros(100, 100)
	mask[5, :] = -1e9

	torch.manual_seed(0)
	model = TransformerBlock(mask=mask)
	assert torch.isfinite(model(X[:4])).all()

	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, random_state=0)
	assert torch.isfinite(X_attr).all()

	torch.manual_seed(0)
	inf_model = TransformerBlock(mask=torch.where(mask.bool(),
		float("-inf"), 0.0))
	assert not torch.isfinite(inf_model(X[:4])).all()


BILINEAR_MODELS = [(ConvBilinear, None), (ConvBilinearMatmul, None),
	(ConvBilinearEinsum, None), (ConvCustomGate, CustomGate)]
BILINEAR_IDS = ["bilinear_elementwise", "bilinear_matmul", "bilinear_einsum",
	"custom_bilinear"]


@pytest.mark.parametrize("model_cls,op", [(SmallDeepSEA, None),
	(SharedActivation, None)] + BILINEAR_MODELS,
	ids=["small_deepsea", "shared_activation"] + BILINEAR_IDS)
def test_deep_lift_shap_clears_hook_caches(X, device, model_cls, op):
	model, kwargs = _rule_model(model_cls, op)

	deep_lift_shap(model, X[:2], n_shuffles=2, device=device, random_state=0,
		**kwargs)

	# Cached activations and operands left attached would pin memory as large
	# as the activations for the life of the model.
	for module in model.modules():
		for name in CLEARED_ATTRIBUTES:
			assert name not in module.__dict__


def test_deep_lift_shap_clears_bilinear_caches_on_error(X, device):
	model, kwargs = _rule_model(ConvCustomGate, CustomGate)

	# `target=5` is out of range for a one-output model, so the call raises
	# after CustomGate's forward pass has cached its operands on itself.
	assert_raises(IndexError, deep_lift_shap, model, X[:2], target=5,
		n_shuffles=2, device=device, random_state=0, **kwargs)

	for module in model.modules():
		for name in CLEARED_ATTRIBUTES:
			assert name not in module.__dict__


def test_deep_lift_shap_preserves_user_attributes(X, device):
	torch.manual_seed(0)
	model = AttributeNameConv()

	deep_lift_shap(model, X[:2], n_shuffles=2, device=device, random_state=0)

	# The caches are cleared across every module, so attributes that only
	# share a name with them must survive the call.
	assert model.input == "sequence"
	assert model.output == 1
	assert model.conv.input == "kernel"
	assert model.conv.output == "logits"
	assert model.left == "5-prime"
	assert model.right == "3-prime"
	assert model.conv.left == "upstream"
	assert model.conv.right == "downstream"


###
# Attention pooling, the layer Enformer pools with. It changes the length of
# its input and can mask the logits before its softmax.
###


ATTENTION_POOLS = [
	{"pool_size": 2},
	{"pool_size": 3},
	{"pool_size": 5},
]

ATTENTION_POOL_IDS = ["even", "padded", "wide"]


# First two examples, first four positions, for the pools whose values are
# pinned.
ATTENTION_POOL_REGRESSION = {
	"even": [
		[[-0.0038,  0.0000,  0.0000, -0.0013],
		 [ 0.0000, -0.0000, -0.0012, -0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000,  0.0058,  0.0000, -0.0000]],

		[[-0.0000, -0.0000, -0.0036, -0.0000],
		 [ 0.0024, -0.0000,  0.0000, -0.0000],
		 [-0.0000,  0.0063,  0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0010]]],

	"padded": [
		[[ 0.0008,  0.0000,  0.0000, -0.0086],
		 [ 0.0000, -0.0000, -0.0010, -0.0000],
		 [-0.0000,  0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0094, -0.0000, -0.0000]],

		[[ 0.0000,  0.0000, -0.0007,  0.0000],
		 [ 0.0031,  0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0207,  0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0006]]],
}


@pytest.mark.parametrize("kwargs,name", list(zip(ATTENTION_POOLS,
	ATTENTION_POOL_IDS)), ids=ATTENTION_POOL_IDS)
def test_deep_lift_shap_attention_pool(X, references, device, kwargs, name):
	"""Attention pooling written from hookable modules converges.

	`pool_size=3` does not divide the length of 100, which sends the layer
	through its padded and masked path.
	"""

	torch.manual_seed(0)
	model = ConvAttentionPool(**kwargs)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X[:4], references=references[:4],
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device))

	assert X_attr.shape == X[:4].shape
	assert X_attr.dtype == torch.float32

	if name in ATTENTION_POOL_REGRESSION:
		assert_array_almost_equal(X_attr[:2, :, :4],
			ATTENTION_POOL_REGRESSION[name], 4)


ATTENTION_MODELS = [MultiHeadAttention, ConvAttentionPool] + [
	partial(TransformerBlock, **kwargs) for kwargs in TRANSFORMER_BLOCKS]
ATTENTION_IDS = ["multihead_attention", "attention_pool"] + TRANSFORMER_IDS


@pytest.mark.parametrize("model_cls", ATTENTION_MODELS, ids=ATTENTION_IDS)
def test_deep_lift_shap_attention_batch_size(X, references, device, model_cls):
	torch.manual_seed(0)
	model = model_cls()

	X, references = X[:4], references[:4]

	X_attr0 = deep_lift_shap(model, X, references=references, device=device,
		random_state=0)
	X_attr1 = deep_lift_shap(model, X, references=references, batch_size=1,
		device=device, random_state=0)
	X_attr2 = deep_lift_shap(model, X, references=references, batch_size=100000,
		device=device, random_state=0)

	# Attention, pooling and LayerNorm mix along the length axis but never
	# across the batch, so batching must not change the result.
	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr0, X_attr2, 4)


@pytest.mark.parametrize("model_cls", ATTENTION_MODELS, ids=ATTENTION_IDS)
def test_deep_lift_shap_attention_independence(X, references, device,
	model_cls):
	torch.manual_seed(0)
	model = model_cls()

	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, random_state=0)
	X_attr0 = deep_lift_shap(model, X[0:1], references=references[0:1],
		device=device, random_state=0)
	X_attr2 = deep_lift_shap(model, X[2:4], references=references[2:4],
		device=device, random_state=0)

	assert_array_almost_equal(X_attr[0:1], X_attr0, 4)
	assert_array_almost_equal(X_attr[2:4], X_attr2, 4)


@pytest.mark.parametrize("kwargs", ATTENTION_POOLS, ids=ATTENTION_POOL_IDS)
def test_deep_lift_shap_attention_pool_functional_ops(X, references, device,
	kwargs):
	"""The form `enformer_pytorch` ships cannot be attributed as it stands.

	Its softmax and product are function calls that get no rule, so the
	convergence check fails. Making only the softmax a module would not fix
	it, since the product is the second non-linearity.
	"""

	torch.manual_seed(0)
	model = ConvAttentionPool(hookable=False, **kwargs)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		assert_raises(RuntimeWarning, deep_lift_shap, model, X[:4],
			references=references[:4], device=device, random_state=0,
			warning_threshold=_rule_threshold(device))


@pytest.mark.parametrize("kwargs", ATTENTION_POOLS, ids=ATTENTION_POOL_IDS)
def test_deep_lift_shap_attention_pool_integrated_gradients_op(X, references,
	device, kwargs):
	"""The functional form converges once the whole layer gets a rule.

	`integrated_gradients_op` needs no rule for the operations inside the
	module it is registered for, so it attributes the layer as shipped.
	"""

	torch.manual_seed(0)
	model = ConvAttentionPool(hookable=False, **kwargs)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(model, X[:4], references=references[:4],
			device=device, random_state=0,
			warning_threshold=_rule_threshold(device),
			additional_nonlinear_ops={
				AttentionPool: integrated_gradients_op(K=8, name="attnpool")})

	torch.manual_seed(0)
	X_attr_ = deep_lift_shap(ConvAttentionPool(**kwargs), X[:4],
		references=references[:4], device=device, random_state=0)

	# The path integral and the rescale rule are different attributions of a
	# non-linear layer, so they agree only to 3 decimals. The gap does not
	# shrink with K, so it is not quadrature error.
	assert_array_almost_equal(X_attr, X_attr_, 3)


###
# The rule table, which `deep_lift_shap` and `pisa` share.
###


def _captured_ops(entry_point, X):
	"""Return the rule table `entry_point` attaches to the model's modules."""

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	captured = {}

	# The table is attached to every module for the duration of the call and
	# deleted in the `finally`, so it has to be read from inside one.
	original = torch.nn.Module.__setattr__

	def _setattr(self, name, value):
		if name == "_NON_LINEAR_OPS" and not captured:
			captured.update(value)
		original(self, name, value)

	torch.nn.Module.__setattr__ = _setattr
	try:
		entry_point(model, X, device="cpu", n_shuffles=2, random_state=0)
	finally:
		torch.nn.Module.__setattr__ = original

	return captured


def test_deep_lift_shap_and_pisa_share_one_rule_table():
	"""Both entry points must register the same rule for the same type.

	A rule missing from one table would be silently treated as linear
	through that entry point.
	"""

	X_ = random_one_hot((2, 4, 100), random_state=0).type(torch.float32)

	dls_ops = _captured_ops(deep_lift_shap, X_)
	pisa_ops = _captured_ops(pisa, X_)

	assert dls_ops == pisa_ops
	assert dls_ops == _build_nonlinear_ops()


def test_build_nonlinear_ops_covers_the_documented_types():
	ops = _build_nonlinear_ops()

	assert ops[torch.nn.ReLU] is _nonlinear
	assert ops[torch.nn.MaxPool1d] is _maxpool
	assert ops[torch.nn.MaxPool2d] is _maxpool
	assert ops[torch.nn.Softmax] is _softmax
	assert ops[torch.nn.LogSoftmax] is _log_softmax
	assert ops[torch.nn.LayerNorm] is _layernorm
	assert ops[torch.nn.RMSNorm] is _rmsnorm
	assert ops[torch.nn.GLU] is _glu
	assert ops[BilinearOp] is _bilinear

	# Nothing linear may be in the table; a rule for one of these would be
	# applied where none is needed.
	for cls in (torch.nn.Conv1d, torch.nn.Linear, torch.nn.BatchNorm1d,
		torch.nn.AvgPool1d, torch.nn.Embedding, torch.nn.Dropout):
		assert cls not in ops


def test_build_nonlinear_ops_returns_a_fresh_table():
	# `additional_nonlinear_ops` is merged into the returned table, so a
	# shared instance would leak one call's overrides into the next.
	first = _build_nonlinear_ops()
	second = _build_nonlinear_ops({torch.nn.ReLU: _maxpool})

	assert first is not second
	assert first[torch.nn.ReLU] is _nonlinear
	assert second[torch.nn.ReLU] is _maxpool
	assert _build_nonlinear_ops()[torch.nn.ReLU] is _nonlinear


###
# The hook switch in `_deep_lift_utils`, which lets a rule re-run its own
# module without the forward hooks overwriting the activations it is reading.
###


@pytest.fixture(autouse=True)
def _hook_state():
	"""Leave the global switch as it was found, whatever a test does to it."""

	previous = _HookState.enabled
	yield
	_HookState.enabled = previous


###


def test_disable_hooks_context():
	assert _hooks_disabled() is False

	with _disable_hooks():
		assert _hooks_disabled() is True

	assert _hooks_disabled() is False


def test_disable_hooks_restores_on_exception():
	# The restore lives in a `finally`, so a hook that raises partway through
	# must not leave every later attribution silently un-hooked.
	def _raise():
		with _disable_hooks():
			raise ValueError("boom")

	assert_raises(ValueError, _raise)
	assert _hooks_disabled() is False


def test_disable_hooks_nested():
	# The context restores the previous value, so an inner exit must not
	# re-enable hooks for an outer block that is still disabled.
	with _disable_hooks():
		assert _hooks_disabled() is True

		with _disable_hooks():
			assert _hooks_disabled() is True

		assert _hooks_disabled() is True

	assert _hooks_disabled() is False


###


def test_disable_hooks_stops_activation_caching():
	module = torch.nn.ReLU()
	module._caches, module._fwd_counter = {}, 0
	X = torch.randn(2, 4, requires_grad=True)

	with _disable_hooks():
		_f_hook(module, (X,), X)

	# `integrated_gradients_op` re-runs the module inside its own backward hook,
	# and that call must not be filed with the ones the backward pass reads.
	assert module._caches == {}
	assert module._fwd_counter == 0

	_f_hook(module, (X,), X)

	assert module._fwd_counter == 1
	assert sorted(module._caches[0]) == ["input", "output"]


def test_disable_hooks_stops_backward_rule():
	module = torch.nn.ReLU()
	grad_input = (torch.zeros(2, 4),)
	called = []

	def rule(module, grad_input, grad_output):
		called.append(True)
		return (torch.ones(2, 4),)

	module._NON_LINEAR_OPS = {torch.nn.ReLU: rule}
	module._caches, module._bw_idx = {0: {}}, 0

	with _disable_hooks():
		assert _b_hook(module, grad_input, None) is None

	assert called == []

	# A disabled hook returns None, leaving the gradient untouched, and leaves
	# `_bw_idx` for the forward call that still has to be attributed.
	multipliers = _b_hook(module, grad_input, None)

	assert called == [True]
	assert torch.equal(multipliers[0], torch.ones(2, 4))


def test_disable_hooks_stops_bilinear_caching():
	op = BilinearOp("...,...->...")
	op._NON_LINEAR_OPS = {BilinearOp: _bilinear}

	left, right = torch.randn(2, 4), torch.randn(2, 4)
	op(left, right)

	assert torch.equal(op._staged["left"], left)
	assert torch.equal(op._staged["right"], right)

	other = torch.ones(2, 4)
	with _disable_hooks():
		op(other, other)

	# The operands cached by the original forward pass must survive a
	# re-entrant call, because `_bilinear` reads them after it returns.
	assert torch.equal(op._staged["left"], left)
	assert torch.equal(op._staged["right"], right)


def test_bilinear_does_not_cache_without_hooks():
	op = BilinearOp("...,...->...")
	left, right = torch.randn(2, 4), torch.randn(2, 4)

	out = op(left, right)

	# Outside an attribution call there is no `_NON_LINEAR_OPS`, so the op is
	# a plain elementwise product and caches nothing.
	assert torch.equal(out, left * right)
	assert "_staged" not in op.__dict__
	assert "left" not in op.__dict__
	assert "right" not in op.__dict__


###


# Each entry is (model class, X_attr[:2, :, :4] of the model that shares its
# module).
SHARED_MODELS = {
	"activation": (SharedActivation, [
		[[ 0.0002, -0.0000,  0.0000,  0.0001],
		 [-0.0000, -0.0000, -0.0001,  0.0000],
		 [ 0.0000, -0.0000,  0.0000,  0.0000],
		 [ 0.0000, -0.0003, -0.0000, -0.0000]],

		[[ 0.0000,  0.0000, -0.0012, -0.0000],
		 [ 0.0002, -0.0000, -0.0000, -0.0000],
		 [-0.0000, -0.0024,  0.0000,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0002]]]),

	"pool": (SharedPool, [
		[[-0.0006,  0.0000, -0.0000,  0.0017],
		 [-0.0000,  0.0000, -0.0047, -0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0011, -0.0000, -0.0000]],

		[[-0.0000, -0.0000,  0.0002, -0.0000],
		 [ 0.0001, -0.0000, -0.0000,  0.0000],
		 [-0.0000, -0.0045,  0.0000,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0002]]]),

	"branch": (SharedBranch, [
		[[-0.0038, -0.0000,  0.0000, -0.0008],
		 [-0.0000, -0.0000,  0.0018, -0.0000],
		 [ 0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0012, -0.0000, -0.0000]],

		[[ 0.0000, -0.0000,  0.0095,  0.0000],
		 [-0.0148, -0.0000, -0.0000,  0.0000],
		 [ 0.0000, -0.0139, -0.0000,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0108]]]),

	"dilated_conv": (DilatedConv, [
		[[ 0.0010,  0.0000,  0.0000,  0.0001],
		 [ 0.0000,  0.0000, -0.0008, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0009,  0.0000, -0.0000]],

		[[ 0.0000,  0.0000,  0.0006,  0.0000],
		 [ 0.0001,  0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0013, -0.0000, -0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0003]]]),
}


@pytest.mark.parametrize("model_cls,expected", list(SHARED_MODELS.values()),
	ids=list(SHARED_MODELS))
def test_deep_lift_shap_shared_module(X, references, device, model_cls,
	expected):
	torch.manual_seed(0)
	shared = model_cls(share=True)
	separate = model_cls(share=False)
	separate.load_state_dict(shared.state_dict())

	# Reusing a module used to leave every call but the last one attributed
	# against the wrong activations, which breaks summation-to-delta.
	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = deep_lift_shap(shared, X, references=references,
			device=device, random_state=0, warning_threshold=1e-4)

	X_attr_ = deep_lift_shap(separate, X, references=references,
		device=device, random_state=0)

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32

	# The two models are the same function, differing only in whether the
	# module is one instance called more than once or one instance per call.
	assert_array_almost_equal(X_attr, X_attr_, 5)
	assert_array_almost_equal(X_attr[:2, :, :4], expected, 4)


@pytest.mark.parametrize("rule", ["layernorm", "rmsnorm", "softmax", "glu",
	"bilinear"])
def test_deep_lift_shap_shared_rules(X, device, rule):
	torch.manual_seed(0)
	shared = SharedRuleSeq(rule=rule, share=True)
	separate = SharedRuleSeq(rule=rule, share=False)
	separate.load_state_dict(shared.state_dict())

	X = X[:4, :, :15]

	# `target` picks one output position, since these models keep the length
	# axis rather than reducing to a scalar.
	X_attr = deep_lift_shap(shared, X, target=6, n_shuffles=3, device=device,
		random_state=0)
	X_attr_ = deep_lift_shap(separate, X, target=6, n_shuffles=3,
		device=device, random_state=0)

	assert_array_almost_equal(X_attr, X_attr_, 5)


def test_deep_lift_shap_shared_integrated_gradients_op(X, device):
	torch.manual_seed(0)
	shared = SharedRuleSeq(rule="layernorm", share=True)
	separate = SharedRuleSeq(rule="layernorm", share=False)
	separate.load_state_dict(shared.state_dict())

	X = X[:4, :, :15]

	# The local-IG rule re-runs the shared module inside its backward hook, and
	# that pass must not count as another call of the module.
	ops = {torch.nn.LayerNorm: integrated_gradients_op(K=4, name="layernorm")}
	X_attr = deep_lift_shap(shared, X, target=6, n_shuffles=3, device=device,
		random_state=0, additional_nonlinear_ops=ops)
	X_attr_ = deep_lift_shap(separate, X, target=6, n_shuffles=3,
		device=device, random_state=0, additional_nonlinear_ops=ops)

	assert_array_almost_equal(X_attr, X_attr_, 5)


def test_deep_lift_shap_shared_batch_size(X, references):
	torch.manual_seed(0)
	model = SharedActivation()

	X_attr0 = deep_lift_shap(model, X[:4], references=references[:4],
		batch_size=1, device='cpu', random_state=0)
	X_attr1 = deep_lift_shap(model, X[:4], references=references[:4],
		batch_size=10000, device='cpu', random_state=0)

	assert_array_almost_equal(X_attr0, X_attr1, 5)


###


# One model per rule, then two that chain several of them together.
AUTOCAST_MODELS = {
	"nonlinear": ConvAvgDense,
	"maxpool": ConvPoolDense,
	"layernorm": ConvLayerNorm,
	"rmsnorm": ConvRMSNorm,
	"softmax": ConvSoftmax,
	"bilinear": ConvBilinear,
	"attention": MultiHeadAttention,
	"attention_pool": lambda: ConvAttentionPool(pool_size=3),
	"transformer": lambda: TransformerBlock(seq_len=100, n_outputs=1,
		n_blocks=2),
}


@pytest.mark.parametrize("rule", AUTOCAST_MODELS)
def test_deep_lift_shap_autocast_bfloat16(X, references, device, rule):
	torch.manual_seed(0)
	model = AUTOCAST_MODELS[rule]()

	# torch raises `hook 'hook' has changed the type of value` when a backward
	# hook returns a dtype other than the one it was handed, and a rule given
	# half-precision activations may compute in float32.
	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, dtype=torch.bfloat16, random_state=0,
		warning_threshold=1e9)

	assert X_attr.shape == X[:4].shape
	assert X_attr.dtype == torch.bfloat16


@pytest.mark.parametrize("rule", AUTOCAST_MODELS)
def test_deep_lift_shap_autocast_float16(X, references, cuda_device, rule):
	torch.manual_seed(0)
	model = AUTOCAST_MODELS[rule]()

	# fp16 autocast is CUDA-only, so this cannot use the `device` fixture.
	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=cuda_device, dtype=torch.float16, random_state=0,
		warning_threshold=1e9)

	assert X_attr.shape == X[:4].shape
	assert X_attr.dtype == torch.float16


# Each tolerance is a small multiple of the largest difference measured
# between the bf16 and fp32 attributions.
AUTOCAST_ATOL = {
	"nonlinear": 3e-5,
	"maxpool": 2e-3,
	"layernorm": 1.5e-3,
	"rmsnorm": 7e-3,
	"softmax": 1e-3,
	"bilinear": 2e-4,
	"attention": 2e-3,
	"attention_pool": 5e-4,
	"transformer": 3e-3,
}


@pytest.mark.parametrize("rule", AUTOCAST_MODELS)
def test_deep_lift_shap_autocast_matches_full_precision(X, references, device,
	rule):
	torch.manual_seed(0)
	model = AUTOCAST_MODELS[rule]()

	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, random_state=0)
	X_attr_ = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, dtype=torch.bfloat16, random_state=0,
		warning_threshold=1e9)

	# Casting the multipliers back must not change which attributions come
	# out, only their precision.
	assert_allclose(X_attr_.float(), X_attr, rtol=0, atol=AUTOCAST_ATOL[rule])


def test_deep_lift_shap_autocast_additional_nonlinear_ops(X, references,
	device):
	torch.manual_seed(0)
	model = ConvLayerNorm()

	# A rule supplied by the caller has to hold the same dtype contract, and
	# the local-IG rule computes in whatever dtype its quadrature lands in.
	X_attr = deep_lift_shap(model, X[:4], references=references[:4],
		device=device, dtype=torch.bfloat16, random_state=0,
		warning_threshold=1e9, additional_nonlinear_ops={
			torch.nn.LayerNorm: integrated_gradients_op(K=4,
				name="layernorm")})

	assert X_attr.dtype == torch.bfloat16


###
# A PackedSequence as X or as references gives the attributions of its
# one-hot encoding, and packed sequences in give packed references out.


@pytest.mark.parametrize("batch_size", [1, 3, 8, 40])
def test_deep_lift_shap_packed(X, batch_size, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_attr, refs = deep_lift_shap(model, X, n_shuffles=5, batch_size=batch_size,
		random_state=0, return_references=True, device=device)
	X_attr_packed, refs_packed = deep_lift_shap(model,
		PackedSequence.from_one_hot(X), n_shuffles=5, batch_size=batch_size,
		random_state=0, return_references=True, device=device)

	assert X_attr_packed.dtype == X_attr.dtype
	assert torch.equal(X_attr_packed, X_attr)
	assert refs_packed.shape == refs.shape
	assert_packed_equal(refs_packed, PackedSequence.from_one_hot(refs))


@pytest.mark.parametrize("hypothetical, raw_outputs", [(True, False),
	(False, True)])
def test_deep_lift_shap_packed_outputs(X, hypothetical, raw_outputs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	kwargs = dict(n_shuffles=3, random_state=0, hypothetical=hypothetical,
		raw_outputs=raw_outputs, device=device)

	X_attr = deep_lift_shap(model, X, **kwargs)
	X_attr_packed = deep_lift_shap(model, PackedSequence.from_one_hot(X),
		**kwargs)
	assert torch.equal(X_attr_packed, X_attr)


def test_deep_lift_shap_packed_references(X, references, device):
	# Runs of unknown characters in references that land in different
	# batches, one of them running to the end of the sequence.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	references = references.clone()
	references[0, 4, :, 50:53] = 0
	references[1, 2, :, 10:15] = 0
	references[14, 3, :, 95:] = 0
	refs_packed = PackedSequence.from_one_hot(references)

	X_attr = deep_lift_shap(model, X, references=references, device=device)
	X_attr_packed = deep_lift_shap(model, X, references=refs_packed,
		device=device)
	assert torch.equal(X_attr_packed, X_attr)

	X_attr_both, refs_back = deep_lift_shap(model,
		PackedSequence.from_one_hot(X), references=refs_packed,
		return_references=True, device=device)
	assert torch.equal(X_attr_both, X_attr)
	assert_packed_equal(refs_back, refs_packed)


def test_deep_lift_shap_packed_unseeded(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	numpy.random.seed(5)
	X_attr = deep_lift_shap(model, X, n_shuffles=3, device=device)
	numpy.random.seed(5)
	X_attr_packed = deep_lift_shap(model, PackedSequence.from_one_hot(X),
		n_shuffles=3, device=device)
	assert torch.equal(X_attr_packed, X_attr)


def test_deep_lift_shap_packed_fp64(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA().double()

	X_attr = deep_lift_shap(model, X.double(), n_shuffles=3, random_state=0,
		device=device)
	X_attr_packed = deep_lift_shap(model, PackedSequence.from_one_hot(X),
		n_shuffles=3, random_state=0, device=device)
	assert X_attr_packed.dtype == torch.float64
	assert torch.equal(X_attr_packed, X_attr)


def test_deep_lift_shap_packed_raises(X, references, device):
	model = SmallDeepSEA()
	X_N = X.clone()
	X_N[0, :, :3] = 0

	assert_raises(ValueError, deep_lift_shap, model,
		PackedSequence.from_one_hot(X_N), device=device)
	assert_raises(ValueError, deep_lift_shap, model,
		PackedSequence.from_one_hot(X), references=PackedSequence.from_one_hot(
		references[:3]), device=device)


def test_captum_deep_lift_shap_packed(X, references, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_attr, refs = _captum_deep_lift_shap(model, X[:4], references=references[:4],
		return_references=True, device=device)
	X_attr_packed, refs_packed = _captum_deep_lift_shap(model,
		PackedSequence.from_one_hot(X[:4]), references=PackedSequence.from_one_hot(
		references[:4]), return_references=True, device=device)

	assert torch.equal(X_attr_packed, X_attr)
	assert_packed_equal(refs_packed, PackedSequence.from_one_hot(refs))


@pytest.mark.parametrize("func", [deep_lift_shap, _captum_deep_lift_shap])
def test_deep_lift_shap_packedsoft_references(X, func, device):
	# References that are not one-hot cannot be packed, so with a packed X
	# they come back as a tensor, the one a one-hot X gives.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	kwargs = dict(references=soft_references, n_shuffles=3,
		return_references=True, random_state=0, device=device)

	X_attr, refs = func(model, X, **kwargs)
	X_attr_packed, refs_packed = func(model, PackedSequence.from_one_hot(X),
		**kwargs)

	assert torch.equal(X_attr_packed, X_attr)
	assert isinstance(refs_packed, torch.Tensor)
	assert refs_packed.dtype == refs.dtype
	assert torch.equal(refs_packed, refs)


@pytest.mark.parametrize("func", [deep_lift_shap, _captum_deep_lift_shap])
def test_deep_lift_shap_packed_mixed_references(X, func, device):
	# When a later batch of references cannot be packed, the earlier ones are
	# decoded and all of them come back as the tensor a one-hot X gives.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	kwargs = dict(n_shuffles=3, return_references=True, random_state=0,
		device=device)

	# deep_lift_shap calls the callable once per pair, so the first batch of
	# 4 pairs is one-hot; its captum path calls it once per example.
	n_one_hot = 1
	if func is deep_lift_shap:
		kwargs["batch_size"], n_one_hot = 4, 4

	X_attr, refs = func(model, X, references=MixedReferences(shuffle, n_one_hot),
		**kwargs)
	X_attr_packed, refs_packed = func(model, PackedSequence.from_one_hot(X),
		references=MixedReferences(shuffle, n_one_hot), **kwargs)

	assert torch.equal(X_attr_packed, X_attr)
	assert isinstance(refs_packed, torch.Tensor)
	assert refs_packed.dtype == refs.dtype
	assert torch.equal(refs_packed, refs)


##


class _Scaled(torch.nn.Module):
	def __init__(self, model, scale):
		super().__init__()
		self.model = model
		self.scale = scale

	def forward(self, X):
		return self.model(X) * self.scale


def test_deep_lift_shap_relative_convergence_warning():
	# Outputs scaled to 1e-4 keep every delta under the absolute threshold,
	# so only the relative check can report the unhooked functional softmax
	# and product in the shipped form of ConvAttentionPool.
	X = random_one_hot((8, 4, 100), random_state=0).type(torch.float32)
	torch.manual_seed(0)
	model = _Scaled(ConvAttentionPool(hookable=False), 1e-4)

	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		deep_lift_shap(model, X, device='cpu', random_state=0, n_shuffles=3,
			warning_threshold=1e-3)

	messages = [str(c.message) for c in caught
		if issubclass(c.category, RuntimeWarning)]
	assert len(messages) > 0
	assert all(m.startswith("Convergence deltas are") for m in messages)

	torch.manual_seed(0)
	model = _Scaled(ConvAttentionPool(hookable=True), 1e-4)
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		deep_lift_shap(model, X, device='cpu', random_state=0, n_shuffles=3,
			warning_threshold=1e-3)

	assert not any(issubclass(c.category, RuntimeWarning) for c in caught)


@pytest.mark.parametrize("activation", [torch.nn.Hardswish(),
	torch.nn.Softsign(), torch.nn.Hardtanh(-0.3, 0.4),
	torch.nn.Threshold(0.1, -0.2), torch.nn.Hardshrink(0.2),
	torch.nn.Tanhshrink(), torch.nn.Hardsigmoid()],
	ids=lambda activation: type(activation).__name__)
def test_deep_lift_shap_elementwise_rules(X, references, activation, device):
	"""The attributions for each elementwise activation sum to the difference
	in output between the sequence and its references."""

	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 5), activation,
		torch.nn.Flatten(), torch.nn.LazyLinear(1))
	model(X[:1].float())

	# Scaled so that the inputs reach every piece of each activation.
	with torch.no_grad():
		model[0].weight.mul_(5)

	X_attr = deep_lift_shap(model, X, references=references, device=device,
		warning_threshold=1e-3)

	with torch.no_grad():
		model.cpu()
		y = model(X.float())[:, 0]
		y_ref = torch.stack([model(r.float())[:, 0].mean()
			for r in references])

	assert (y - y_ref).abs().max() > 1e-3
	assert_array_almost_equal(X_attr.sum(dim=(1, 2)).cpu(), y - y_ref, 4)


def test_deep_lift_shap_subclass_matches_parent(X, references, device):
	"""A subclass takes the rule of its closest registered parent, and a rule
	registered for the subclass itself comes first."""

	class Clipped(torch.nn.ReLU6):
		pass

	class ClippedAgain(Clipped):
		pass

	def _build(activation):
		torch.manual_seed(0)
		model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 5), activation,
			torch.nn.Flatten(), torch.nn.LazyLinear(1))
		model(X[:1].float())
		return model

	kwargs = dict(references=references, device=device)
	expected = deep_lift_shap(_build(torch.nn.ReLU6()), X, **kwargs)
	assert torch.equal(deep_lift_shap(_build(ClippedAgain()), X, **kwargs),
		expected)

	calls = []
	def _rule(module, grad_input, grad_output):
		calls.append(type(module))
		return _nonlinear(module, grad_input, grad_output)

	X_attr = deep_lift_shap(_build(ClippedAgain()), X,
		additional_nonlinear_ops={Clipped: _rule}, **kwargs)
	assert torch.equal(X_attr, expected)
	assert set(calls) == {ClippedAgain}
