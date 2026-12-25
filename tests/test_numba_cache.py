# test_numba_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import glob
import importlib
import os
import pickle
import pkgutil
import subprocess
import sys

import numba
import pytest

import tangermeme

from numba.core.caching import FunctionCache
from numba.core.typing.templates import Signature


pytestmark = pytest.mark.skipif(bool(numba.config.DISABLE_JIT),
	reason="no kernels are compiled with NUMBA_DISABLE_JIT=1")


# Calls the kernel that stores float32 values in an integer dtype, for the
# dtypes given.
CAST = '''
import sys
import numpy
from tangermeme.io import _cast_rows

for name in sys.argv[1:]:
	dtype = numpy.dtype(name).type
	info = numpy.iinfo(dtype)
	X = numpy.array([[1, 2.5, 1e6]], dtype=numpy.float32)
	out = numpy.zeros((1, 3), dtype=dtype)
	counts = _cast_rows(X, out, numpy.float32(info.min), numpy.float32(info.max),
		dtype(info.min), dtype(info.max), 0, 1)
	print(name, out[0].tolist(), counts)
'''


def _cast(cache_dir, *dtypes):
	# In a new process, since one that compiled a kernel does not load it.
	return subprocess.run([sys.executable, '-c', CAST, *dtypes],
		env=dict(os.environ, NUMBA_CACHE_DIR=str(cache_dir),
			CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=600)


def _read_index(cache_dir):
	# The path of the kernel's cache index, numba's version, the stamp of the
	# source file, and the data file each signature is filed under.
	index, = glob.glob(str(cache_dir / '**' / 'io._cast_rows-*.nbi'),
		recursive=True)
	with open(index, 'rb') as f:
		version = pickle.load(f)
		stamp, overloads = pickle.loads(f.read())
	return index, version, stamp, overloads


def _held(index, name):
	# The argument types of the code in a data file beside the index.
	with open(os.path.join(os.path.dirname(index), name), 'rb') as f:
		held, = [x for x in pickle.load(f) if isinstance(x, Signature)]
	return tuple(held.args)


def test_every_cached_kernel_checks_what_it_loads():
	kernels = []
	for info in pkgutil.walk_packages(tangermeme.__path__, 'tangermeme.'):
		module = importlib.import_module(info.name)
		kernels += [value for value in vars(module).values() if
			isinstance(value, numba.core.dispatcher.Dispatcher) and
			value.__module__ == module.__name__]

	assert len(kernels) > 30
	for kernel in kernels:
		assert isinstance(kernel._cache, FunctionCache), kernel.__name__
		assert type(kernel._cache) is not FunctionCache, kernel.__name__


def test_entry_filed_under_another_signature_is_compiled_again(tmp_path):
	# Two processes that save at once can leave each signature filed with the
	# other's code, which swapping the two data files in the index gives.
	expected = _cast(tmp_path, 'uint8', 'int16')
	assert expected.returncode == 0, expected.stderr
	assert 'uint8 [1, 2, 255]' in expected.stdout

	index, version, stamp, overloads = _read_index(tmp_path)
	(key0, name0), (key1, name1) = overloads.items()
	with open(index, 'wb') as f:
		pickle.dump(version, f, protocol=-1)
		f.write(pickle.dumps((stamp, {key0: name1, key1: name0}), protocol=-1))
	assert _held(index, name1) != tuple(key0[0])

	result = _cast(tmp_path, 'uint8', 'int16')
	assert result.returncode == 0, result.stderr
	assert result.stdout == expected.stdout

	index, _, _, overloads = _read_index(tmp_path)
	assert len(overloads) == 2
	for key, name in overloads.items():
		assert _held(index, name) == tuple(key[0])
