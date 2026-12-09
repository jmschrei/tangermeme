# _threads.py
# Helper shared by the tests that check a parallel numba kernel leaves
# torch's CPU thread count alone.

import os
import subprocess
import sys

import pytest

import tangermeme


def torch_threads_after(code):
	"""Run `code` in a new process under numba's OpenMP threading layer and
	return torch's thread count afterwards, which starts at one.

	Numba's OpenMP pool launches once per process and, when it does, sets the
	thread count of the libgomp it shares with torch to NUMBA_NUM_THREADS. The
	pool is fixed at four threads so the test does not depend on the host, and
	torch's count is read before `code` runs, which initializes torch's own
	OpenMP state first, as any torch work does in practice. The test is
	skipped where numba cannot load the OpenMP layer.
	"""

	code = ("import numba, torch\n"
		"torch.set_num_threads(1)\n"
		"assert torch.get_num_threads() == 1\n"
		+ code +
		"\ntry:\n"
		"\tlayer = numba.threading_layer()\n"
		"except ValueError:\n"
		"\tlayer = None\n"
		"print(layer, torch.get_num_threads())\n")

	root = os.path.dirname(os.path.dirname(tangermeme.__file__))
	env = dict(os.environ, NUMBA_THREADING_LAYER="omp", NUMBA_NUM_THREADS="4",
		PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
	result = subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
		capture_output=True, text=True)

	if "No threading layer could be loaded" in result.stderr:
		pytest.skip("numba's OpenMP threading layer is not available")

	assert result.returncode == 0, result.stderr[-2000:]
	layer, n_threads = result.stdout.strip().splitlines()[-1].split()
	assert layer == "omp"
	return int(n_threads)
