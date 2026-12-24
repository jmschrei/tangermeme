.. currentmodule:: tangermeme


===============
Release History
===============


Unreleased
==========

io
--

	- ``extract_loci`` passes ``absent='zero'`` when it reads bigWigs, so a locus on a chromosome a bigWig lacks is still zero with a ``TangermemeWarning`` on a figwig where such a read raises. It needs a figwig whose bigWig reads take ``absent``, which 0.3.2 does not.

	- ``extract_loci`` takes ``signal_dtype`` and ``in_signal_dtype``, the dtypes the signals and in_signals are returned in. Read counts held as ``numpy.uint16`` take half the memory of float32, exactly up to 65,535. bigWigs, and a figwig file whose tracks float32 holds exactly, are read by figwig straight into the dtype; other signals are read a group of loci at a time, so the float32 values of every locus are not held at once. A value outside the dtype's range is capped to it and one inside that the dtype does not hold is rounded to the nearest value it holds, with a ``TangermemeWarning`` giving how many of each. ``min_counts`` and ``max_counts`` are measured on the values as read. The default, float32, returns the values as before.

	- ``extract_loci`` no longer accepts bigWigs opened with pybigtools, which were deprecated for removal in 1.9.0 and are removed now; a path or a ``figwig.BigWigReader`` gives the same values, read together on ``n_jobs`` threads. pybigtools is no longer a test dependency, and tangermeme is tested on Python 3.14 and 3.15.

	- ``extract_loci`` raises a ``ValueError`` naming the parameter when ``signals`` or ``in_signals`` is an empty list, which raised an ``UnboundLocalError``; pass None for no signals.

	- ``read_vcf`` treats only lines that start with ``#`` as comments. It cut a row at any ``#``, so a variant with the ID ``rs#3`` lost its REF and ALT, and an INFO field holding a ``#`` lost the rest of its text, without a warning. VCFs without genotypes, which have eight columns, are read, with FORMAT as NaN in every row, where they raised a ``ParserError``, and ``.vcf.bgz`` files are read as gzip. Other files give the same DataFrame as before.

	- ``read_vcf`` reads quote marks as ordinary characters. A field that began with one ran on to the next quote mark, so the rows between them were lost without a warning. An ID, REF or ALT such as ``NA`` or ``null`` is kept, where it was read as a missing value.

	- Added ``extract_variants``, which takes a VCF, or a DataFrame with its columns, and a genome and returns the window around each variant with the reference allele and with the alternate allele, along with a DataFrame of the allele each row holds. It handles substitutions, insertions, deletions, and replacements that share no first base, splits multi-allelic variants into one row for each alternate allele, and keeps the input's index. Alleles that cannot be used, such as those whose REF is not what the genome holds, are dropped with a ``TangermemeWarning`` that gives the number for each reason.

	- ``extract_loci`` reads long exclusion lists faster: a list of 1,000,000 regions took 7.1 seconds and takes 0.6.

match
-----

	- ``extract_matching_loci`` keeps loci whose fraction of unknown characters equals ``max_n_perc``, as it keeps background regions, so ``max_n_perc=0`` returns matches for loci without unknown characters rather than an empty DataFrame.

	- ``extract_matching_loci`` gives a ``TangermemeWarning`` with both numbers when there are fewer background regions than loci. It returned the shorter set without saying so.

	- ``extract_matching_loci`` takes any ``gc_bin_width``. A width such as 0.035 or 0.06 raised an ``IndexError`` when a window's GC content was near 1.

	- ``extract_matching_loci`` takes the loci and the FASTA as ``os.PathLike`` objects, and skips the track, browser and comment lines of a BED file, as ``extract_loci`` does.

	- ``extract_matching_loci`` counts G, C and N in one read of each window with the kernel ``extract_loci`` reads FASTA files with, and reads only the bases of a ``bigwig`` that it sums, a chunk of windows at a time. It read each locus twice through pyfaidx, and held the signal of a whole chromosome in float64. The loci returned are the same. Matching 5,000 loci on chr20 to chr22 of hg38 took 0.32 s where it took 5.5 s on one thread, and filtering chr1 with a bigWig peaked at 1.1 GB where it peaked at 5.4 GB.

variant_effect
--------------

	- Added ``align_alleles``, which puts per-position outputs for alternate alleles, such as profiles and attributions, on the positions of the reference. An insertion or deletion moves everything to its right, so comparing the outputs of the two alleles column by column shows differences far from the variant where the model predicts none.

	- ``substitution_effect`` raises its ``ValueError`` for duplicate substitutions when a negative index names the same position as another row, which gave the model a column with two bases.

	- ``substitution_effect`` applies a substitution with a negative ``example_idx`` to a ``PackedSequence``, as it does to a tensor, and raises an ``IndexError`` for one out of range. Both were ignored, so ``y_after`` equaled ``y_before``.

deep_lift_shap, pisa and saliency
---------------------------------

	- The docstring says that float32 convolutions run in TF32 on recent NVIDIA GPUs, what that does to attributions, and how to turn it off with ``torch.backends.cudnn.allow_tf32 = False``. It gave the difference between two GPU calls as 1e-8 to 1e-5, which does not cover calls with different values of ``batch_size``. On an H200, with 8 sequences and 20 references each, the largest error against float64 is 6e-4 to 5e-3 of the largest attribution with TF32 on, for the counts heads of BPNet and ChromBPNet and for Malinois, Beluga and Sei. Turning it off lowers the error to between 2e-7 and 8e-4 and takes 1.2x (BPNet) to 5.5x (Sei) as long.

	- ``pisa`` casts ``X``, ``references`` and ``args`` to the dtype of the model's parameters, as ``deep_lift_shap`` does. An int8 ``X`` or ``references`` raised ``only Tensors of floating point dtype can require gradients``, and float32 inputs to a float64 model raised a dtype mismatch.

	- ``pisa`` raises the relative convergence warning that ``deep_lift_shap`` raises, once per example, when the mean convergence delta exceeds 1% of the mean absolute output difference. Without it, an operation with no DeepLIFT rule went unreported in a model whose outputs are small.

	- ``deep_lift_shap`` and ``pisa`` can be called under ``torch.no_grad()``, where they raised an error.

	- ``pisa`` takes a model whose weights are all float64 buffers, where it raised a dtype mismatch.

	- ``pisa`` is faster when a model has few outputs. It ran one more backward pass per reference, only to free the graph, and ran ``batch_size`` copies of each example-reference pair even for a model with fewer outputs. On a small convolutional model with 200 bp inputs and the default ``batch_size``, a call takes 0.07x as long with 1 output and 0.16x with 8 on one CPU thread, and 0.76x and 0.86x on an H200. On a CUDA device the smaller batch can change an attribution within the kernels' rounding error.

	- ``deep_lift_shap`` and ``pisa`` attach their rule to a module that already carries a full backward hook of the user's own. The module was skipped and treated as linear, so the attributions through it did not sum to the change in output. torch does not allow a hook from the older ``register_backward_hook`` beside a full one, so a module with a rule and such a hook raises its ``RuntimeError``.

	- A model that keeps its own list in an attribute named ``handles`` keeps it. ``deep_lift_shap`` and ``pisa`` removed the hooks in that list and deleted the attribute.

	- ``deep_lift_shap``, ``pisa`` and ``saliency`` run on a CUDA device for a model with a ``torch.nn.LSTM``, ``torch.nn.GRU`` or ``torch.nn.RNN``, where they raised ``RuntimeError: cudnn RNN backward can only be called in training mode``. ``deep_lift_shap`` and ``pisa`` have no rule for these layers, so they treat them as linear and the attributions do not sum to the change in output.

	- ``deep_lift_shap`` and ``pisa`` have a rule for ``torch.nn.Hardtanh``, ``Hardsigmoid``, ``Hardswish``, ``Hardshrink``, ``Tanhshrink``, ``Softsign`` and ``Threshold``. They were treated as linear, with a convergence warning, so attributions for models that use them change.

	- ``deep_lift_shap`` and ``pisa`` give a subclass of a module that has a rule, such as a ``torch.nn.ReLU`` of the user's own, the rule of its closest parent. It raised a ``KeyError``.

saturation_mutagenesis
----------------------

	- The predictions for the original sequences are made ``batch_size`` at a time, as those for the edited ones are. They were always made 32 at a time, so lowering ``batch_size`` did not lower their memory.

	- The edited copies of a sequence are built a bounded number at a time, and each sequence is scored as soon as its predictions are made, unless ``raw_outputs=True``. The memory for the copies grew with the square of the length, and the predictions for every sequence were held until the end. The peak falls from 1.65 GB to 0.16 GB for one sequence of 12,000 bp, and from 1.71 GB to 0.65 GB for four of 2,114 bp with 5,000 model outputs. The values are identical.

dependency_map
--------------

	- The edited copies of a sequence, and their attributions, are made a bounded number at a time. The peak falls from 4.42 GB to 0.90 GB for one sequence of 6,000 bp.

ablate, marginalize and space
-----------------------------

	- ``ablate_annotations`` and ``marginalize_annotations`` with ``predict``, the default ``func``, predict the original sequences once rather than once per annotation, and on CUDA they put the sequences of several annotations in one batch. A model that is random in evaluation mode therefore gives annotations of one example the same ``y_befores``, and float32 outputs on CUDA can differ in the last digits. Any other ``func`` is called for each annotation as before, since it can draw random numbers, as ``deep_lift_shap`` does.

	- ``ablate_annotations``, ``marginalize_annotations`` and ``space`` keep the model on the device for the whole call when ``func`` is a tangermeme function. A model on the CPU was moved to the GPU and back for every inner call.

	- ``ablate_annotations`` takes ``args`` with a row for each example in ``X`` and gives each annotation the row of its example. It passed every row with a single example, which raised a ``ValueError`` when ``X`` had more than one.

	- ``ablate``, ``ablate_annotations``, ``marginalize_annotations`` and ``space`` take a ``func`` that returns an entry per model output inside each of its own outputs, such as ``saturation_mutagenesis`` with ``raw_outputs=True`` on a model with several outputs, which raised an ``AttributeError`` or a ``TypeError``.

design
------

	- ``screen`` with ``y=None`` returns the sequences with the largest model output. It measured each output's distance from 9,999,999 in float32, where outputs less than about 0.5 apart have the same loss, so on a model with outputs between 0 and 0.3 it kept a sequence near the first drawn. The designs it returns change. ``loss`` and ``tol`` are not used without a ``y``, so ``max_iter`` is what ends the screen.

	- ``screen`` keeps the first sequences drawn when losses tie, where it raised a ``RuntimeError``; returns every sequence drawn when ``max_iter`` ends it before ``n_best`` were, and waits for ``n_best`` before stopping on ``tol``, where both raised an ``IndexError``; takes a ``numpy.random.RandomState`` for more than one iteration, where it raised a ``TypeError``; and takes models whose output has more than two axes, where it raised a ``ValueError``.

	- An ``N`` in a motif keeps the base already at its position in ``greedy_substitution``, ``beam_substitution`` and ``greedy_marginalize``, as in ``ersatz.substitute``. The first two scored each placement with the ``N`` positions blanked out and then applied the motif with the original bases kept, so the placement chosen was often not the best one; ``greedy_marginalize`` erased the bases of earlier motifs under an ``N`` from the construct it returned. Designs from motifs that contain an ``N`` change.

	- ``greedy_marginalize`` encodes the motifs it has already chosen with ``alphabet``. From the second round on it encoded them as ACGT, so any other alphabet built on the wrong bases.

	- ``greedy_marginalize`` does not try positions where a motif would run past either end of the sequence, which raised a ``ValueError``.

	- ``greedy_substitution`` and ``beam_substitution`` take ``args``, tensors with a first dimension of 1 that are used for every candidate, where any ``args`` raised a ``ValueError``.

	- ``greedy_substitution`` and ``beam_substitution`` skip a motif that ``input_mask`` leaves no start for, where they raised a ``ValueError``.

	- ``beam_substitution`` keeps ``beam_size`` distinct sequences each round. A sequence reached by several edits, such as two edits made in either order or an edit that changes nothing, took several places in the beam before its copies were removed, so from the second round on the beam could hold half of ``beam_size`` or fewer, and ``n_best`` could return fewer sequences than asked for. Designs with ``beam_size`` above 1 can change.

	- ``greedy_marginalize`` keeps the model on the device between rounds and, on CUDA, puts the sequences of several candidates in one batch. Each candidate was a call to ``predict`` of its own, which moved a model on the CPU to the GPU and back. Outputs on the CPU are unchanged; on CUDA they can differ in the last digits.

	- The docstrings say that the model must return a single tensor. They promised support for models that return several, which raises an error.

	- ``screen`` no longer sets off torch's warning that the target and prediction have different shapes when ``y`` has one row for the whole batch. The sequences returned are the same.

seqlet
------

	- ``recursive_seqlets`` raises a ``ValueError`` unless ``1 <= min_seqlet_len <= max_seqlet_len`` and ``n_bins`` is at least 2. A negative ``min_seqlet_len`` or an ``n_bins`` of 0 crashed the Python process, and a ``min_seqlet_len`` of 0 or above ``max_seqlet_len`` returned no seqlets.

	- ``tfmodisco_seqlets`` no longer takes ``weak_threshold_for_counting_sign``, which had no effect: the threshold computed from it was never used. The seqlets are the same, and a call on 200 sequences of 2,114 bp is 1.3 times faster.

	- ``tfmodisco_seqlets`` calls the same seqlets whatever the order of the examples in ``X_attr``. Its threshold for each sign is the weakest window that passes ``target_fdr``, or the strongest window when none does, as in the TF-MoDISco procedure. It took the first passing window in the order of ``X_attr``, or the last window, so the threshold was too strict or too loose by an amount that depended on the order. Seqlets change on inputs where neither ``min_passing_frac`` nor ``max_passing_frac`` sets the threshold both before and after. Above 1,000,000 windows the thresholds are set on a random subsample, which still depends on the order.

	- ``tfmodisco_seqlets`` takes attributions that are all positive or all negative, where it raised a ``ValueError`` or a ``ZeroDivisionError``, and returns no seqlets for a constant input, where it raised a ``RuntimeError``.

	- ``recursive_seqlets`` raises a ``ValueError`` when ``X`` or ``X_control`` holds a NaN or infinite value. One such value in ``X`` made every p-value meaningless and returned an empty dataframe without a warning.

	- Both seqlet callers take tensors on a CUDA device, tensors that require a gradient, and float16 and bfloat16 tensors, which raised errors. Neither calls numpy functions on tensors, which gave a ``DeprecationWarning`` about ``__array_wrap__`` with numpy 2.

	- ``tfmodisco_seqlets`` takes float64 and integer attributions, which raised errors, and returns integer and float columns when it finds no seqlets, as it does when it finds some. They were object columns, which ``count_annotations`` cannot take.

	- ``recursive_seqlets`` keeps its compiled kernels on disk, as the other numba functions do, so the first call of every process after the first takes 0.02 s where it took 4.9 s. ``import tangermeme.seqlet`` takes 1.0 s where it took 1.3 s, as scikit-learn is imported by the first call of ``tfmodisco_seqlets``. The seqlets are the same.

	- ``tfmodisco_seqlets`` is 13 times faster on 100 sequences of 2,114 bp and 7 times faster on 1,000, at one CPU thread. The seqlets are the same.

	- ``tfmodisco_seqlets`` raises a ``ValueError`` when the sequences are shorter than ``window_size``, where it raised a ``RuntimeError`` from torch.

annotate
--------

	- ``annotate_seqlets`` returns tensors with no rows for an empty dataframe of seqlets, which ``recursive_seqlets`` returns when nothing passes, where it raised an ``IndexError``. It raises a ``ValueError`` when ``n_nearest`` is above the number of motifs, where numba raised a ``SystemError``, and for a seqlet that is empty or not entirely within ``X``: a negative ``example_idx`` was read from the end of ``X``, and a span past either end of the sequence was cut short or matched on no characters.

	- ``annotate_seqlets`` takes ``X`` on a CUDA device, where it raised a ``TypeError``.

	- The ``annotate_seqlets`` docstring says that no threshold is applied. It said that an index of -1 is returned for a seqlet without a significant match, which has not been the case: the closest motif is returned for every seqlet, with its p-value.

	- ``count_annotations`` raises a ``ValueError`` when a count does not fit in ``dtype``. Under the default, ``torch.uint8``, 300 annotations were returned as 44, which happens most easily with ``dim``. Counts that fit are unchanged. It also takes ``X`` on a CUDA device, and an ``X`` with no rows when ``shape`` is given, both of which raised a ``RuntimeError``.

	- ``pairwise_annotations`` with no annotations returns zeros when ``shape`` is given, as ``count_annotations`` does, and otherwise raises a ``ValueError`` that says so. It raised a ``RuntimeError`` from torch.

ersatz
------

	- ``insert`` takes every ``start`` from 0 to the length of the sequence. It raised a ``ValueError`` for the last positions, as many as the motif is long, as if the motif replaced characters. A motif given as a string is inserted into sequences on CUDA, which raised a ``RuntimeError``.

	- ``insert``, ``substitute``, ``multisubstitute``, ``marginalize``, ``space`` and the design functions raise a ``ValueError`` when a string motif goes into a ``PackedSequence`` whose alphabet is not ``alphabet``, as ``marginalize_annotations`` does when ``X`` and ``X0`` have different alphabets. They wrote other bases than the motif's. T and U are the same base, so motifs written with T still work on RNA, and designs from a packed RNA sequence keep its alphabet, where they were labeled ACGT.

	- ``local_dinucleotide_shuffle`` shuffles sequences over any four-character alphabet with the kernel for packed sequences, and returns the same shuffles. Four sequences of 20,000 bp, 20 shuffles each, took 29 ms where they took 125 ms on one thread.

kmers
-----

	- ``gapped_kmers`` works on sequences with fewer distinct gapped k-mers than ``max_gkmers``. It raised a ``SystemError``, or, when a sequence had exactly one, multiplied its value by ``max_gkmers``. Such a row now holds only the gapped k-mers the sequence has.

	- ``gapped_kmers`` takes scores that require a gradient, which raised a ``RuntimeError``, and no longer gives numpy 2's ``DeprecationWarning`` about ``__array_wrap__``.

	- ``kmers`` and ``gapped_kmers`` take sequences and scores on CUDA, which raised errors. ``kmers`` returns its counts on the device of ``X``.

	- ``kmers`` adds up character indices rather than running a convolution, with the same counts: 256 sequences of 2,114 bp took 1.9 ms at ``k=6`` where they took 11.9 ms on one thread. ``gapped_kmers`` keeps its compiled kernel in numba's cache, so only the first process that calls it spends the seconds the compilation takes.

plot
----

	- ``plot_logo`` and ``interactive_logo`` take ``start`` without ``end`` and ``end`` without ``start``. The logo was cut only when both were given, but the annotations were placed as if it had been, so ``plot_logo(X_attr, annotations=hits, start=50)`` drew the whole sequence with each label 50 positions to the left of its characters.

	- ``plot_pwm`` draws the characters of ``alphabet`` and measures information against a uniform background over them. It drew ``ACGT`` for any alphabet of four characters, and raised an ``IndexError`` for longer ones.

	- ``plot_categorical_scatter`` takes ``colors``, which raised an ``UnboundLocalError``.

	- ``plot_logo`` draws the figure once to place annotations, rather than once per label and once per bar, unless the figure has a layout engine such as ``constrained`` or ``tight``. With 10 annotations on 200 bp it is 10 times faster. The plots are the same.

	- ``plot_logo`` and ``interactive_logo`` draw an annotation that starts at the first position shown or ends at the last one. Both were left out without a warning, so a motif at position 0 was missing from the figure.

	- ``plot_logo`` takes annotations whose scores are integers, which raised a ``ValueError``.

Model state
-----------

	- Every function that puts a model in eval mode for the length of a call restores the training mode of each of its modules. Only the mode of the whole model was recorded, so a frozen submodule of a model being trained, such as a batch norm in eval mode, came back in training mode and further training updated its running statistics.

	- A model with buffers but no parameters is returned to the device it came from; it was left on ``device``.

Dependencies
------------

	- tangermeme requires torch 2.4, numba 0.60 and pyfaidx 0.7.2.2 or later. The bounds it declared, torch 2.0, numba 0.58 and pyfaidx 0.7.2.1, installed but did not work: ``deep_lift_shap`` raised an ``AttributeError`` for ``torch.nn.RMSNorm``, importing ``tangermeme.annotate`` raised a numba ``TypingError`` from memelite, and importing ``tangermeme.io`` needed ``pkg_resources``, which setuptools no longer ships. ``saturation_mutagenesis`` needs torch 2.5 for its fast path; on 2.4 it warns and computes every edited sequence in full.

Documentation
-------------

	- The README no longer opens with the workflow map.

	- The README's ``saliency`` and ``dependency_map`` examples run on the model that its walkthrough defines. They asked for target 267 of a model with two outputs.

	- Tutorials A3 to A5, B1 to B3, B5, B6 and C2 load their models with ``weights_only=False``, which torch 2.6 and later need. A4, B1, B2 and B3 are run again, and their text describes the seqlets the current functions call.

	- The ``pisa`` docstring describes its own ``batch_size``, the number of outputs explained at a time, and that of ``greedy_marginalize`` says that ``X`` is a set of backgrounds and ``y`` the change in the output.


Version 1.7.0
=============

io
--

	- ``extract_loci`` takes figwig files (``.fw``) in ``signals`` and ``in_signals``, as paths or as ``figwig.FigWigReader`` objects, with a channel per track; a reader opened with ``tracks=[...]`` gives only those tracks. ``target_idx`` indexes the channels of the returned signals, so with a figwig file it counts tracks.

	- tangermeme requires figwig 0.3.2 or later.

deep_lift_shap
--------------

	- ``deep_lift_shap`` and ``pisa`` have a rule for ``torch.nn.LogSoftmax``, which they treated as linear, so attributions through one did not sum to the change in output. Thanks @adamyhe!

	- The ``torch.nn.Softmax`` rule sums to the change in output when the largest logits of an example and its reference differ by more than about 88, and takes ``dim=None``, where it raised a ``TypeError``. Both softmax rules raise a ``ValueError`` when they normalize over the batch axis. Thanks @adamyhe!

annotate
--------

	- ``pairwise_annotations`` and ``pairwise_annotations_spacing`` count pairs in numba kernels instead of Python loops, 116x to 905x faster on 50,000 annotations across 10,000 examples, with unchanged outputs. Thanks @rpinho!

	- Both functions take uint8 and int8 ``X`` with an index at the dtype's maximum, where they raised an error or returned an empty matrix; ``pairwise_annotations_spacing`` no longer wraps uint8 distances, which hid overlapping spans and dropped pairs beyond 255; and ``pairwise_annotations(unique=True)`` takes ``X`` on a CUDA device, where it raised a ``TypeError``. Thanks @rpinho!

match
-----

	- ``extract_matching_loci`` with a ``bigwig`` and ``in_window`` equal to ``out_window`` filters on the signal in each window. It summed an empty slice, so the filter kept every window or dropped every window. Thanks @rpinho!

utils
-----

	- ``unchunk`` returns the whole sequence for a sequence that gave a single chunk with ``overlap`` above 0, where it dropped ``overlap`` positions. Thanks @rpinho!

	- Parallel numba kernels leave torch's CPU thread count as it was. Under numba's OpenMP threading layer, used where TBB is not installed, the first parallel call of a process set it to ``NUMBA_NUM_THREADS``, by default the CPU count. The calls were ``one_hot_encode``, ``dinucleotide_shuffle`` and ``extract_loci`` with ``n_jobs`` above 1 (``extract_loci`` by default), ``greedy_substitution``, ``beam_substitution``, ``gapped_kmers`` and ``annotate_seqlets`` (#137). Thanks @ramirc0!

Documentation
-------------

	- The ``dinucleotide_shuffle`` docstring says which sequences it draws from: those with the original's first character, dinucleotide counts and last transition out of each character, a subset of all dinucleotide shuffles (9 of 27 for ``ACCCACGATGATG``). The shuffles are unchanged (#27). Thanks @d-laub!

	- The README lists log-softmax among the operations ``deep_lift_shap`` has a rule for.


Version 1.6.0
=============

Packed sequences
----------------

	- ``tangermeme.utils.PackedSequence`` holds sequences over a four-character alphabet at two bits a position, sixteen times less than an int8 one-hot encoding, with unknown characters kept as runs. It is built with ``from_one_hot`` or ``from_codes``, keeps its bytes on the CPU, and decodes with ``to_one_hot`` or ``to_codes`` on any device. Indexing its batch axes returns a ``PackedSequence``, so part of a large set is decoded without the rest. ``save`` and ``load`` write and read a directory of ``.npy`` files, with ``mmap=True`` to memory-map the bytes. Soft encodings and PWMs cannot be packed.

	- Every function that takes one-hot sequences as ``X`` takes a ``PackedSequence`` and returns what it returns for the one-hot encoding. Functions that make sequences return them packed for a packed ``X``: ``ersatz``, the references of ``deep_lift_shap`` and ``pisa``, and the designs. The ``ersatz`` functions take ``return_packed``, and ``deep_lift_shap`` and ``pisa`` take packed ``references``. A ``func`` or ``shuffle_fn`` receives packed sequences only when it is a tangermeme function that takes them, also inside ``functools.partial``; a function you write receives their int8 one-hot encoding. A ``PackedSequence`` with more than one batch axis fails where the matching 4-D tensor fails.

	- ``extract_loci``, ``one_hot_encode`` and ``random_one_hot`` take ``return_packed`` and pack without building the whole one-hot encoding; ``extract_loci`` reads and packs a chunk of windows at a time. All three need an alphabet of four characters.

	- Packed inputs cut memory, and time where copying sequences took much of a call. On 10,000 windows of 2,114bp, ``marginalize`` peaked at 1.0 GB against 1.8 GB for an int8 one-hot ``X``, and twenty dinucleotide shuffles of each peaked at 1.4 GB returned packed against 8.7 GB returned one-hot. Calls on one-hot inputs are no slower than before.

saliency
--------

	- Adds ``tangermeme.saliency.saliency``, input-times-gradient attribution: the question ``deep_lift_shap`` and ``saturation_mutagenesis`` answer, for the cost of one backward pass, at the price of a linear approximation that saturates. It returns ``(-1, len(alphabet), length)`` attributions, takes ``hypothetical``, and satisfies the ``func=`` contract of ``ablate``, ``marginalize``, ``space`` and the ``variant_effect`` functions. Thanks @cyborgdnx!

	- ``saliency`` subtracts the mean gradient across the alphabet at each position, following Majdandzic et al. (Genome Biology 2023), which removes the component pointing off the one-hot simplex. On Beluga at 25 hg38 loci it raised the correlation with ``deep_lift_shap`` at 22 of 25 loci. Pass ``gradient_correction=False`` for the uncorrected values.

	- ``saliency`` reads one value per target from the model's output, as ``deep_lift_shap`` does: trailing axes of length 1 are dropped, and any other axis after the targets raises a ``ValueError``.

dependency_map
--------------

	- Adds ``tangermeme.dependency_map.dependency_map``, which substitutes every base at every position and records how far each substitution moves the attributions across the sequence. Off-diagonal structure is evidence of epistasis the model has learned: cooperative motif pairs appear as blocks. ``func=`` selects the attribution method, ``saliency`` by default, and ``start`` and ``end`` restrict the substituted positions. Dependency maps were introduced by Tomaz da Silva et al. (Nature Genetics 2025) for genomic language models; this adapts them to attributions, averages over the substitutions at a position rather than taking the largest, and puts the substituted position on the columns. Thanks @cyborgdnx!

	- Substitutions that re-apply the base already present are skipped, a quarter of the passes for DNA, and each position is averaged over the substitutions that changed it, so a position holding an ``N`` is on the same scale as the rest. The diagonal is the direct effect of a substitution on its own attribution and is not comparable to the rest of the map; mask it before plotting.

	- The model is moved to ``device`` once per call and restored afterward. The map is float64 when ``func`` returns float64 and float32 otherwise. An attribution function that draws random references, as ``deep_lift_shap`` does by default, draws new ones for every substituted copy, so the docstring, the skill and Tutorial B8 hold them fixed with a wrapper.

ablate
------

	- ``ablate_annotations`` on a model with several outputs returns one tensor per output. It built its list over the annotations instead, so one annotation on a two-output model returned only the first output, and more annotations than outputs raised ``IndexError``.

annotate
--------

	- ``annotate_seqlets`` runs TOMTOM on 4 threads by default, capped by numba's ``NUMBA_NUM_THREADS``, where it used every core. Pass ``n_jobs=-1`` for every core. The annotations do not depend on it.

deep_lift_shap
--------------

	- ``deep_lift_shap`` drops trailing output axes of length 1, so a model returning ``(batch_size, n_targets, 1)``, such as one ending in ``AdaptiveAvgPool1d(1)``, gets correct convergence deltas. The trailing axis broadcast the deltas into a ``(batch_size, batch_size)`` matrix and raised spurious "Convergence deltas too high" warnings; the attributions were not affected. Any other axis after the targets, such as a profile's length axis, raises a ``ValueError`` saying to wrap the model. Thanks @avantikalal!

	- ``deep_lift_shap`` also warns when the mean convergence delta of a batch exceeds 1% of the mean absolute output difference, since the absolute ``warning_threshold`` let a model with small outputs be 30% wrong in silence. The ``random_state`` docstring says that the seed fixes the references, reference ``k`` drawn with ``random_state + k``, but not the GPU kernels.

	- The softmax rule of ``deep_lift_shap`` and ``pisa`` computes in float32 when the activations are half precision. Under bf16, on a softmax model, its attributions differed from float32 by up to 0.03; they now differ by at most 2.7e-4.

	- With a ``random_state`` and the default references, ``deep_lift_shap`` draws each batch's references in one call to ``dinucleotide_shuffle``, with the same seeds as before, so the references and attributions are unchanged. On 16 sequences of 2,114bp a call took 27 ms against 117 ms. Prompted by jmschrei/cherimoya#103. Thanks @emattei!

	- The arithmetic of the rescale and normalization rules moves into private functions, ``_rescale``, ``_layer_normalization_stats``, ``_layer_normalization_terms`` and ``_layer_normalization_grad``, that take broadcasting tensors, so code computing DeepLIFT multipliers without hooks can apply the same rules. The gradients are bit-identical.

ersatz
------

	- ``dinucleotide_shuffle`` accepts unknown characters, encoded as all-zero columns, with ``allow_N=True``. Each is shuffled as a fifth character, so every shuffle keeps the number of unknown characters and the count of every dinucleotide, and an assembly gap stays one run. The default, ``allow_N=False``, still rejects them. Thanks @Al-Murphy!

	- ``dinucleotide_shuffle`` shuffles a whole batch in one numba call that releases the GIL, with bit-identical shuffles; one shuffle of each of 64 sequences of 2,114bp took 2.9 ms against 17.1 ms. It takes ``n_jobs``, 1 by default, with the same shuffles for every value; the default stays at one thread because, under numba's OpenMP layer, a process that has run threads cannot fork workers afterwards. It takes one ``random_state`` per sequence, so that sequence ``i`` is shuffled as it would be alone. ``_dinucleotide_shuffle``, which gReLU imports, keeps its signature and output but now raises a ``ValueError`` on input that is not one-hot.

	- ``dinucleotide_shuffle`` on a region of one or two characters returns the region, its only shuffle, for one shuffle and raises the ``ValueError`` for identical shuffles for more. It raised a ``RuntimeError``.

	- ``randomize`` casts ``probs`` to float64 and renormalizes rows that sum to 1 within 1e-6. A Python list was cast to float32, after which numpy rejected rows such as hg38's base frequencies as not summing to 1.

io
--

	- ``extract_loci`` reads bigWigs with figwig, in one call on the new ``n_jobs`` threads, 4 by default, and reads the windows of a FASTA path from a memory map through its ``.fai``, encoding them with numba. On 167,750 loci with one bigWig, a call took 0.35 s where it took 7.8 s, with identical outputs, errors and warnings. A compressed FASTA, or a window holding bytes that pyfaidx changes, is read through pyfaidx as before. The FASTA changes come from #107. figwig is a new dependency and pybigtools no longer is.

	- A URL in ``signals`` or ``in_signals`` raises a ``ValueError`` saying to download the file, a bigWig figwig does not read, such as one with overlapping intervals, raises figwig's error, and a bigBed raises a ``ValueError`` that names it; pybigtools panicked on bigBed files with an exception that ``except Exception`` does not catch. bigWigs opened with ``pybigtools.open`` are deprecated: they are read one locus at a time with a ``FutureWarning`` until tangermeme 1.9.0.

	- The track, browser and ``#`` lines of a BED file are skipped. They raised a ``TypeError``, or left the coordinates as floats or the summits as NaN.

	- Window fixes: a locus whose odd window runs one base off the end of its chromosome is dropped, where it came back one base short and broke stacking; without ``signals``, ``out_window`` no longer drops loci near chromosome ends; and the mask from ``return_mask=True`` has one entry per locus when ``n_loci`` is set, where it was too short to index the loci with. ``exclusion_lists`` treats ends as exclusive, so ``chr7 100 200`` no longer removes loci in ``chr7 200 299``, and skips regions on chromosomes that are not in ``sequences`` rather than raising ``KeyError``.

	- Clearer errors: a ``ValueError`` names the chromosomes of loci missing from ``sequences``, where a bare ``KeyError`` was raised, and says why loci were removed when none remain. ``min_counts`` or ``max_counts`` without ``signals``, an out-of-range ``target_idx``, ``n_loci`` below 1, and a bare filename or dictionary as ``signals`` raise a ``ValueError``; the thresholds were ignored, and ``n_loci=0`` returned every locus.

	- ``extract_loci`` accepts ``os.PathLike`` paths, a ``pyfaidx.Fasta`` opened with ``as_raw=True``, and dictionaries with integer keys. Dictionary signals are zero-filled as bigWigs are, with a ``TangermemeWarning`` for a missing chromosome, where they raised or came back short. The returned sequences are C-contiguous, and the return annotation is ``torch.Tensor | list[torch.Tensor]``.

	- ``one_hot_to_fasta`` writes an all-zero column as N and takes numpy arrays. It raised ``ValueError`` on the first and ``TypeError`` on the second.

match
-----

	- ``extract_matching_loci`` with a ``bigwig`` returns loci again. It asked pybigtools 0.2.5 for a summary it does not have, so every signal was NaN and no loci were returned. The bigWig is now read with figwig and summed in float64, and chromosomes that the bigWig lacks, or whose length differs from the FASTA's, no longer raise.

pisa
----

	- ``pisa`` reads ``n_outputs`` from axis 1 of the model's output, the axis it indexes, rather than the last. A model returning ``(batch_size, n_outputs, 1)`` was attributed for its first output only, with no error. Trailing axes of length 1 are dropped, as in ``deep_lift_shap``, and any other axis after the outputs raises a ``ValueError``; the Notes no longer claim that profile models are supported. Thanks @avantikalal!

	- ``pisa`` passes each of ``args`` with a batch axis matching the sequences. It dropped the batch axis and doubled the feature axis, so a model that added an argument of shape ``(n, d)`` to its output raised a ``RuntimeError`` for ``d > 1``, and an argument of shape ``(n,)`` always raised one.

predict
-------

	- ``predict`` and ``saliency`` move an integer batch, such as an int8 one-hot encoding, to the device before casting it to a wider float type, copying a quarter of the bytes. The outputs are bit-identical. On an H200 GPU, ``predict`` on 10,000 windows took 0.257 s against 0.284 s.

product
-------

	- ``apply_pairwise`` requires ``args``, as ``apply_product`` does. Its default of ``None`` raised ``TypeError`` on every call.

saturation_mutagenesis
----------------------

	- ``saturation_mutagenesis`` computes the edited predictions with fastISM (Nair et al., Bioinformatics 2022) through the new ``fast`` keyword, ``True`` by default. The model is captured with ``torch.export``, and for each edit the convolutions, pooling and elementwise operations are computed only over the positions the edit can change; other operations, such as dense layers or attention, run at full length on the cached activations. On a GPU, ISM of 16 sequences through a ChromBPNet count head took 13.4 s against 31.1 s, and on the CPU, 10 Beluga inputs took 8.4 s against 35.0 s. Results match ``fast=False`` up to floating-point rounding, and ``fast=False`` matches the previous version exactly.

	- A job that ``fast=False`` would finish in under thirty seconds skips the fast path. Otherwise the fast path is checked against ``fast=False`` on one batch of edits, and when the model cannot be captured, the two differ, or the fast path is slower, a ``TangermemeWarning`` gives the reason and the call continues with ``fast=False``. On a GPU the fast path gains more from a larger ``batch_size``. Pass ``fast=False`` to skip the attempt.

seqlet
------

	- ``recursive_seqlets`` gives each span the p-value its docstring describes, the probability of a sum of bins at least as large under the null, and reports the span's own p-value rather than the largest over its prefixes. It binned the span's continuous sum and looked it up in a table of P(S > i) + P(S = 0), so where most positions sat at the minimum nothing was called, and a run at the minimum could get a p-value of 0.

	- Edge cases: seqlets can end at the last position of a sequence, where the last ``min_seqlet_len`` positions were excluded; ``min_seqlet_len=1`` calls a position only when it is significant on its own, where it called nearly every position; a constant input or a sequence shorter than ``min_seqlet_len`` returns an empty frame, where it raised or wrote out of bounds; and a ``threshold`` that is NaN or above 1 raises a ``ValueError``, where it looped forever. On real attributions, 89% to 94% of the seqlets called are the same spans as before.

	- ``recursive_seqlets`` can choose its threshold from control attributions, such as those of dinucleotide shuffles. Given ``X_control``, it estimates the false discovery rate at 117 thresholds from the seqlets called on the control and calls seqlets at the largest threshold whose estimate is at or below ``target_fdr``, 0.1 by default; ``return_fdr=True`` also returns the estimates. A p-value threshold has no stated error rate: on attributions from seven models, 31% to 82% of the seqlets called at ``threshold=0.01`` were no more frequent than on shuffled copies. When no threshold reaches the target, a ``TangermemeWarning`` is given and the empty frame has the dtypes of a full one.

	- The docstring says that the p-values rank spans rather than give error rates, and that negative seqlets come from the negated attributions; running on absolute values, as it suggested, pools both tails, so weaker negative seqlets are never significant.

	- ``recursive_seqlets`` is faster, with bitwise-identical output. On 1,000 peaks of 2,114bp, a call took 0.015 s against 0.43 s without a control and 0.10 s against 18.2 s with one. Compiling the numba kernels, once per environment, takes 7.0 s against 2.8 s.

utils
-----

	- ``one_hot_encode`` is faster, most of all for four ASCII characters such as the default: a 2,114bp window took 2.45 µs against 6.66 µs, and chr1 0.12 s against 0.38 s, with identical outputs and errors. A sequence of mostly unknown characters now uses more memory, since every row is written. It takes ``n_jobs``, which helped only from about 8Mbp.

	- ``one_hot_encode`` raises a ``ValueError`` for a non-ASCII character in ``alphabet`` or ``ignore``. Each byte of such a character was treated as a character of its own, which shifted the encoding and could write out of bounds and abort Python. Its docstring no longer says that a list sequence is accepted (#111). It accepts a tuple ``alphabet``, which raised a ``TypeError``.

	- The one-hot check of ``validate_input`` and the functions that take sequences compares values with 0 and 1 rather than sorting all of ``X`` with ``torch.unique``. It took 0.023 s against 0.20 s on 1,024 sequences, and peak memory on 10,000 fell from 1.6 GB to 0.2 GB. Which inputs pass is unchanged.

	- ``reverse_complement`` raises a ``ValueError`` on a batched tensor, which it permuted along the batch axis and returned in the wrong shape. ``characters`` takes a numpy array, on which it raised ``TypeError``.

variant_effect
--------------

	- ``deletion_effect`` no longer drops a deletion that sits next to the trimmed flank. It raised a ``RuntimeError`` when that left examples of different lengths, and otherwise silently did not apply the deletion.

	- ``insertion_effect`` and ``deletion_effect`` build their edited sequences with a numba kernel and one ``torch.gather``, so each costs about its two forward passes: ten insertions per example on 1,000 examples took 2-3 ms to build against 1.2 s. The outputs are unchanged, and ``insertion_effect`` accepts ``X`` on a GPU. Several insertions at one position are placed in reverse of the order given, and the docstring now gives this as the encoding of a multi-base insertion, where it said to use adjacent positions, which interleaves the inserted characters with the sequence.

plot
----

	- ``plot_logo`` applies a ``(lower, upper)`` ``ylim`` with or without annotations; it read ``ylim`` only with annotations, as one number. It draws characters other than A, C, G and T in gray under the default coloring, where they raised ``KeyError``.

marginalize
-----------

	- ``marginalize_annotations`` on a model with several outputs returns one tensor per output, fixed as in ``ablate_annotations``. The docstrings of ``marginalize``, ``marginalize_annotations`` and ``space`` no longer mention an ``args`` parameter; model inputs reach ``func`` through ``kwargs``.

Documentation
-------------

	- A new how-to, How To: Hold Sequences Packed, shows how to make, use, save and load packed sequences.

	- The README is rewritten. It links the paper in Nature Methods with its citation, opens with a workflow map of every public function, compares speed with other packages, and walks through one example model, with new sections on ``extract_loci``, PISA, ``local_dinucleotide_shuffle``, the design methods and plotting. Its ``dinucleotide_shuffle`` example printed shuffles the call does not return, and its ``space`` example raised a ``ValueError``; both are fixed.

	- The ``alphabet`` parameters of the ``ersatz``, ``marginalize``, ``space`` and design functions say that a character of a string motif outside the alphabet raises a ``ValueError``, rather than being ignored, and no longer list a set.

	- Comments and docstrings in the library are trimmed to what the code does not already say, and several docstrings that were wrong are corrected: ``validate_input``, ``plot_pwm``, ``unchunk`` and ``tfmodisco_seqlets``.

Claude Code skill
-----------------

	- The skill is rewritten from eight challenge runs and a no-skill quiz, keeping what fresh agents got wrong: it is 58 KB where it was 110 KB, and the common attribution task loads about 3,000 tokens where it loaded 8,700. The audit of unhooked operations moves to ``references/deep_lift_shap-unhooked-ops.md`` and ``scripts/audit_deeplift.py``, which also checks summation-to-delta relative to the output scale. New references cover ``pisa``, the ``ersatz`` primitives and ``dependency_map``.

	- New lessons from the runs include: GPU attributions repeat only to about 1e-6 unless cuDNN is deterministic; ``deep_lift_shap`` memory follows ``batch_size`` times the activation graph; ``recursive_seqlets`` with ``X_control`` can return an empty frame; ``count_annotations`` wraps at 256; and ``reverse_complement`` returned the wrong shape on a batch. Corrected: ``deep_lift_shap`` has no ``start`` or ``end`` to pass through ``additional_func_kwargs``, and ``model(X)`` must return ``(batch, n_outputs)``, not ``(batch, channels, length)``.

	- The references follow this release's library changes: ``PackedSequence``, ``fast=True`` in ISM, ``extract_loci``'s figwig reader, ``n_jobs`` and errors, ``dinucleotide_shuffle``'s ``allow_N``, per-sequence seeds and ``n_jobs``, the output shapes ``deep_lift_shap`` and ``pisa`` accept, and choosing a seqlet threshold with ``X_control``.

	- If you installed the skill with ``tangermeme-install-skills``, re-run it with ``--force`` to pick up the corrections.

Testing
-------

	- Tests that could not fail, or never ran, are fixed, each shown to fail with the property it guards broken; tests that another test fully covers are removed and near-duplicates parametrized, losing 256 test functions and 2,935 lines; and tests that checked only shapes now check values against independent references. Comments in the tests are trimmed as in the library.


Version 1.5.0
=============

Claude Code skill
-----------------

	- Replaces every cross-reference between skill files with a backticked path, ``references/design.md``, in place of a Markdown link. Nothing that reads a skill renders Markdown, so ``[references/design.md](references/design.md)`` spent twice the characters to show the agent the same path twice; the eighty-eight links in the skill are now single backticked paths. The bare mentions that named a file without its directory, such as ``model-wrapping.md``, are now complete paths, which previously left the reader to work out that the file sits under ``references/``.

	- The ``deep_lift_shap`` reference no longer tells the reader to rewrite a model that reuses a module, and no longer carries the helper that found them. Reused modules are attributed correctly now, so that advice would have had an agent restructure a model to work around something that is fixed.

	- The ``deep_lift_shap`` reference gains attention pooling as a worked example, the layer Enformer pools with. ``enformer_pytorch``'s version writes both its softmax and its window product as function calls, so the layer carries two unhooked non-linearities rather than one, and swapping only the softmax for ``torch.nn.Softmax`` leaves the convergence delta where it was. Both routes out are written down: a rewrite that leaves the parameter set untouched, so a trained checkpoint loads straight into it, and registering the layer as shipped with ``integrated_gradients_op``, which asks only that the module take one tensor. The op has to be registered for the pooling layer rather than for a block that also contains a ReLU, whose kink slows the quadrature enough that ``K=8`` still warns. The audit table gains a row for the model, along with the note that the ``masked_fill`` of a padding mask it reports is a false positive.

	- If you installed the skill with ``tangermeme-install-skills``, re-run it with ``--force`` to pick up the corrections.

deep_lift_shap
--------------

	- The max-pool rule gives the same multiplier to the observed and the reference half of the batch even where the input does not change between them. The rescale ratio has no meaning at those positions, so the rule substituted ``grad_input`` instead; that is the ordinary gradient, which differs between the two halves, and a max-pool further up the model reads both halves and so stopped summing to delta. Any model with two or more pooling layers was affected, whatever the window sizes, which is why removing the pooling appeared to fix it. The symptom is a convergence delta that survives both the CPU and 64-bit precision and does not respond to changing the epsilon in the rule -- at fp32 and fp64 only for the occasional example-reference pair, but on nearly every pair under ``dtype=torch.bfloat16`` or ``dtype=torch.float16``, where rounding makes an unchanged input common: ``SharedPool`` in fp16 went from ``5.5e-3`` to ``9.2e-5`` and ``ConvPoolDense`` from ``2.3e-3`` to ``1.5e-4``. Only an exact zero is guarded now, since the routed change at a position is bounded by the change in that position and the ratio therefore cannot diverge, and the substituted value is shared by both halves. Attributions, hypothetical attributions and raw multipliers are unchanged for every model in the test suite. Thanks @caenrigen!

	- The max-pool rule no longer raises ``ValueError: invalid output_size`` on a dilated pooling layer whose windows do not overlap. ``torch.nn.functional.max_unpool1d`` and its 2D counterpart take no dilation argument and size their output as though there were none, so the true length of the input falls outside the range they accept and the call dies inside the rule. The overlap fix below routes overlapping windows through a scatter-add that handles dilation correctly; a dilated pool now takes the same route whether or not its windows overlap. A dilated pool whose length happened to fall inside the accepted range was already attributed correctly, since both routines scatter the same values at the same indices, so no attribution changes.

	- The max-pool rule is correct when the pooling windows overlap, that is when ``kernel_size`` is larger than ``stride``. The rule routes the change in the pooled output back to whichever input position won each max, and did so with ``torch.nn.functional.max_unpool1d``, which assigns rather than accumulates. Overlapping windows can share a winner, and every write to a position but the last was then discarded, so the routed change no longer summed to the change in the output and summation-to-delta failed. The symptom is a convergence delta a sizable fraction of the model output, on every example rather than an occasional one, unchanged by running on the CPU or at 64-bit precision, and gone if the max-pools are removed. The contributions are now accumulated. Non-overlapping pooling, including the ``MaxPool1d(k)`` that takes its stride from its kernel size, is unaffected and attributes bit-identically to before; attributions taken with an earlier version through an overlapping max-pool are wrong and should be recomputed. Thanks @dbogdano!

	- ``deep_lift_shap`` and ``pisa`` now attribute a module that is called more than once in a forward pass correctly. The forward hooks cached one input and one output per module, so the second call overwrote what the first had stored and every call but the last was attributed against the wrong activations. Where the calls happened to see the same shape this was silent, and showed up only as a raised convergence delta; where they did not it raised a shape mismatch from inside a hook. The common ``self.relu`` reused across layers is enough to trigger it, as is a genuinely weight-shared layer, and ``tests/toy_models.py`` carried an affected model of its own in ``DilatedConv``. Each call's activations are now kept separately, and the call being unwound identifies itself on the way back rather than being inferred from the forward order, so models whose branches are siblings rather than nested are handled too. Attributions taken with an earlier version on a model that reuses a module are wrong and should be recomputed. Thanks @aduranu!

	- ``deep_lift_shap`` no longer raises ``RuntimeError: hook 'hook' has changed the type of value`` when ``dtype`` asks for half precision. torch rejects a backward hook that hands back a gradient in a different dtype than the one it was given, and a rule reading half-precision activations does not necessarily compute in half precision: the max-pool, layer-norm, RMS-norm, softmax and bilinear rules all returned float32 and crashed the call. Only the elementwise rule happened to match, which is why the failure went unnoticed -- the dtype tests vary the dtype of ``X`` rather than the ``dtype`` argument, and the models they use carry no other rule. The multipliers are now put back in the dtype of the gradients they replace, which covers rules supplied through ``additional_nonlinear_ops`` as well. Thanks @aduranu!

	- The two operands ``BilinearOp`` caches for its backward rule are kept per call for the same reason, so a bilinear op may be used more than once in a forward pass. It caches them in its own ``forward`` rather than through a hook, so it needed the change separately from the activations.

	- The cached activations are dropped at the start of each forward pass rather than as the backward pass reads them. ``pisa`` takes one backward pass per block of output positions over a single forward graph, so a cache consumed by the first pass would leave every later block attributed as though the module were linear, making the answer depend on ``batch_size``. Holding them for the pass instead bounds what a module keeps to the calls made in one forward pass.

	- ``deep_lift_shap`` and ``pisa`` no longer leak the activations they cache during attribution. The forward hooks stored a detached clone of each hooked module's input and output on the module itself, as ``module.input`` and ``module.output``, so that the non-linear rules could read both sides of the reference/example pair. ``_clear_hooks`` removed the hook handles but left those two tensors attached, and because they are as large as the activations themselves they stayed resident -- on GPU, for a model kept alive across calls -- until the model was garbage collected. Repeatedly attributing with one model therefore grew memory by the size of one full activation set per call. Thanks @chang-m-yun!

	- The cache clearing is restricted to values that are actually tensors. ``_clear_hooks`` is run through ``model.apply``, which visits every module in the model rather than only the hooked ones, so deleting any attribute named ``input`` or ``output`` also dropped a user module's own identically named attribute -- silently, and whether or not that module was ever hooked.

	- ``_captum_deep_lift_shap(return_references=True)`` no longer raises ``NameError: name '_reference' is not defined``. The reference-collecting branch named a variable that does not exist, so the call crashed whenever the references were asked for. None of the function's tests set the argument, which is how it went unnoticed. The references now come back on the CPU with shape ``(n_sequences, n_shuffles, len(alphabet), length)``, matching ``deep_lift_shap``.

	- A ``references=`` tensor may now carry an all-zero column. ``deep_lift_shap`` and ``pisa`` validated a reference tensor with ``allow_N=False`` and so raised ``ValueError: references must be one-hot encoded and cannot have unknown characters.`` on the all-zeros baseline, which Tutorial A3 demonstrates and which the same function accepts without complaint from a ``references=`` callable, since a callable's output is never validated. The two paths now agree on all-zero columns. Multi-hot columns and values outside ``{0, 1}`` are still rejected, so a baseline that is not one-hot at all, such as 0.25 everywhere, still has to go through a callable.

	- Adds closed-form DeepLIFT rules for ``torch.nn.LayerNorm``, ``torch.nn.RMSNorm`` and bilinear contractions, and rewrites the one for softmax, so that a transformer block can be attributed end to end. None of these layers is elementwise: every output depends on every input in the normalized window, or on both operands of a product, so the rescale rule that covers elementwise-nonlinear activations does not apply and a layer without its own rule is silently treated as linear. Previously the only recourse was to leave those layers unhooked and accept attributions whose convergence guarantee did not hold. Thanks @watiss!

	- Adds a closed-form DeepLIFT rule for ``torch.nn.GLU``, which was mapped to the rescale rule and could not work there. A gated linear unit splits its input in half along ``dim`` and returns ``a * sigmoid(b)``, so it neither preserves the shape of what it is handed nor acts elementwise, and the rescale rule's ``delta_out / delta_in`` raised ``RuntimeError: The size of tensor a (4) must match the size of tensor b (8)`` for every model containing one. The new rule takes the midpoint product form the bilinear op uses, ``m_a = (s + s_ref) / 2`` and ``m_b = (a + a_ref) / 2 * dS/db`` with ``s = sigmoid(b)``, which is exact rather than approximate because the cross terms cancel; only the sigmoid's own secant needs a fallback. It follows ``module.dim`` and rejects only the batch axis, for the same reason the softmax rule does. ``pisa`` registers it too.

	- Adds ``BilinearOp``, a module wrapping ``torch.matmul``, ``torch.einsum``, or an elementwise product. DeepLIFT attaches its rules to modules, so an operation written as a bare function call has nothing to hook; this is why ``torch.nn.MultiheadAttention`` cannot be attributed directly, as it computes its softmax and both of its matmuls functionally. Writing attention with ``BilinearOp`` and ``torch.nn.Softmax`` instead puts every non-linearity behind a module, which is what makes the block attributable. ``tests/toy_models.py`` carries ``MultiHeadAttention`` as a worked example. Thanks @watiss!

	- The two operands a bilinear op caches for its backward rule are now cleared when the call finishes. They are as large as the activations and would otherwise stay attached for the life of the model, the same retention the other hooks had before ``_clear_hooks`` learned to drop their caches. The attention matrix a context op caches dominates, so the footprint grows with the square of the sequence length and with ``batch_size``. It was bounded rather than unbounded, since repeated calls overwrote rather than accumulated.

	- Adds ``integrated_gradients_op``, a factory returning a rule for any single-input module that has no closed form. The multiplier it implements integrates the module's Jacobian along the straight-line path from the reference activation to the observed one, which is the integrated-gradients construction applied to one layer rather than to a whole model. The integral is approximated by Gauss-Legendre quadrature over ``K`` nodes, and only vector-Jacobian products are computed rather than the full Jacobian. It is not an approximation of the closed-form rules. A path integral and the rescale secant coincide to floating-point noise for an elementwise function, but not for one whose outputs couple across positions, where the two differ by orders of magnitude more and raising ``K`` does not close the gap. Both satisfy summation-to-delta; neither is a more accurate version of the other. Thanks @watiss!

	- The softmax rule is rewritten and now applies along whichever axis the module normalizes over. The previous rule never read ``module.dim`` at all, subtracting a mean over the entire tensor, and failed summation-to-delta everywhere, over both the last axis and the channel axis, by enough to cross the default ``warning_threshold`` of 1e-3, so those users were already being warned their attributions did not converge. The rewritten rule decomposes the operation into steps with exact multipliers and chains them in log space, bringing both deltas down to floating-point noise. Only the batch axis is rejected, since DeepLIFT stacks each example with its reference along it and normalizing over that axis would mix the two. The numerator path needs no guard at all, because the ``Δlog(a)/Δa`` factor it would carry cancels against ``Δa/Δx`` exactly. Thanks @watiss!

	- The rule implementations are in a private ``_deep_lift_utils`` module, with ``BilinearOp`` and ``integrated_gradients_op`` living in ``deep_lift_shap`` alongside the hooks they cooperate with. Every rule is re-exported, so ``from tangermeme.deep_lift_shap import _nonlinear`` continues to work.

	- The table mapping a module type onto its rule is built once, by ``_deep_lift_utils._build_nonlinear_ops``, rather than written out in ``deep_lift_shap`` and again in ``pisa``. The two carried identical twenty-three-entry copies, and the hooks read whichever one the entry point attached, so a rule added to one and forgotten in the other would have been correct through one entry point and silently treated as linear through the other -- which is what ``pisa`` had happen to the rules added earlier in this release. A fresh table is returned per call, since both callers overwrite entries from ``additional_nonlinear_ops``. A test asserts the two entry points attach the same table.

	- The forward hooks clone only the activations the rule for that module actually reads. Every rule was handed both the input and the output of the call being unwound, but only the rescale and max-pool rules use the output; the softmax, LayerNorm, RMSNorm and GLU rules recompute what they need from the input, and a bilinear op reads the two operands it staged itself and neither. Each rule declares what it reads and the hook clones that much, which halves the activation memory an attribution holds on a transformer block, from 10.4MB to 5.2MB on the test fixture, and on attention pooling from 800KB to 400KB. A rule passed in through ``additional_nonlinear_ops`` declares nothing and so still gets both.

	- ``integrated_gradients_op`` evaluates the module once per quadrature node rather than twice. It built its batch as the path points repeated twice, once for each half of the upstream gradient, so the module ran over identical inputs twice and autograd kept a graph twice the necessary size; the forward is now shared and only the backward is run per half. The path and the weighted gradients are also built with one broadcast apiece instead of a Python loop over ``K`` tensors, and the quadrature grid is cached per dtype and device rather than rebuilt on every backward pass. Attributing the shipped attention-pooling layer at ``K=8`` went from 49.8ms to 33.3ms.

	- The rescale rule builds its multiplier at half width. The secant and the fallback mask depend only on the activations, so both halves of the batch share them, but they were computed over the concatenated batch; they are now computed over the observed half and tiled. On a large activation the rule is 29% faster, and on a dilated-convolution model of the shape accessibility models use, where this is the rule that runs most, a whole attribution is 20% faster. The softmax rule no longer takes the same difference twice, and the norm rules build the variance term shared by the two halves once.

	- The setup and teardown around an attribution pass is one context manager, ``_attributing``, rather than a copy in ``deep_lift_shap`` and another in ``pisa``. Both needed the same four things -- the rule table on every module, the hooks registered, the model on the target device in eval mode, and all of it undone however the pass exits -- and kept byte-identical copies of the code that does it. ``pisa`` loses a third of its executable lines. Attributions are bit-identical across every model in the test suite for all of the above.

	- ``random_state`` is annotated ``int | None`` in ``deep_lift_shap``, ``_captum_deep_lift_shap``, ``pisa`` and ``ersatz.dinucleotide_shuffle``, rather than also admitting a ``numpy.random.RandomState``. None of the four ever accepted one: each adds an integer offset to the value before handing it on. The first three already said so in their docstrings and contradicted themselves in the signature; ``pisa``'s docstring claimed the support outright and now says what the others do. ``ersatz.randomize`` and ``ersatz.shuffle`` do take a ``RandomState`` and are unchanged.

ersatz
------

	- ``insert``, ``substitute``, ``multisubstitute``, ``delete``, ``randomize`` and ``shuffle`` now accept unknown characters in ``X``, encoded as all-zero columns, which is what ``substitute`` already allowed in ``motif``. ``marginalize`` and ``ablate`` validate their sequences with ``allow_N=True`` and then hand them to ``substitute`` and ``shuffle``, which validated them again without it, so the permission never took effect: a set of sequences containing an ``N`` -- which is what ``extract_loci`` returns for any locus overlapping an assembly gap -- raised ``ValueError: X must be one-hot encoded and cannot have unknown characters.`` from inside the perturbation rather than being marginalized or ablated. None of these functions read the characters of ``X``; they move, copy or overwrite columns, so an unknown character is carried through wherever the perturbation does not replace it. Multi-hot columns and values outside ``{0, 1}`` are still rejected everywhere.
	- ``dinucleotide_shuffle`` deliberately keeps rejecting unknown characters, and its docstring now says why. It builds the transition matrix from ``X.argmax(axis=0)``, which maps an all-zero column onto the first character of the alphabet, so accepting one would silently shuffle it as an ``A`` and distort the dinucleotide composition the function exists to preserve. ``deep_lift_shap`` and ``pisa``, which draw their references from it, are unchanged for the same reason.

	- Adds ``local_dinucleotide_shuffle``, which shuffles within consecutive bins rather than across the whole sequence. A dinucleotide shuffle conserves the composition of the sequence as a whole but flattens how that composition varies along it, and a genomic window is rarely uniform; a background that averages away the GC and repeat structure differs from the original in more ways than the motif content a marginalization is trying to isolate. On a 2048bp sequence whose halves sit at 0.80 and 0.18 GC, 128bp bins hold the GC content of every 256bp window to within 0.10, where a whole-sequence shuffle moves it by 0.42. The bin boundaries are redrawn for every shuffle, because a dinucleotide shuffle holds the first and last character of the region it covers and fixed boundaries would pin those positions across the whole set. Any one-hot alphabet is accepted, not only DNA.

	- ``local_dinucleotide_shuffle`` raises a ``TangermemeWarning`` when a bin comes back identical to its input. A region whose characters admit only one Eulerian path, such as a homopolymer or a short tandem repeat, has itself as its only possible dinucleotide shuffle. ``dinucleotide_shuffle`` raises on that condition, but only when asked for more than one shuffle, and each bin here is shuffled once, so the check could never fire. A background built over a repeat-heavy window would otherwise be the original sequence, and therefore not a null, with nothing said about it.

io
--

	- ``extract_loci`` now coerces the chromosome column of a BED file or DataFrame to a string. pandas reads a chromosome column of "1", "2", ... as ``int64``, but pyfaidx and pybigtools name their records with strings, so genomes using Ensembl-style chromosome names were broken at every ingestion point: an ``exclusion_lists`` lookup raised ``KeyError: 1``, and filtering with ``chroms`` matched nothing and silently dropped every locus, leaving ``extract_loci`` to fail in ``numpy.stack``. The ``chroms`` argument is coerced as well, so ``chroms=[1, 2]`` and ``chroms=['1', '2']`` are equivalent. ``read_vcf`` already forced ``dtype=str`` and is unchanged. Thanks @adamyhe!
	- ``exclusion_lists`` now accepts a pandas DataFrame, and a bare filename or DataFrame rather than only a list of filenames.
	- The three columns of a bed-format DataFrame are now taken positionally and renamed to chrom/start/end, so DataFrames whose columns carry other names work in the ``chroms`` and ``summits`` paths as the docstring already promised.

match
-----

	- ``extract_matching_loci`` coerces the chromosome column and the ``chroms`` argument to strings for the same reason as ``io.extract_loci``; previously an integer chromosome name was passed to ``pyfaidx.Fasta.__getitem__``, raising a ``TypeError``, and filtering by ``chroms`` returned an empty set of loci. It also accepts a bed-format DataFrame whose columns carry other names, taking the first three positionally. Note that the columns were previously selected by name, so a DataFrame whose chrom/start/end columns are not in bed order is now read positionally rather than by label. Thanks @adamyhe!

pisa
----

	- Picks up the four rules added to ``deep_lift_shap``, so LayerNorm, RMSNorm, GLU and bilinear contractions are attributed here too, along with the rewritten softmax rule it already had registered. ``pisa`` kept a separate copy of the rule table and so had to be told about each of them; the table is now built in one place for both, which is what keeps the two from drifting apart again.

utils
-----

	- ``_validate_input``'s one-hot message no longer reads ``X must be one-hot encoded. and cannot have unknown characters.`` The shared first clause carried its own full stop and the two clauses that continue it were appended after it. The period is added where that clause stands alone instead.


Documentation
-------------

	- Four docstrings no longer render mangled on the site. ``recursive_seqlets`` and ``unchunk`` each embed an ASCII diagram that was not marked as a literal block, so docutils reflowed it, collapsed every ``. . . .`` run into an ellipsis, and read ``recursive_seqlets``' ``--------`` rule as a section transition; the seqlet diagram that explains the recursive property was unreadable as published. ``extract_loci``'s three reasons a locus may be dropped were a bullet list whose continuation lines sat at the marker's own indent, which ends the list rather than continuing it. And ``annotate_seqlets`` opened a line with a bare ``**kwargs``, which docutils reads as the start of strong markup. The API pages now build with no warnings.
	- The two display equations in the "Attribution Trickiness and DeepLiftShap Implementations" vignette now render as mathematics. They were written as raw ``\begin{equation}`` blocks, which nbsphinx passes through to docutils rather than to MathJax; the published page showed the literal text ``begin{equation} sum_{i=0}^{L_s} ...`` with every backslash stripped, so the two equations that state what a DeepLIFT/SHAP attribution sums to were unreadable. They are now ``$$``-delimited, matching the ``$f(X)$`` inline math the same notebook already uses. Only the markdown cells changed; the notebook was not re-executed.

	- Tutorial A3 covers the operations that couple positions. It documented the rescale rule and ``additional_nonlinear_ops`` and stopped there, so the layers added in this release had no presence in the tutorials at all. Two sections are added: why a softmax, a norm or a product of two activations is not something the rescale rule can be pointed at, and the ``BilinearOp`` rewrite that makes one hookable, measured by the convergence warnings each form raises; then ``integrated_gradients_op`` as the fallback for a layer that cannot be rewritten, with the three things to know before reaching for it. The notebook was re-executed.

	- The two sequences Tutorial A3 builds are seeded. ``random_one_hot`` was called without a ``random_state`` in both places, so every execution of the notebook redrew the input and rewrote every figure and every printed tensor in it, which made re-running it to pick up a change indistinguishable from a change in the output. Two consecutive executions now agree on all 28 outputs, the rendered figures included.

Testing
-------

	- Covers the max-pool rule over the axes and window shapes it had no test for: a dilated pool, overlapping or not, which is what caught the ``max_unpool`` sizing failure above; and a ``MaxPool2d`` attributed end to end, overlapping on one axis, on both, and not at all, which is the ``_unpool`` scatter-add's other index space and had only its overlap predicate tested.

	- Covers ``torch.nn.GLU`` through the same parametrized matrix the other rules use, over both the channel and the length axis, and cross-checks the single closed-form rule against the same gate written out of ``torch.nn.Sigmoid`` and ``BilinearOp``, which routes through two rules that were already covered.

	- Covers ``LayerNorm`` and ``RMSNorm`` with ``elementwise_affine=False``. Both default to carrying a weight, so nothing else reached the branch that substitutes a scalar one for it.

	- Covers ``integrated_gradients_op`` through ``pisa``, which takes one backward pass per block of output positions over a single forward graph and so re-enters the wrapped module repeatedly against activations an earlier block has already read. The answer is checked to be the same however the output positions are grouped.

	- Covers ``local_dinucleotide_shuffle`` as a ``references=`` callable for ``deep_lift_shap``, which the skill recommends and nothing exercised, along with the ``ValueError`` it raises on a sequence shorter than one bin.

	- Covers the new DeepLIFT rules across the settings the stock models are tested against: convergence, batch size, shuffle count, example independence, seed, an explicit reference tensor, input dtype, hypothetical attributions, raw outputs, returned references, and extra forward arguments. Eight models share one forward signature so a single parametrized matrix covers them and a failure localizes to one model by its parametrize id. Two user-defined operations are shown to break summation-to-delta while unregistered and to satisfy it once passed through ``additional_nonlinear_ops``.

	- Covers the transformer arrangements a user actually builds, rather than the attention operation on its own: pre-norm and post-norm blocks, two-block stacks, GELU and SiLU feedforwards, and a learned positional embedding, each checked for summation-to-delta, batch-size invariance, example independence and a hardcoded value. ``pisa`` gets the stacked block too, since it batches over output positions and keeps its own rule table.

	- Records two limitations rather than leaving them to be rediscovered. ``torch.nn.MultiheadAttention`` and ``TransformerEncoderLayer`` cannot be fully attributed, because their softmax and matmuls are functional calls with no module to hook. Subclassing any registered operation raises a ``KeyError``, because hooks are registered by ``isinstance`` but dispatched by exact ``type``; that predates these rules and reproduces for ``torch.nn.ReLU``, so the test naming it is skipped rather than asserting the current behavior.

	- Covers attention pooling, the layer Enformer pools with, in both of the forms a user meets it. ``tests/toy_models.py`` gains ``AttentionPool`` and ``ConvAttentionPool``, which write the softmax and the product either as modules or as the function calls ``enformer_pytorch`` ships. Only the first converges; the second is the request in issue #3, and the convergence delta it leaves is asserted so that the limitation is recorded rather than rediscovered. Swapping the softmax alone for ``torch.nn.Softmax`` does not fix it, since the product is the second non-linearity. This is also the first model covered here whose non-linear layer changes the length of what it is handed and masks the logits outside the softmax module that reads them, so ``pool_size=3`` on the length-100 fixture runs the padded and masked path and ``pool_size=5`` widens the window.

	- The shipped form is shown to converge once the whole layer is handed to ``integrated_gradients_op``, which needs no rule for the operations inside the module and so requires no rewrite of a published layer definition. That route and the closed-form rules agree to 4.0e-4 on attributions whose scale is 2.7e-2, a gap that does not move between ``K`` of 4, 8 and 16, because the two are different attributions rather than one approximating the other. The op has to be registered for the pooling layer rather than for the surrounding model: a model puts its ReLU inside the integration path, where Gauss-Legendre quadrature converges slowly enough that ``K=8`` still crosses the warning threshold.

	- Moves the tests for the ``tangermeme.design`` subpackage into ``tests/design/`` and the installer test into ``tests/_skills/test_install.py``, so the test tree mirrors the package tree. ``tangermeme.design`` became a subpackage in 1.4.0 but its tests stayed flat in ``tests/``, leaving no way to tell from the test tree which module a file covered.
	- Rewrites the bundled-skill integrity checks against backticked reference paths rather than Markdown-link syntax. The old check scanned for ``](...)`` and so would have reported success on a skill with no links left in it at all. It now also fails when a Markdown link is reintroduced, and when a ``references/*.md`` file is not reachable from the ``SKILL.md`` router table.

CI / Tooling
------------

	- The lockfile no longer holds ``numpy`` at 2.0.1, which had no cp313 wheel and so was compiled from source on every Python 3.13 CI run. ``memelite`` 0.2.0 required ``numpy<=2.0.1``; 0.4.0 drops that ceiling, and ``numpy`` moves to 2.4.6. The 3.13 job spent 227s installing dependencies against 13-25s for the other three in the matrix. Only the lockfile changes: ``pyproject.toml`` already allowed both versions, so a fresh resolve picked them anyway and installs from PyPI were never affected.


Version 1.4.1
=============

Claude Code skill
-----------------

	- Corrects the bundled Agent Skill against the library. Claims that did not match the implementation are fixed: ``predict`` returns the model's parameter dtype rather than always float32; the int8 sequences from ``extract_loci`` should be left as int8 because every entry point except ``pisa`` upcasts each batch; ``recursive_seqlets``' ``additional_flanks`` re-sums the reported attribution rather than only padding the coordinates; ``product.apply_pairwise``/``apply_product`` take ``func`` as a required first positional argument and so do not satisfy the ``func=`` contract themselves; ``apply_pairwise`` zips the elements of ``args`` with each other and crosses that list with every example; ``ablate_annotations``' second output axis is always one; ``plot_logo`` reads the annotation label from the first column positionally and filters the plotted window strictly; the DeepLIFT/SHAP hooks cover twenty stock non-linearities rather than five; ``pairwise_annotations`` sorts away input row order under the default ``unique=True``; and the deletion-width guard and the ``max_iter``/``tol`` stop conditions differ per function. Also documents ``saturation_mutagenesis``' own ``func=`` post-processing hook and its int8 truncation warning, and fixes three examples that could not run.
	- If you installed the skill with ``tangermeme-install-skills``, re-run it with ``--force`` to pick up the corrections.

annotate
--------

	- ``pairwise_annotations_spacing`` now raises a ``ValueError`` when two annotations within the same example overlap. The distance between a pair is the gap between the end of the left annotation and the start of the right one, which is negative for overlapping spans; the only guard was on the upper bound, so a negative distance would index from the far end of the distance axis and be recorded as ``max_distance + d``, indistinguishable from a genuine long-range pair. Abutting annotations (a distance of exactly zero) are unaffected.

design
------

	- ``greedy_substitution`` and ``beam_substitution`` now raise a ``ValueError`` when ``X`` has a batch size other than one. Both design a single sequence at a time, but the batch dimension was never checked and a larger batch produced more rows than the numba substitution kernel had indices for, reading out of bounds and crashing the interpreter rather than raising.

variant_effect
--------------

	- ``substitution_effect`` now raises a ``ValueError`` when two rows of ``substitutions`` target the same ``(example_idx, position)``. The substitutions are applied with two vectorized assignments over an example-shaped tensor, so colliding rows each set their own alphabet index to one and the model was handed a multi-hot column with no error. The same position in different examples is still valid.


Version 1.4.0
=============

design
------

	- Adds ``design.beam_substitution``, a beam-search generalization of ``greedy_substitution``. Instead of committing to the single best edit each round, it keeps the ``beam_size`` lowest-loss complete sequences and expands all of them, so it can recover good multi-edit combinations that the greedy search prunes after a locally-suboptimal first edit. ``beam_size=1`` reproduces ``greedy_substitution`` exactly. Current beam members are carried forward (the beam never regresses), candidates are ranked by absolute loss, and identical sequences are de-duplicated to avoid the beam collapsing onto a single sequence. ``n_best`` returns the lowest-loss sequences ranked low-to-high. Unlike the greedy functions, ``max_iter=-1`` means no iteration limit (with ``tol`` as the stop), matching ``screen``.
	- Reorganizes ``tangermeme.design`` from a single module into a subpackage with one module per algorithm (``screen``, ``greedy_substitution``, ``beam_substitution``, ``greedy_marginalize``, plus a private ``_substitute`` numba kernel). This is purely structural: every function is re-exported from ``tangermeme.design``, so imports such as ``from tangermeme.design import greedy_substitution`` are unchanged.

Documentation
-------------

	- Corrects the stale ``greedy_substitution`` and ``greedy_marginalize`` call signatures in the README and the design tutorial; the current order is ``(model, X, y, motifs, ...)`` with the ``output_mask=`` keyword. The design tutorial (Tutorial B6) was re-executed against the Beluga model and gains a beam-search section comparing ``beam_substitution`` to ``greedy_substitution``.
	- Renders ``screen`` and ``greedy_marginalize`` on the design API page; they were previously omitted from the autodoc members list.


Version 1.3.0
=============

Claude Code skill
-----------------

	- Bundles a `Claude Code <https://claude.com/claude-code>`_ Agent Skill (a ``SKILL.md`` router plus on-demand reference files) that documents tangermeme's API contracts, footguns, and multi-step workflows for coding agents.
	- Adds the ``tangermeme-install-skills`` console script, which copies the bundled skill into ``~/.claude/skills/`` so it is available to Claude Code in every project. Use ``--force`` to refresh after upgrading or ``--print-path`` for the ``CLAUDE_SKILLS_PATH`` route.

saturation_mutagenesis
----------------------

	- Fixes ``saturation_mutagenesis`` for models that return multiple output tensors: the per-output reshape previously transposed the alphabet and length axes, returning scrambled values on the default span and raising when ``start``/``end`` subset the sequence.
	- Skips the identity substitution at each position (the "edit" that re-applies the existing base), reconstructing those slots from the reference prediction ``y0`` instead of recomputing them. This removes ~25% of the model forward passes with no change to the output, for a wall-clock speedup that approaches 25% as the model becomes inference-bound.
	- Adds a ``func=`` argument, forwarded to ``predict`` and applied identically to the reference and perturbed predictions (e.g. to select an output head or apply a final non-linearity).
	- Validates that ``0 <= start < end <= length`` rather than silently producing out-of-bounds edits, and raises a clear error when a multi-output model is used without ``raw_outputs=True``.
	- Warns (``TangermemeWarning``) when ``X`` holds non-integer values, which the internal int8 cast would otherwise truncate toward zero.

plot
----

	- Adds ``plot.interactive_logo``, an interactive counterpart to ``plot_logo``. Annotations are drawn as translucent, pastel boxes (colored by any ``annot_cmap``) behind the logo glyphs, with the motif name in the box corner and a hover tooltip listing the length and every column of the annotation (e.g. seqlet p-value, annotation p-value, summed attribution). Interactivity is provided by ``mpld3``, available via the optional ``interactive`` extra (``pip install tangermeme[interactive]``).
	- Extends the ``color`` argument of ``plot.plot_logo`` to accept a per-position array-like in addition to the existing ``None``/``str``/``dict`` (per-character) forms. Pass a length-matched sequence of either color specifications (names, hex strings, or RGB(A) values), used verbatim, or numeric values, mapped through ``color_cmap`` with optional ``color_vmin``/``color_vmax`` bounds. The array-like is sliced alongside ``X_attr``; an array-like whose length does not match the sequence raises a ``TangermemeWarning`` and falls back to per-character coloring. ``plot.interactive_logo`` accepts the same ``color`` forms and forwards ``color_cmap``/``color_vmin``/``color_vmax``.


Version 1.2.0
=============

Highlights
----------

	- Perturbation-style entry points now return public NamedTuple objects so results can be accessed by attribute (``result.y_before``) while remaining tuple-compatible with the existing positional-unpacking API.
	- Every public module ships type hints.
	- ``predict``, ``deep_lift_shap``, ``pisa``, ``product.*``, ``saturation_mutagenesis``, and ``design.*`` default ``device=None``, which resolves to CUDA if available and falls back to CPU. The caller's model device and training mode are restored after the call.
	- ``deep_lift_shap`` and ``pisa`` now preserve model state and clean up registered hooks even when the call raises.
	- ``additional_func_kwargs`` is now copied defensively in ``ablate``, ``marginalize``, ``space``, ``product.*``, ``variant_effect.*``, and ``design.screen``; passing a dict no longer mutates the caller's object.
	- Substantial bug fixes, new diagnostics, broad test backfill, and a full docstring sweep.

Breaking changes
----------------

	- ``plot.plot_pwm`` no longer manages its own figure; callers must pass an ``ax=`` matplotlib axis. The function previously created (and sometimes leaked) its own figure.

results (new module)
--------------------

	- Adds ``PerturbationResult`` (``ablate``, ``marginalize``, ``variant_effect.*``), ``PerturbationAnnotationsResult`` (``ablate_annotations``, ``marginalize_annotations``), ``AttributionReferencesResult`` (``deep_lift_shap``, ``pisa`` with ``return_references=True``), ``SpaceResult`` (``space``), and ``SaturationMutagenesisRawResult`` (``saturation_mutagenesis(raw_outputs=True)``).
	- All of these subclass ``tuple``, so positional unpacking and ``isinstance(_, tuple)`` continue to work unchanged.

predict
-------

	- ``device=None`` auto-resolves to CUDA / CPU; caller's model device and training mode are preserved.
	- Empty-input rejection with a clear error.

deep_lift_shap / pisa
---------------------

	- Return ``AttributionReferencesResult`` when ``return_references=True``.
	- ``device=None`` auto-resolves; model state and hooks are restored on success and on exception.
	- ``pisa`` now threads ``args`` through every shuffle iteration (previously dropped).

ablate / marginalize / space
----------------------------

	- Return ``PerturbationResult`` / ``SpaceResult``.
	- ``additional_func_kwargs`` is copied defensively (no longer mutated).
	- New device-mismatch errors instead of silent failures when motifs/args sit on a different device than ``X``.
	- ``plot_attributions`` (and related plot helpers) now honor the ``func=`` argument.

variant_effect
--------------

	- ``substitution_effect`` / ``deletion_effect`` / ``insertion_effect`` return ``PerturbationResult``.
	- ``deletion_effect`` rejects ``X`` shorter than the maximum deletion.
	- ``additional_func_kwargs`` is copied defensively in all three sub-functions.

saturation_mutagenesis
----------------------

	- ``raw_outputs=True`` returns ``SaturationMutagenesisRawResult``.
	- ``device=None`` auto-resolves to CUDA / CPU.

design
------

	- ``device=None`` auto-resolves; ``additional_func_kwargs`` is copied defensively in ``screen``.

product
-------

	- ``apply_pairwise`` / ``apply_product`` auto-detect device and preserve model state.
	- ``apply_pairwise`` rejects mismatched ``args`` lengths and empty inputs with a clear error.

ersatz
------

	- ``dinucleotide_shuffle`` now works on CUDA-resident inputs.
	- ``randomize`` accepts ``end == X.shape[-1]``.
	- Switched ``print`` calls to ``warnings.warn`` and dropped unused imports.

io
--

	- ``extract_loci`` keeps loci whose window ends exactly at the chromosome end.
	- ``extract_loci`` accepts a pre-opened ``pyfaidx.Fasta`` and respects ownership semantics.
	- ``_extract_locus_signal`` uses ``warnings.warn`` and narrows bare ``except`` clauses.

annotate
--------

	- ``pairwise_annotations_spacing`` fixes an ``IndexError`` at ``max_distance`` and rejects empty annotations with a clear error.

match
-----

	- GC-bin 0 no longer receives spillover from higher bins.
	- Narrowed bare ``except`` clauses in the bigwig extraction helper.

kmers
-----

	- ``gapped_kmers`` properly handles ``scores=None``.

seqlet
------

	- Empty-input validation added to public entry points.

plot
----

	- ``plot_pwm`` gains an ``ax=`` parameter and no longer manages its own figure (see Breaking changes).
	- ``plot_attributions`` honors the ``func=`` argument.
	- ``plot_categorical_scatter`` respects a user-supplied ``ax=``.
	- ``place_new_box`` / ``place_new_bar`` no longer mutate the caller's ``Bbox``.
	- Narrowed bare ``ImportError`` clauses.

utils
-----

	- New diagnostics: ``set_seed``, ``gc_content``, ``entropy``, ``information_content``.
	- ``_validate_input`` accepts all-zero one-hot columns when ``allow_N=True``.
	- ``print`` calls replaced with ``warnings.warn``.

Documentation / tests
---------------------

	- Type hints added across the entire public surface.
	- Comprehensive new test coverage for ``func=`` plug-points, CUDA paths, ``verbose=True`` smoke, ``args=`` plumbing, dtype matrices, edge cases, and regression values.
	- Cross-module integration tests for the ``func=`` plug-point in ``ablate``, ``marginalize``, ``space``, ``product.*``, and ``variant_effect.*``.
	- Sweeping docstring corrections across ``ablate``, ``annotate``, ``deep_lift_shap``, ``design``, ``ersatz``, ``io``, ``kmers``, ``marginalize``, ``match``, ``pisa``, ``plot``, ``predict``, ``product``, ``saturation_mutagenesis``, ``seqlet``, ``space``, ``utils``, and ``variant_effect`` (return types, device assumptions, validation behavior, kwarg collisions, dtype coercion footguns).


Version 1.1.0
=============

Highlights
----------

	- Migrated the build/install workflow from ``setup.py`` to ``pyproject.toml`` with the hatchling build backend.
	- Added first-class support for `uv <https://docs.astral.sh/uv/>`_ for development and reproducible environments. ``uv sync --extra dev`` now sets up the contributor environment from ``uv.lock``.
	- End users can still ``pip install tangermeme`` exactly as before. The wheel and sdist are standard PyPI artifacts; the migration is invisible at install time.

Packaging
---------

	- The minimum supported Python version is now 3.10. The CI matrix runs on 3.10, 3.11, 3.12, and 3.13.
	- Dependency floors have been tightened to reflect what the code actually uses, replacing pre-2022 minima inherited from the original ``setup.py``:

		- ``numpy >= 1.23``
		- ``scipy >= 1.10``
		- ``pandas >= 2.0``
		- ``torch >= 2.0``
		- ``scikit-learn >= 1.3``
		- ``numba >= 0.58``
		- ``pybigtools >= 0.2``
		- ``memelite >= 0.2``

	- New ``[dev]`` extra bundles the contributor toolchain (``pytest``, ``captum``, ``ruff``, ``build``, ``twine``).
	- New ``[docs]`` extra bundles the Sphinx documentation toolchain. ReadTheDocs now installs via this extra instead of a separate ``docs/requirements.txt`` file.
	- The package version is now sourced dynamically from ``tangermeme/__init__.py`` so the literal lives in one place.

CI / Tooling
------------

	- The GitHub Actions workflow now uses ``astral-sh/setup-uv`` with caching, reducing matrix install time by roughly an order of magnitude.
	- The ``flake8`` CI step (whose checks were already commented out) has been removed; ``ruff`` is available via the ``[dev]`` extra for contributors who want to lint locally.
	- A ``[tool.pytest.ini_options]`` block registers the ``cmd`` marker and pins the ``not cmd`` default so the documented test invocation works without command-line flags.

Documentation
-------------

	- ``docs/conf.py`` now sources the displayed version from the installed package metadata rather than a hard-coded literal.
	- ``docs/api/variant_effect.rst`` has been updated to reference the current function names (``substitution_effect``, ``deletion_effect``, ``insertion_effect``).
	- ``docs/api/ism.rst`` has been renamed to ``docs/api/saturation_mutagenesis.rst`` to match the actual module name.
	- ``docs/api/deep_lift_shap.rst``, ``docs/api/plot.rst``, and ``docs/api/saturation_mutagenesis.rst`` are now included in the API toctree.
	- Removed stale references to ``Tutorial_B8_Seqlets``, ``Tutorial_D1_FIMO``, and ``Tutorial_D2_TOMTOM`` from ``docs/index.rst``.


Version 1.0.3
=============

Highlights
----------

	- Sped up `saturation_mutagenesis` moderately by replacing `_edit_distance_one` with a numba function.
	- Fixed a bug in `saturation_mutagenesis` when the sequence passed in is not on the CPU.
	- Removed the upper bound on numpy requirements, so people can use numpy >= 2.0.0
	- Added in a `only_warn` option to `_validate_input` and `deep_lift_shap` to override warnings if needed.


Version 1.0.2
=============

Highlights
----------

	- Fixed `extract_matching_loci` not respecting the `chrom` parameter


Version 1.0.1
=============

Highlights
----------

	- The slowest unit tests have been refocused, bringing total unit test time from ~75s to ~33s.


deep_lift_shap
--------------

	- Add conversion to model dtype to improve usability, and appropriate unit test.


design
------

	- Changed `greedy_substitution` without `y` to not make a pseudo target and instead truly just try to maximize predictions. In principle, the pseudo target works identically, but can lead to overflow of values in some settings and is generally less precise.



match
-----

	- Set default n_jobs from -1 to 1 to avoid Child Process Errors on small tasks.


Version 1.0.0
=============

Highlights
----------

	- Our first major release, corresponding to the paper publication.
	- Changes the `recursive_seqlet` calling algorithm slightly to be more principled
	- Adds in new design methods and features


seqlets
-------

	- The `recursive_seqlet` algorithm has been slightly altered to make the calculated p-values more faithful. Rather than calculating a null as the empirically observed attribution sum across different lengths, where the "p-value" is just the probability that the observed attribution is higher, null distributions for different lengths are inferred from the previous lengths


design
------

	- `screen` is added in as a new design method that randomly generates sequences and chooses the one with the best predictions. Each batch is fast because nothing special is done, but also each batch is independent from the others and so there is no guarantee that each iteration yields better results
	- Design methods now allow you to not pass in a `y` target value and instead will try to just maximize the predictions.



Version 0.5.1
=============

Highlights
----------

	- Add `summits` to `extract_loci` to center on summits when a BED10 file is provided
	- Improve casting of indexes for variant effect predictions
	- Slight improvement to the usability of deep_lift_shap



Version 0.5.0
=============

Highlights
----------

	- The Tomtom and FIMO tools have been moved to memesuite-lite so they can be used without a PyTorch dependency
	- All internals tools that used Tomtom and FIMO now call the memesuite-lite versions

annotate
--------

	- The call to tomtom now goes to memesuite-lite


io
----

	- `read_meme` now calls the memesuite-lite function and wraps the numpy arrays into torch tensors.
	- `return_filtered` has been added as an optional parameter to `extract_loci` where, if set to true, returns a list of indexes for the loci that are kept or discarded. Note that the indexes are into the INTERLEAVED LOCI, not the original set of indices.


plot
----

	- Improved the placement of annotation labels in `plot_logo`. Thanks Nikolaus Mandlburger!
	- Fixed a bug where annotations were extended an additional basepair to the right


seqlet
------

	- The `recursive_seqlet` algorithm has been slightly modified to more closely match the provided description. This change involves using the calculated p-values instead of the maximum p-value for each position across all seqlets of smaller size. As a consequence, motifs should no longer be shifted to the right.


utils
-----

	- Added a `example_to_fasta_coordinates` which will convert the relative coordinates in examples to exact coordinates on the genome when provided with a BED file of examples and a FASTA file. This is useful if you have seqlet coordinates for each example and need to convert them to positions on the genome.



Version 0.4.4
=============

io
----

	- Added `one_hot_to_fasta` which takes a 3D one-hot encoded tensor and an optional list of headers and outputs a FASTA file with those sequences. 


plot
----

	- Added `plot_attributions` which wraps the calculation and the visualization of attributions between multiple models and multiple sequences.
	- Added `show_score` to `plot_logo` where you can optionally hide the score from the visualization


predict
-------

	- Added `dtype` to `predict`, which will autocast the model and the data to the desired dtype to increase speed. Currently only supports the dtypes supported by torch.autocast. This allows datasets to be represented as torch.uint8 and only converted to higher precision in each batch, yielding significant memory savings.


tools/fimo
----------

	- Fixed a bug to allow dict[str: numpy.ndarray] to be used for the motifs. Thanks @SeppeDeWinter!



Version 0.4.3
=============

ersatz
------

	- Substitute now accepts Ns or all-zero positions as inputs and, at those positions, will not alter the original sequence. If only one motif is given, this will be the same across all background sequences. If one motif is given per background sequence, this is done on a per-background example.
	- The above change means that higher-level functions like `marginalize` can now be run with motifs that contain missing characters, without any changes needed.
	- The default `start` and `end` of `dinucleotide_shuffle` have been set to `None` because using `0` and `-1` meant that the last provided position never got shuffled.


design
------

	- Changed `mask` parameter to `output_mask` 
	- Added `input_mask` which restricts what positions can be the start of motifs, so design can be restricted to subsets of the sequence or certain important elements can be ignored.
	- Significantly sped up the creation of sequences with tiled motifs implanted using a numba function, which can speed up design 3-10x.
	- Added in `greedy_marginalize` which design constructs using marginalizations




Version 0.4.1
=============

Highlights
----------


plots
-----

	- Fixed a bug where `plot_logo` raises an error when `start` and `end` are not provided but `annotations` are. 
	- Fixed a bug where `plot_logo` plots annotations using calls to `plt` instead of directly on the provided artboard.


tools
-----

	- Sped up `tomtom` by using more compact dtypes and avoiding cache misses
	- Added `symmetric_tomtom` which takes in a set of items and orders them such that the smaller item is always the query and the larger one is always the target. This reduces the number of background distributions that need to be made from a quadratic number to a linear one, significantly speeding up the algorithm.


utils
-----

	- Added `reverse_complement` function that can convert one-hot encodings and strings. Thanks @Al-Murphy!


Version 0.4.0
==============

Highlights
----------

	- At a high level, this release focuses on quick ways to understand what a model has learned. This means extending seqlet calling functionality as well as introducing handling of annotations, which are any sort of notation of span along the genome -- seqlet calls, motif matches, and hit calls.


annotate
--------

	- Added in a new file for handling annotations.
	- Includes a `count_annotations` function for converting a sparse list of annotations into a dense matrix of counts.
	- Also includes a `pairwise_annotations` function for looking at pairs of motifs that are learned.
	- Also includes a `pairwise_annotations_space` function for looking at spacing between pairs of functions.
	- Also includes an `annotate_seqlet` function for annotating seqlets using TOMTOM and a reference database.


seqlet
------

	- Added in `recursive_seqlets`, which calls seqlets using a recursive definition that all spans within a seqlet must also be independently called as seqlets.


plot
----

	- Added in `plot_pwm` that takes in a PWM whose rows sum to 1 and plots the information content weighted characters as well as the reverse complement.


utils
-----

	- Added in a `pwm_consensus` function that takes in a single PWM and returns a one-hot encoded version of the consensus sequence.
	- Added in an `extract_signal` function for extracting sums over variable-length spans from tensors. 



Version 0.3.0
==============

Highlights
----------

	- Added in a new TOMTOM implementation and a revamped FIMO implementation
	- TOMTOM and FIMO both have command-line tools in `tangermeme`


FIMO
----

	- The PyTorch implementation has been exchanged for a numba based one.
	- The new signature is a single function called `fimo`
	- A command-line tool can be used with the signature `tangermeme fimo ...`


TOMTOM
------

	- A numba-based implementation has been added in the function `tomtom`
	- A command-line tool can be used with the signature `tangermeme tomtom ...`


utils
-----
	
	- `chunk` and `unchunk` have been added in to chunk long sequences into blocks that can be operated on by methods with fixed-window inputs, such as machine learning models, and for converting the predictions from these approaches back into a contiguous format.


match
-----

	- Implemented updates to substantially reduce memory use and runtime of extract_matching_loci. This was mainly achieved by:

		1. Avoid using io.extract_loci, which one hot encodes all loci into a single large tensor. Instead, the locus sequences are extracted one by one, keeping only one in memory at a time. The N and GC percentages are calculated directly from the sequence, and only those values are stored.
		2. Calculate genome wide N and GC percentages by taking slices of the chromosomal DNA sequences and using the count method of python strings. This is significantly faster than the previous approach using numpy isin, and avoids keeping several copies of the sequence in memory at the same time.

	- Various other changes:

		1. Counts from regions that cannot be extracted from a provided bigwig file (such as for a missing chromosome) are now set to nan rather than 0. This will affect the threshold value used for filtering background regions.
		2. Small change to the binning strategy for gc values, which could mean that matching loci generated in a previous version will not be reproduced exactly in all cases, even when using the same random seed.
		3. Enable the handling of 'N' in sequences or [0,0,0,0], i.e., ambiguous genomic positions. Updated the ``characters()`` and the ``_validate_input()`` in ``utils`` module to enable this.


Version 0.2.3
==============

match
-----

	- Expanded the `ignore` parameter to ignore all non-ACGT characters.


Version 0.2.2
==============

plot
----

	- Fixed issue in `plot_logo` raised by @sandyfloren where passing in annotations without passing in `start` or `end` would raise an error. Now, `start` defaults to 0 and `end` defaults to the length of the sequence.


tools
-----

	- FIMO is now base 2 instead of base e, to better match the MEME-suite tool. p-values should remain the same but scores will change.
	- FIMO `hits` will now return p-values, and will no longer return an uninformative `attr` column


product
-------

	- `apply_pairwise` has been added along with documentation and unit tests 


match
-----

	- Fixes an issue with trying to calculate the mean over an array of integers by changing the array to be dtype float. via @adamyhe



Version 0.2.1
==============

deep_lift_shap
--------------

	- Removed the autocasting to 32-bit floats, enabling attributions to be calculated at other resolutions
	- Removes ~100 LOC and the DeepLiftShap object, integrating that code directly into the `deep_lift_shap` function
	- Only assigns hooks once at the beginning of the function and clears them upon an error or completion of function, instead of assigning and clearing hooks every batch


Version 0.2.0
==============

Highlights
----------

	- Alters the API of several functions to make them more general, with the option of taking in a function to apply instead of defaulting to predict, while still backwards compatible
	- Adds in `deep_lift_shap` and `seqlet` to operate on attributions


deep_lift_shap
--------------

	- Added in a stand-alone implementation of deep_lift_shap
	- This implementation resolves several issues with Captum, e.g., with pooling layers
	- Allows batching of example-reference pairs across examples (so batch_size can be > than n_shuffles)
	- Allows batch_size to be much smaller than n_shuffles with the results aggregated once all references have been processed to allow large models to be run
	- Allows additional non_linear operations to be registered by passing in a dictionary
	- Allows the raw multipliers to be returned with `raw_output=True` or the aggregated attribution scores


ism
----

	- Changes the default output from the raw output (which you can get with `raw_output=True`) to aggregated attribution values to make the API compatible with the rest of the library


marginalize
------------

	- Change the signature to take in an optional function that gets applied before/after the substitution, default is predict
	- Change the signature to take in ``**kwargs`` that get passed into the optional function
	- Change the signature to take in `additional_func_kwargs` that is an alternative and safer way to pass arguments into the function


ablate
------

	- Change the signature to take in an optional function that gets applied before/after the ablation, default is predict
	- Change the signature to take in ``**kwargs`` that get passed into the optional function
	- Change the signature to take in `additional_func_kwargs` that is an alternative and safer way to pass arguments into the function


space
------

	- Change the signature to take in an optional function that gets applied before/after the substitutions, default is predict
	- Change the signature to take in ``**kwargs`` that get passed into the optional function
	- Change the signature to take in `additional_func_kwargs` that is an alternative and safer way to pass arguments into the function


variant_effect
--------------

	- Change the name of `marginal_substitution_effect` to `substitution_effect`
	- Change the API of `substitution_effect` to take in a tensor of original sequences and a tensor of substitutions
	- Change the API of `substitution_effect` to take in an optional function and ``**kwargs`` and ``additional_func_kwargs`` to pass into ``func``
	- Change the name of `marginal_deletion_effect` to `deletion_effect`
	- Change the API of `deletion_effect` to take in a tensor of original sequences and a tensor of deletions
	- Change the API of `deletion_effect` to take in an optional function and ``**kwargs`` and ``additional_func_kwargs`` to pass into ``func``
	- Change the name of `marginal_insertion_effect` to `insertion_effect`
	- Change the API of `insertion_effect` to take in a tensor of original sequences and a tensor of insertions
	- Change the API of `insertion_effect` to take in an optional function and ``**kwargs`` and ``additional_func_kwargs`` to pass into ``func``


seqlet
------

	- Add a new file for the identification of seqlets
	- Add `tfmodisco_seqlets` which is a simplified and documented version of the seqlet calling in `tfmodisco` that returns dataframes


Version 0.1.0
==============

Highlights
----------

	- This is the first major release of tangermeme and contains the first version of the core functionality.


ersatz
------

	- This module implements common sequence manipulation methods such as substitutions, insertions, deletions, and shufflings of sequences.


predict
-------

	- This module implements efficient batched prediction that can handle models that accept multiple inputs or multiple outputs.


marginalize
-----------

	- This module implements marginalization experiments, where predictions are made for a set of sequences, a motif is substituted into the middle, and then new predictions are made for the new sequences.


space
-----
	
	- This module implements spacing experiments where predictions are made for a set of sequences, a set of motifs are inserted with a given spacing, and then new predictions are made for the new sequences.


io
---

	- This module implements I/O functions for common data types as well as for extracting examples for machine learning models.


ism
---

	- This module implements in silico saturated mutagenesis (ISM).


variant_effect
--------------

	- This module implements functions for evaluating the marginal effect of variants on model predictions.


Version 0.0.1
==============

Highlights
----------

	- Initial release
