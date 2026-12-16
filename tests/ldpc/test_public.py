from __future__ import annotations

import sys

import numpy as np
import pytest

from srsran_cupy.channel_coding import crc_check, crc_append, ldpc
from srsran_cupy.channel_coding.ldpc import (
    BaseGraph,
    CodeBlockMetadata,
    DecoderConfig,
    EncoderConfig,
    SegmenterConfig,
)
from srsran_cupy.channel_coding.ldpc._tables import base_graph_rows
from srsran_cupy.common import backend


def _host(value):
    return backend.to_host(value)


def test_public_backend_and_llr_dtype():
    xp = backend.xp
    expected = "cupy" if backend.GPU else "numpy"
    assert ldpc.backend_name() == expected
    if not backend.GPU:
        assert "cupy" not in sys.modules
    result = ldpc.rate_dematch(
        xp.ones(277, dtype=xp.int8),
        CodeBlockMetadata(
            base_graph=BaseGraph.BG1,
            lifting_size=14,
            rv=0,
            modulation="BPSK",
            full_length=924,
            rm_length=277,
        ),
    )
    assert isinstance(result.llrs, xp.ndarray)
    assert result.llrs.dtype == xp.int8


@pytest.mark.parametrize(
    ("base_graph", "lifting_size"),
    ((BaseGraph.BG1, 128), (BaseGraph.BG2, 128)),
    ids=("BG1-128", "BG2-128"),
)
def test_independent_parity_check(base_graph, lifting_size):
    rng = np.random.default_rng(6122026)
    parameters = {BaseGraph.BG1: (22, 46, 68), BaseGraph.BG2: (10, 42, 52)}[base_graph]
    k, m, n = parameters
    z = lifting_size
    message = rng.integers(0, 2, size=k * z, dtype=np.uint8)
    encoded = _host(ldpc.encode(backend.xp.asarray(message), EncoderConfig(base_graph, z)).bits)
    full = np.concatenate((message, encoded[(k - 2) * z :]))
    matrix = np.asarray(base_graph_rows(int(base_graph), z))
    lifted = full.reshape(n, z)
    offsets = np.arange(z)
    for check_node in range(m):
        parity = np.zeros(z, dtype=np.uint8)
        for var_node in np.flatnonzero(matrix[check_node] >= 0):
            shift = int(matrix[check_node, var_node]) % z
            parity ^= lifted[var_node][(offsets + shift) % z]
        assert not parity.any(), f"nonzero syndrome at row {check_node}"


def test_noiseless_chain_through_public_crc():
    rng = np.random.default_rng(20261212)
    transport_block = rng.integers(0, 2, size=600, dtype=np.uint8)
    config = SegmenterConfig(BaseGraph.BG2, nof_ch_symbols=1800, modulation="QPSK")
    segmentation = ldpc.segment_tx(transport_block, config)
    codeblock = segmentation.codeblocks[0]
    encoded = ldpc.encode(
        codeblock.bits,
        EncoderConfig(BaseGraph.BG2, codeblock.metadata.lifting_size),
    )
    matched = ldpc.rate_match(encoded.bits, codeblock.metadata)
    llrs = backend.xp.where(matched.bits == 0, 10, -10).astype(backend.xp.int8)
    dematched = ldpc.rate_dematch(llrs, codeblock.metadata, new_data=True)
    decoded = ldpc.decode(
        dematched.llrs,
        DecoderConfig(
            BaseGraph.BG2,
            codeblock.metadata.lifting_size,
            nof_filler_bits=codeblock.metadata.nof_filler_bits,
            max_iterations=1,
            min_iterations=0,
            early_termination=False,
        ),
    )
    significant = 22 * codeblock.metadata.lifting_size - codeblock.metadata.nof_filler_bits
    bits = _host(decoded.bits[:significant])
    np.testing.assert_array_equal(bits[:600], transport_block)
    assert bool(crc_check(bits, "CRC16"))


def test_harq_soft_combining_both_backends():
    ldpc.clear_cache()
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=277,
        nof_filler_bits=28,
    )
    xp = backend.xp
    first = _host(
        ldpc.rate_dematch(xp.ones(277, dtype=xp.int8), metadata, new_data=True).llrs
    )
    np.testing.assert_array_equal(first[252:280], 127)
    combined = ldpc.rate_dematch(xp.full(277, 2, dtype=xp.int8), metadata, new_data=False)
    result = _host(combined.llrs)
    assert combined.combined_with_previous
    np.testing.assert_array_equal(result[:252], 3)
    np.testing.assert_array_equal(result[252:280], 127)
    np.testing.assert_array_equal(result[280:305], 3)


def test_rate_dematch_combines_repeated_buffer_positions_both_backends():
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=1848,
    )
    result = ldpc.rate_dematch(
        backend.xp.ones(1848, dtype=backend.xp.int8),
        metadata,
        new_data=True,
    )
    np.testing.assert_array_equal(_host(result.llrs), np.full(924, 2, dtype=np.int8))


@pytest.mark.parametrize(("mode", "length"), (("repetition", 1848), ("HARQ", 924)))
@pytest.mark.parametrize("value", (1, 60, 61, 64, -64))
def test_rate_dematch_finite_llr_saturation_both_backends(value, mode, length):
    ldpc.clear_cache()
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=length,
        nof_filler_bits=0,
    )
    llrs = backend.xp.full(length, value, dtype=backend.xp.int8)
    result = ldpc.rate_dematch(llrs, metadata, new_data=True)
    if mode == "HARQ":
        result = ldpc.rate_dematch(llrs, metadata, new_data=False)
        assert result.combined_with_previous
    expected = np.full(924, np.clip(2 * value, -120, 120), dtype=np.int8)
    np.testing.assert_array_equal(_host(result.llrs), expected)


def test_rate_dematch_wide_accumulation_and_fixed_markers_both_backends():
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=2772,
        nof_filler_bits=0,
    )
    mixed = np.concatenate(
        (
            np.full(924, 120, dtype=np.int8),
            np.full(924, 120, dtype=np.int8),
            np.full(924, -100, dtype=np.int8),
        )
    )
    result = ldpc.rate_dematch(
        backend.xp.asarray(mixed), metadata, new_data=True
    )
    np.testing.assert_array_equal(_host(result.llrs), np.full(924, 120, dtype=np.int8))

    for value in (127, -127):
        result = ldpc.rate_dematch(
            backend.xp.full(2772, value, dtype=backend.xp.int8),
            metadata,
            new_data=True,
        )
        np.testing.assert_array_equal(_host(result.llrs), np.full(924, value, dtype=np.int8))


def test_early_termination_honors_minimum_iterations_both_backends():
    rng = np.random.default_rng(6122026)
    message = rng.integers(0, 2, size=22 * 128, dtype=np.uint8)
    encoded = ldpc.encode(
        backend.xp.asarray(message),
        EncoderConfig(BaseGraph.BG1, 128),
    ).bits
    result = ldpc.decode(
        backend.xp.where(encoded == 0, 10, -10).astype(backend.xp.int8),
        DecoderConfig(
            BaseGraph.BG1,
            128,
            max_iterations=3,
            min_iterations=2,
            early_termination=True,
        ),
    )
    assert result.success is True
    assert result.iterations >= 2
    np.testing.assert_array_equal(_host(result.bits)[: message.size], message)


def test_public_zero_llr_failure():
    result = ldpc.decode(
        backend.xp.zeros(66 * 2, dtype=backend.xp.int8),
        DecoderConfig(BaseGraph.BG1, 2, max_iterations=1, min_iterations=0, early_termination=False),
    )
    assert result.success is False
    np.testing.assert_array_equal(_host(result.bits), np.ones(44, dtype=np.uint8))
