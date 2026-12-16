"""Independent NumPy implementation of the LDPC submodule."""

from __future__ import annotations

from functools import lru_cache
from math import ceil
from typing import Any, Iterable

import numpy as np

from ..crc import crc_bits as public_crc_bits
from ._errors import ContractError
from ._tables import base_graph_rows, lifting_index
from ._types import (
    FILLER_BIT,
    LLR_FINITE_MAX,
    LLR_INFINITY,
    VALID_LIFTING_SIZES,
    BaseGraph,
    CodeBlockMetadata,
    DecodeResult,
    DecoderConfig,
    DematchedCodeBlock,
    EncodedCodeBlock,
    EncoderConfig,
    ModulationScheme,
    RateMatchedCodeBlock,
    RxCodeBlock,
    SegmenterConfig,
    SegmentationResult,
    TransmitCodeBlock,
)

_BG_PARAMETERS = {
    BaseGraph.BG1: {"K": 22, "M": 46, "N_full": 68, "N_short": 66},
    BaseGraph.BG2: {"K": 10, "M": 42, "N_full": 52, "N_short": 50},
}
_RV_SHIFT_FACTOR = {
    BaseGraph.BG1: (0, 17, 33, 56),
    BaseGraph.BG2: (0, 13, 25, 43),
}


def compute_tb_crc_bits(tbs: int) -> int:
    return 16 if tbs <= 3824 else 24


def compute_nof_codeblocks(tbs: int, base_graph: BaseGraph) -> int:
    total_bits = tbs + compute_tb_crc_bits(tbs)
    maximum = 8448 if base_graph is BaseGraph.BG1 else 3840
    if total_bits <= maximum:
        return 1
    return ceil(total_bits / (maximum - 24))


def compute_lifting_size(tbs: int, base_graph: BaseGraph, nof_segments: int) -> int:
    total_bits = tbs + compute_tb_crc_bits(tbs)
    reference_length = 22
    if base_graph is BaseGraph.BG2:
        if total_bits > 640:
            reference_length = 10
        elif total_bits > 560:
            reference_length = 9
        elif total_bits > 192:
            reference_length = 8
        else:
            reference_length = 6
    total_reference_length = nof_segments * reference_length
    tb_bits_out = total_bits + (24 * nof_segments if nof_segments > 1 else 0)
    for lifting_size in VALID_LIFTING_SIZES:
        if lifting_size * total_reference_length >= tb_bits_out:
            return lifting_size
    raise ContractError(f"no valid lifting size for TBS={tbs}, BG={base_graph.name}")


def _as_bit_array(bits: Iterable[int]) -> np.ndarray:
    array = np.asarray(bits)
    if array.ndim != 1 or array.size == 0:
        raise ContractError("bits must be a non-empty one-dimensional array")
    if not np.all(np.isin(array, (0, 1, FILLER_BIT))):
        raise ContractError("bits may only contain 0, 1, or FILLER_BIT (254)")
    return array.astype(np.uint8, copy=True)


def _crc_bits(bits: np.ndarray, crc_type: str) -> np.ndarray:
    return np.asarray(public_crc_bits(bits, crc_type, xp=np), dtype=np.uint8)


def _qm(modulation: ModulationScheme) -> int:
    return modulation.q_m


def _metadata(
    base_graph: BaseGraph,
    lifting_size: int,
    config: SegmenterConfig,
    cw_length: int,
    rm_length: int,
    cw_offset: int,
    nof_filler_bits: int,
    nof_crc_bits: int,
) -> CodeBlockMetadata:
    parameters = _BG_PARAMETERS[base_graph]
    return CodeBlockMetadata(
        base_graph=base_graph,
        lifting_size=lifting_size,
        rv=config.rv,
        modulation=config.modulation,
        nref=config.nref,
        cw_length=cw_length,
        full_length=parameters["N_short"] * lifting_size,
        rm_length=rm_length,
        nof_filler_bits=nof_filler_bits,
        cw_offset=cw_offset,
        nof_crc_bits=nof_crc_bits,
    )


def _encode_codeblock(bits: np.ndarray, base_graph: BaseGraph, lifting_size: int) -> np.ndarray:
    """Encode one codeblock using the official lifted base graph."""

    parameters = _BG_PARAMETERS[base_graph]
    k = parameters["K"]
    m = parameters["M"]
    n_full = parameters["N_full"]
    z = lifting_size
    matrix = np.asarray(base_graph_rows(int(base_graph), z), dtype=np.int16)
    shifts = np.where(matrix >= 0, matrix % z, -1).astype(np.int16)
    offsets = np.arange(z, dtype=np.int32)
    codeblock = np.zeros(n_full * z, dtype=np.uint8)
    codeblock[: bits.size] = bits
    message = codeblock[: k * z].reshape(k, z)
    auxiliary = np.zeros((4, z), dtype=np.uint8)

    for check_node in range(4):
        nodes = np.flatnonzero(shifts[check_node] >= 0)
        nodes = nodes[nodes < k]
        if nodes.size:
            edge_shifts = shifts[check_node, nodes].astype(np.int32)[:, None]
            rotated = message[
                nodes[:, None],
                (offsets[None, :] + edge_shifts) % z,
            ]
            auxiliary[check_node] = np.bitwise_xor.reduce(rotated, axis=0)

    if base_graph is BaseGraph.BG1:
        if lifting_index()[z] == 6:
            source = (offsets - 105) % z
            parity0 = auxiliary[0][source] ^ auxiliary[1][source] ^ auxiliary[2][source] ^ auxiliary[3][source]
            parity1 = auxiliary[0] ^ parity0
            parity3 = auxiliary[3] ^ parity0
            parity2 = auxiliary[2] ^ parity3
        else:
            parity0 = auxiliary[0] ^ auxiliary[1] ^ auxiliary[2] ^ auxiliary[3]
            parity1 = auxiliary[0] ^ np.roll(parity0, -1)
            parity3 = auxiliary[3] ^ np.roll(parity0, -1)
            parity2 = auxiliary[2] ^ parity3
    else:
        if lifting_index()[z] in (3, 7):
            parity0 = auxiliary[0] ^ auxiliary[1] ^ auxiliary[2] ^ auxiliary[3]
            parity0_next = np.roll(parity0, -1)
            parity1 = auxiliary[0] ^ parity0_next
            parity2 = auxiliary[1] ^ parity1
            parity3 = auxiliary[3] ^ parity0_next
        else:
            source = (offsets - 1) % z
            parity0 = auxiliary[0][source] ^ auxiliary[1][source] ^ auxiliary[2][source] ^ auxiliary[3][source]
            parity1 = auxiliary[0] ^ parity0
            parity2 = auxiliary[1] ^ parity1
            parity3 = auxiliary[3] ^ parity0
    for index, parity in enumerate((parity0, parity1, parity2, parity3)):
        start = (k + index) * z
        codeblock[start : start + z] = parity

    full_matrix = codeblock.reshape(n_full, z)
    for check_node in range(4, m):
        nodes = np.flatnonzero(shifts[check_node] >= 0)
        systematic_nodes = nodes[nodes < k]
        parity_nodes = nodes[(nodes >= k) & (nodes < k + 4)]
        accumulator = np.zeros(z, dtype=np.uint8)
        for selected in (systematic_nodes, parity_nodes):
            if selected.size:
                edge_shifts = shifts[check_node, selected].astype(np.int32)[:, None]
                rotated = full_matrix[
                    selected[:, None],
                    (offsets[None, :] + edge_shifts) % z,
                ]
                accumulator ^= np.bitwise_xor.reduce(rotated, axis=0)
        start = (k + check_node) * z
        codeblock[start : start + z] = accumulator
    return codeblock[2 * z :].copy()


class _NumpyBackend:
    """Internal NumPy implementation selected by the public backend switch."""

    backend_name = "numpy"
    device_name = "cpu"

    def __init__(self):
        self._harq_buffers: dict[tuple[Any, ...], np.ndarray] = {}

    def clear_cache(self) -> None:
        self._harq_buffers.clear()

    def segment_tx(self, transport_block: Any, config: SegmenterConfig) -> SegmentationResult:
        tb = _as_bit_array(transport_block)
        if np.any(tb == FILLER_BIT):
            raise ContractError("transport_block must not contain filler markers")

        base_graph = BaseGraph(config.base_graph)
        tbs = int(tb.size)
        tb_crc_length = compute_tb_crc_bits(tbs)
        nof_segments = compute_nof_codeblocks(tbs, base_graph)
        lifting_size = compute_lifting_size(tbs, base_graph, nof_segments)
        parameters = _BG_PARAMETERS[base_graph]
        segment_length = parameters["K"] * lifting_size

        tb_and_crc_length = tbs + tb_crc_length
        tb_bits_out = tb_and_crc_length + (nof_segments * 24 if nof_segments > 1 else 0)
        cb_crc_length = 24 if nof_segments > 1 else 0
        cb_info_bits = ceil(tb_bits_out / nof_segments) - cb_crc_length
        zero_pad = (cb_info_bits + cb_crc_length) * nof_segments - tb_bits_out
        nof_filler_bits = segment_length - cb_info_bits - cb_crc_length

        if config.nof_ch_symbols % config.nof_layers:
            raise ContractError("nof_ch_symbols must be divisible by nof_layers")
        symbols_per_layer = config.nof_ch_symbols // config.nof_layers
        nof_short_segments = nof_segments - (symbols_per_layer % nof_segments)
        cw_length = config.nof_ch_symbols * _qm(config.modulation)

        tb_crc = (
            _crc_bits(tb, "CRC16")
            if tb_crc_length == 16
            else _crc_bits(tb, "CRC24A")
        )

        codeblocks: list[TransmitCodeBlock] = []
        cw_offset = 0
        tb_offset = 0
        for index in range(nof_segments):
            last = index == nof_segments - 1
            used_bits = cb_info_bits
            if last:
                used_bits -= tb_crc_length + zero_pad

            pieces = [tb[tb_offset : tb_offset + used_bits]]
            tb_offset += used_bits
            if last:
                pieces.append(tb_crc)
                if zero_pad:
                    pieces.append(np.zeros(zero_pad, dtype=np.uint8))

            codeblock = np.concatenate(pieces)
            if cb_crc_length:
                codeblock = np.concatenate(
                    [codeblock, _crc_bits(codeblock, "CRC24B")]
                )
            if codeblock.size + nof_filler_bits != segment_length:
                raise RuntimeError(
                    f"invalid segmented length: {codeblock.size} + {nof_filler_bits} "
                    f"!= {segment_length}"
                )
            codeblock = np.concatenate(
                [codeblock, np.full(nof_filler_bits, FILLER_BIT, dtype=np.uint8)]
            )

            if index < nof_short_segments:
                symbols_per_segment = symbols_per_layer // nof_segments
            else:
                symbols_per_segment = ceil(symbols_per_layer / nof_segments)
            rm_length = symbols_per_segment * config.nof_layers * _qm(config.modulation)
            metadata = _metadata(
                base_graph,
                lifting_size,
                config,
                cw_length,
                rm_length,
                cw_offset,
                nof_filler_bits,
                tb_crc_length if nof_segments == 1 else cb_crc_length,
            )
            codeblocks.append(TransmitCodeBlock(bits=codeblock, metadata=metadata))
            cw_offset += rm_length

        if tb_offset + tb_crc_length != tb_and_crc_length or cw_offset != cw_length:
            raise RuntimeError("segmentation offset invariants failed")

        return SegmentationResult(
            codeblocks=tuple(codeblocks),
            tb_crc_bits=tb_crc_length,
            zero_pad_bits=zero_pad,
            segment_length=segment_length,
            cw_length=cw_length,
        )

    def segment_rx(
        self, codeword_llrs: Any, tbs: int, config: SegmenterConfig
    ) -> tuple[RxCodeBlock, ...]:
        llrs = np.asarray(codeword_llrs)
        expected = config.nof_ch_symbols * _qm(config.modulation)
        if llrs.ndim != 1 or llrs.size != expected:
            raise ContractError(
                f"codeword LLR count must be {expected}, got shape {llrs.shape}"
            )

        base_graph = BaseGraph(config.base_graph)
        nof_segments = compute_nof_codeblocks(tbs, base_graph)
        lifting_size = compute_lifting_size(tbs, base_graph, nof_segments)
        parameters = _BG_PARAMETERS[base_graph]
        segment_length = parameters["K"] * lifting_size
        tb_crc_length = compute_tb_crc_bits(tbs)
        tb_bits_out = tbs + tb_crc_length + (24 * nof_segments if nof_segments > 1 else 0)
        cb_crc_length = 24 if nof_segments > 1 else 0
        cb_info_bits = ceil(tb_bits_out / nof_segments) - cb_crc_length
        nof_filler_bits = segment_length - cb_info_bits - cb_crc_length
        symbols_per_layer = config.nof_ch_symbols // config.nof_layers
        nof_short_segments = nof_segments - (symbols_per_layer % nof_segments)

        result: list[RxCodeBlock] = []
        cw_offset = 0
        for index in range(nof_segments):
            if index < nof_short_segments:
                symbols_per_segment = symbols_per_layer // nof_segments
            else:
                symbols_per_segment = ceil(symbols_per_layer / nof_segments)
            rm_length = symbols_per_segment * config.nof_layers * _qm(config.modulation)
            metadata = _metadata(
                base_graph,
                lifting_size,
                config,
                llrs.size,
                rm_length,
                cw_offset,
                nof_filler_bits,
                tb_crc_length if nof_segments == 1 else cb_crc_length,
            )
            result.append(RxCodeBlock(llrs=llrs[cw_offset : cw_offset + rm_length], metadata=metadata))
            cw_offset += rm_length
        return tuple(result)

    def encode(self, codeblock_bits: Any, config: EncoderConfig) -> EncodedCodeBlock:
        bits = _as_bit_array(codeblock_bits)
        base_graph = BaseGraph(config.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        expected_input = parameters["K"] * config.lifting_size
        if bits.size != expected_input:
            raise ContractError(
                f"encoder input length must be {expected_input}, got {bits.size}"
            )
        bits[bits == FILLER_BIT] = 0
        encoded = _encode_codeblock(bits, base_graph, config.lifting_size)
        metadata = CodeBlockMetadata(
            base_graph=base_graph,
            lifting_size=config.lifting_size,
            nref=config.nref,
            full_length=encoded.size,
            nof_crc_bits=0,
        )
        return EncodedCodeBlock(bits=encoded, metadata=metadata)

    def rate_match(self, encoded_bits: Any, metadata: CodeBlockMetadata) -> RateMatchedCodeBlock:
        codeblock = _as_bit_array(encoded_bits)
        base_graph = BaseGraph(metadata.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        block_length = int(codeblock.size)
        if block_length % parameters["N_short"] != 0:
            raise ContractError("encoded codeblock length does not identify a valid BG")
        lifting_size = block_length // parameters["N_short"]
        if metadata.lifting_size != lifting_size:
            raise ContractError("metadata lifting size does not match encoded codeblock")

        buffer_length = (
            min(metadata.nref, block_length) if metadata.nref > 0 else block_length
        )
        nof_systematic_bits = (parameters["K"] - 2) * lifting_size
        filler_start = nof_systematic_bits - metadata.nof_filler_bits
        filler_stop = nof_systematic_bits
        shift_k0 = (
            int(
                np.floor(
                    _RV_SHIFT_FACTOR[base_graph][metadata.rv]
                    * buffer_length
                    / block_length
                )
            )
            * lifting_size
        )

        q_m = _qm(metadata.modulation)
        if metadata.rm_length % q_m:
            raise ContractError("rate-matched length must be divisible by Qm")

        selected = np.empty(metadata.rm_length, dtype=np.uint8)
        output_index = 0
        input_index = shift_k0
        while output_index < metadata.rm_length:
            if filler_start <= input_index < filler_stop:
                input_index = filler_stop
            chunk_stop = buffer_length
            if filler_start <= input_index < filler_stop:
                chunk_stop = filler_start
            elif input_index < filler_start:
                chunk_stop = filler_start
            count = min(
                chunk_stop - input_index,
                metadata.rm_length - output_index,
            )
            if count <= 0:
                input_index = filler_stop % buffer_length
                continue
            selected[output_index : output_index + count] = codeblock[
                input_index : input_index + count
            ]
            output_index += count
            input_index = (input_index + count) % buffer_length

        symbols = metadata.rm_length // q_m
        interleaved = selected.reshape(q_m, symbols).T.reshape(-1)
        return RateMatchedCodeBlock(
            bits=interleaved,
            metadata=metadata,
            buffer_start_index=shift_k0,
        )

    def rate_dematch(
        self,
        rate_matched_llrs: Any,
        metadata: CodeBlockMetadata,
        *,
        new_data: bool = True,
    ) -> DematchedCodeBlock:
        input_llrs = np.asarray(rate_matched_llrs, dtype=np.int16)
        if input_llrs.ndim != 1:
            raise ContractError("rate-matched LLRs must be one-dimensional")
        base_graph = BaseGraph(metadata.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        block_length = metadata.full_length
        if block_length % parameters["N_short"]:
            raise ContractError("metadata full_length does not identify a valid BG")
        lifting_size = block_length // parameters["N_short"]
        buffer_length = (
            min(metadata.nref, block_length) if metadata.nref > 0 else block_length
        )
        q_m = _qm(metadata.modulation)
        symbols = input_llrs.size // q_m
        if symbols * q_m != input_llrs.size:
            raise ContractError("rate-matched LLR count must be divisible by Qm")
        deinterleaved = input_llrs.reshape(symbols, q_m).T.reshape(-1)

        key = (
            metadata.base_graph,
            metadata.lifting_size,
            metadata.rv,
            metadata.modulation,
            metadata.nref,
            metadata.full_length,
            metadata.cw_offset,
        )
        previous = None if new_data else self._harq_buffers.get(key)
        finite = np.zeros(block_length, dtype=np.int32)
        markers = np.zeros(block_length, dtype=np.int32)
        if previous is not None:
            previous_i16 = previous.astype(np.int16)
            previous_markers = np.abs(previous_i16) == LLR_INFINITY
            finite += np.where(previous_markers, 0, previous_i16).astype(np.int32)
            markers += np.where(
                previous_i16 == LLR_INFINITY,
                1,
                np.where(previous_i16 == -LLR_INFINITY, -1, 0),
            )
        nof_systematic_bits = (parameters["K"] - 2) * lifting_size
        nof_info_bits = nof_systematic_bits - metadata.nof_filler_bits
        shift_k0 = (
            int(
                np.floor(
                    _RV_SHIFT_FACTOR[base_graph][metadata.rv]
                    * buffer_length
                    / block_length
                )
            )
            * lifting_size
        )

        indices = np.empty(deinterleaved.size, dtype=np.int32)
        source_offset = 0
        tmp_index = shift_k0
        while source_offset < deinterleaved.size:
            if nof_info_bits <= tmp_index < nof_systematic_bits:
                tmp_index = nof_systematic_bits
            chunk_stop = nof_info_bits if tmp_index < nof_info_bits else buffer_length
            count = min(chunk_stop - tmp_index, deinterleaved.size - source_offset)
            if count <= 0:
                tmp_index = nof_systematic_bits % buffer_length
                continue
            indices[source_offset : source_offset + count] = (
                tmp_index + np.arange(count, dtype=np.int32)
            ) % buffer_length
            tmp_index = (tmp_index + count) % buffer_length
            source_offset += count

        contributions = deinterleaved.astype(np.int32)
        is_marker = np.abs(contributions) == LLR_INFINITY
        marker_sign = np.where(contributions > 0, 1, -1) * is_marker
        np.add.at(markers, indices, marker_sign)
        np.add.at(finite, indices, np.where(is_marker, 0, contributions))

        output = np.clip(finite, -LLR_FINITE_MAX, LLR_FINITE_MAX).astype(np.int8)
        fixed = np.where(
            markers > 0,
            LLR_INFINITY,
            np.where(markers < 0, -LLR_INFINITY, 0),
        )
        output = np.where(markers != 0, fixed, output).astype(np.int8)
        output[nof_info_bits:nof_systematic_bits] = LLR_INFINITY
        self._harq_buffers[key] = output.copy()
        return DematchedCodeBlock(
            llrs=output,
            metadata=metadata,
            combined_with_previous=not new_data,
        )

    def decode(self, codeword_llrs: Any, config: DecoderConfig) -> DecodeResult:
        llrs = np.asarray(codeword_llrs, dtype=np.int32)
        if llrs.ndim != 1 or llrs.size == 0:
            raise ContractError("codeword LLRs must be a non-empty vector")
        base_graph = BaseGraph(config.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        z = config.lifting_size
        k = parameters["K"]
        n_full = parameters["N_full"]
        nof_check_nodes = parameters["M"]

        soft = np.zeros((n_full, z), dtype=np.int32)
        clamped = np.clip(llrs, -64, 64)
        full_nodes = llrs.size // z
        copied = min(full_nodes * z, (n_full - 2) * z)
        if copied:
            soft[2 : 2 + copied // z] = clamped[:copied].reshape(-1, z)
        tail = copied % z
        if tail:
            soft[2 + copied // z, :tail] = clamped[copied - tail : copied]

        minimum_codeblock_length = k * z + 4 * z
        codeblock_length = max(llrs.size + 2 * z, minimum_codeblock_length)
        if codeblock_length % z:
            codeblock_length = ceil(codeblock_length / z) * z
        nof_layers = min(codeblock_length // z - k, nof_check_nodes)
        matrix = _bg_matrix(base_graph, z)
        high_rate_nodes = k + 4

        converged = False
        for iteration in range(config.max_iterations):
            for check_node in range(nof_layers):
                connected = [
                    node
                    for node in np.flatnonzero(matrix[check_node] >= 0).tolist()
                ]
                if not connected:
                    continue

                # Isolate extension messages as in srsRAN: all extension edges use
                # one scratch slot while updating a layer.
                edge_v2c: list[np.ndarray] = []
                edge_c2v: list[np.ndarray] = []
                for var_node in connected:
                    base_node = min(var_node, high_rate_nodes)
                    c2v = np.zeros(z, dtype=np.int32)
                    c2v[:] = 0
                    v2c = soft[var_node].copy()
                    edge_v2c.append(v2c)
                    edge_c2v.append(c2v)

                degree = len(connected)
                min_one = np.full(z, LLR_INFINITY, dtype=np.int32)
                min_two = np.full(z, LLR_INFINITY, dtype=np.int32)
                min_index = np.zeros(z, dtype=np.int32)
                sign_product = np.zeros(z, dtype=np.uint8)
                rotated_messages: list[np.ndarray] = []
                for edge_index, (var_node, v2c) in enumerate(zip(connected, edge_v2c)):
                    shift = int(matrix[check_node, var_node]) % z
                    rotated = v2c[(np.arange(z) + shift) % z]
                    rotated_messages.append(rotated)
                    absolute = np.abs(rotated)
                    is_min = absolute < min_one
                    new_second = np.where(is_min, min_one, absolute)
                    second_update = absolute < min_two
                    min_two = np.where(second_update, new_second, min_two)
                    min_one = np.where(is_min, absolute, min_one)
                    min_index = np.where(is_min, edge_index, min_index)
                    sign_product ^= (rotated < 0).astype(np.uint8)

                for edge_index, (var_node, v2c) in enumerate(zip(connected, edge_v2c)):
                    shift = int(matrix[check_node, var_node]) % z
                    base_index = min(var_node, high_rate_nodes)
                    tmp_index = (np.arange(z) + z - shift) % z
                    value = np.where(
                        min_index[tmp_index] != edge_index,
                        min_one[tmp_index],
                        min_two[tmp_index],
                    )
                    value = np.where(
                        np.isinf(value),
                        LLR_FINITE_MAX,
                        np.round(0.8 * value),
                    ).astype(np.int32)
                    final_sign = sign_product[tmp_index] ^ (v2c < 0).astype(np.uint8)
                    edge_c2v[edge_index][:] = np.where(final_sign == 0, value, -value)

                for var_node, v2c, c2v in zip(connected, edge_v2c, edge_c2v):
                    combined = v2c + c2v
                    soft[var_node] = np.where(
                        combined > LLR_FINITE_MAX,
                        LLR_INFINITY,
                        np.where(
                            combined < -LLR_FINITE_MAX,
                            -LLR_INFINITY,
                            combined,
                        ),
                    )

            # A cheap and exact convergence check for the shortened code.
            syndrome = _syndrome(soft, matrix, nof_layers, z)
            converged = bool(np.all(syndrome == 0))
            hard = (soft[:k].reshape(-1) <= 0).astype(np.uint8)
            if converged and config.early_termination and iteration + 1 >= config.min_iterations:
                return DecodeResult(
                    bits=hard,
                    success=True,
                    converged=True,
                    iterations=iteration + 1,
                    crc_ok=None,
                )

        return DecodeResult(
            bits=hard,
            success=converged,
            converged=converged,
            iterations=config.max_iterations,
            crc_ok=None,
        )

    def decode_batch(
        self, codeword_llrs: Any, config: DecoderConfig
    ) -> tuple[DecodeResult, ...]:
        llrs = np.asarray(codeword_llrs)
        if llrs.ndim == 1:
            llrs = llrs[None, :]
        if llrs.ndim != 2 or llrs.shape[0] == 0 or llrs.shape[1] == 0:
            raise ContractError("batched LLRs must have shape [batch, length]")
        return tuple(self.decode(row, config) for row in llrs)


@lru_cache(maxsize=102)
def _bg_matrix(base_graph: BaseGraph, lifting_size: int) -> np.ndarray:
    try:
        rows = base_graph_rows(int(base_graph), lifting_size)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    return np.asarray(rows, dtype=np.int16)


def _syndrome(
    soft: np.ndarray,
    matrix: np.ndarray,
    nof_layers: int,
    lifting_size: int,
) -> np.ndarray:
    hard = (soft <= 0).astype(np.uint8)
    syndrome = []
    for check_node in range(nof_layers):
        values = np.zeros(lifting_size, dtype=np.uint8)
        for var_node in np.flatnonzero(matrix[check_node] >= 0):
            shift = int(matrix[check_node, var_node]) % lifting_size
            values ^= hard[var_node][(np.arange(lifting_size) + shift) % lifting_size]
        syndrome.append(np.any(values))
    return np.asarray(syndrome, dtype=np.uint8)
