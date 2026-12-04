# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-stdlib protobuf wire parser for XProf XSpace and XLA HLO protos.

Eliminates checked-in generated `*_pb2.py` files and external `protobuf`
runtime version coupling while decoding only the fields needed for TPU XProf
op attribution and HLO collective extraction. Unknown fields (including newer
`HloProto.buffer_assignment` extensions) are skipped cleanly at wire level.
"""

from __future__ import annotations

import dataclasses
import enum
import re
import struct
from collections.abc import Callable, Iterator

import dtypes

_UINT64_MASK = (1 << 64) - 1
_INT64_SIGN = 1 << 63

_DTYPE_RE = r'(?:pred|bf16|f16|f32|f64|f4\w*|f8\w*|[su](?:4|8|16|32|64))'
_SHAPE_STR_RE = re.compile(r'^(\w+)\[([\d,]*)\]$')
_OPERAND_SHAPE_RE = re.compile(rf'\b{_DTYPE_RE}\[([\d,]+)\]')
_RESULT_SHAPE_RE = re.compile(rf'=\s*\(?\s*{_DTYPE_RE}\[([\d,]*)\]')


class PrimitiveType(enum.IntEnum):
    """Subset of `xla.PrimitiveType` enum values used in HLO shapes."""

    PRIMITIVE_TYPE_INVALID = 0
    PRED = 1
    S8 = 2
    S16 = 3
    S32 = 4
    S64 = 5
    U8 = 6
    U16 = 7
    U32 = 8
    U64 = 9
    F16 = 10
    F32 = 11
    F64 = 12
    TUPLE = 13
    OPAQUE_TYPE = 14
    C64 = 15
    BF16 = 16
    TOKEN = 17
    C128 = 18
    F8E5M2 = 19
    F8E4M3FN = 20
    S4 = 21
    U4 = 22
    F8E4M3B11FNUZ = 23
    F8E5M2FNUZ = 24
    F8E4M3FNUZ = 25
    S2 = 26
    U2 = 27
    F8E4M3 = 28
    F8E3M4 = 29
    S1 = 30
    U1 = 31
    F4E2M1FN = 32
    F8E8M0FNU = 33
    BUFFER = 34
    F6E3M2FN = 35
    F6E2M3FN = 36


_PRIMITIVE_NAMES: dict[int, str] = {
    int(m): m.name.lower()
    for m in PrimitiveType
}


def primitive_name(element_type: int) -> str:
    """Lowercase XLA primitive dtype name (e.g. `'bf16'`), or `''` if unknown."""
    return _PRIMITIVE_NAMES.get(element_type, '')


def primitive_bytes(element_type: int) -> float:
    """Bytes per element for a `PrimitiveType` enum value (`0.0` if non-data)."""
    name = _PRIMITIVE_NAMES.get(element_type, '')
    if not name or element_type in (
            PrimitiveType.PRIMITIVE_TYPE_INVALID,
            PrimitiveType.TUPLE,
            PrimitiveType.OPAQUE_TYPE,
            PrimitiveType.TOKEN,
            PrimitiveType.BUFFER,
    ):
        return 0.0
    try:
        return dtypes.dtype_bytes(name)
    except KeyError:
        return 0.0


def parse_shape_str(shape: str) -> tuple[str, list[int], int, float]:
    """Parses `'bf16[16,64]'` into `(dtype, dims, numel, bytes)`."""
    m = _SHAPE_STR_RE.match(shape.strip())
    if not m:
        return '', [], 0, 0.0
    dtype = m.group(1).lower()
    try:
        elem_b = dtypes.dtype_bytes(dtype)
    except KeyError:
        elem_b = 0.0
    dims = [int(d) for d in m.group(2).split(',') if d]
    numel = 1
    for d in dims:
        numel *= d
    return dtype, dims, numel, numel * elem_b


def parse_operand_shapes(text: str) -> list[tuple[int, ...]]:
    """Extracts operand tensor dimension tuples from an HLO op text string."""
    m = re.search(r'=\s*\S.*?\s[\w-]+\((.*)', text)
    args = m.group(1) if m else text
    return [
        tuple(int(d) for d in dims.split(','))
        for dims in _OPERAND_SHAPE_RE.findall(args)
    ]


def parse_result_shape(text: str) -> tuple[int, ...]:
    """Extracts the primary result tensor shape from an HLO op text string."""
    m = _RESULT_SHAPE_RE.search(text)
    if not m or not m.group(1):
        return ()
    return tuple(int(d) for d in m.group(1).split(','))


# ---------------------------------------------------------------------------
# Low-level protobuf wire decoding / encoding helpers
# ---------------------------------------------------------------------------


def _as_int64(val: int) -> int:
    val &= _UINT64_MASK
    return val - (1 << 64) if val >= _INT64_SIGN else val


def _read_varint(buf: memoryview, pos: int, limit: int) -> tuple[int, int]:
    """Reads an unsigned protobuf varint, raising `ValueError` if truncated."""
    if pos >= limit:
        raise ValueError('Truncated varint in protobuf wire payload')
    b = buf[pos]
    pos += 1
    if b < 0x80:
        return b, pos
    val = b & 0x7F
    shift = 7
    while True:
        if pos >= limit:
            raise ValueError('Truncated varint in protobuf wire payload')
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if b < 0x80:
            return val, pos
        shift += 7


def _skip_group(buf: memoryview, pos: int, end: int, group_fnum: int) -> int:
    """Skips deprecated proto2 start-group/end-group payloads."""
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fnum, wt = tag >> 3, tag & 7
        if wt == 4 and fnum == group_fnum:
            return pos
        if wt == 0:
            _, pos = _read_varint(buf, pos, end)
        elif wt == 1:
            if pos + 8 > end:
                raise ValueError('Truncated 64-bit protobuf field')
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            if pos + ln > end:
                raise ValueError('Truncated length-delimited protobuf field')
            pos += ln
        elif wt == 3:
            pos = _skip_group(buf, pos, end, fnum)
        elif wt == 5:
            if pos + 4 > end:
                raise ValueError('Truncated 32-bit protobuf field')
            pos += 4
        else:
            raise ValueError(f'Invalid protobuf wire type {wt}')
    return pos


def _iter_fields(
    buf: bytes | memoryview,
    start: int = 0,
    end: int | None = None,
) -> Iterator[tuple[int, int, int | memoryview]]:
    """Yields `(field_number, wire_type, value)` for each field in `buf`."""
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    pos = start
    limit = len(mv) if end is None else end
    while pos < limit:
        tag, pos = _read_varint(mv, pos, limit)
        fnum = tag >> 3
        wt = tag & 7
        if wt == 0:
            val, pos = _read_varint(mv, pos, limit)
            yield fnum, 0, val
        elif wt == 2:
            ln, pos = _read_varint(mv, pos, limit)
            nxt = pos + ln
            if nxt > limit:
                raise ValueError('Truncated length-delimited protobuf field')
            yield fnum, 2, mv[pos:nxt]
            pos = nxt
        elif wt == 1:
            nxt = pos + 8
            if nxt > limit:
                raise ValueError('Truncated 64-bit protobuf field')
            yield fnum, 1, mv[pos:nxt]
            pos = nxt
        elif wt == 5:
            nxt = pos + 4
            if nxt > limit:
                raise ValueError('Truncated 32-bit protobuf field')
            yield fnum, 5, mv[pos:nxt]
            pos = nxt
        elif wt == 3:
            pos = _skip_group(mv, pos, limit, fnum)
        else:
            raise ValueError(f'Unsupported protobuf wire type {wt}')


def _unpack_varints(wt: int,
                    val: int | memoryview,
                    signed: bool = True) -> list[int]:
    """Decodes either an unpacked varint or a packed length-delimited sequence."""
    if wt == 0:
        assert isinstance(val, int)
        return [_as_int64(val) if signed else val]
    if wt != 2:
        return []
    assert isinstance(val, memoryview)
    out: list[int] = []
    pos = 0
    end = len(val)
    while pos < end:
        v, pos = _read_varint(val, pos, end)
        out.append(_as_int64(v) if signed else v)
    return out


def _decode_str(val: int | memoryview) -> str:
    assert isinstance(val, memoryview)
    return bytes(val).decode('utf-8', errors='replace')


def _peek_string_field(buf: memoryview, target_fnum: int) -> str:
    """Fast scan for a single top-level string field without full decoding."""
    for fnum, wt, val in _iter_fields(buf):
        if fnum == target_fnum and wt == 2:
            return _decode_str(val)
    return ''


# ---------------------------------------------------------------------------
# XPlane data structures and wire parsers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class XStat:
    metadata_id: int = 0
    value_kind: str = ''
    double_value: float = 0.0
    uint64_value: int = 0
    int64_value: int = 0
    str_value: str = ''
    bytes_value: bytes = b''
    ref_value: int = 0

    def WhichOneof(self, group: str) -> str | None:  # pylint: disable=invalid-name
        del group
        return self.value_kind or None


@dataclasses.dataclass(slots=True)
class XEvent:
    metadata_id: int = 0
    offset_ps: int = 0
    duration_ps: int = 0


@dataclasses.dataclass(slots=True)
class XEventMetadata:
    id: int = 0
    name: str = ''
    stats: list[XStat] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class XStatMetadata:
    id: int = 0
    name: str = ''


@dataclasses.dataclass(slots=True)
class XLine:
    id: int = 0
    name: str = ''
    display_name: str = ''
    timestamp_ns: int = 0
    events: list[XEvent] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class XPlane:
    id: int = 0
    name: str = ''
    lines: list[XLine] = dataclasses.field(default_factory=list)
    event_metadata: dict[int, XEventMetadata] = dataclasses.field(
        default_factory=dict)
    stat_metadata: dict[int, XStatMetadata] = dataclasses.field(
        default_factory=dict)


@dataclasses.dataclass(slots=True)
class XSpace:
    planes: list[XPlane] = dataclasses.field(default_factory=list)


def _parse_xstat(buf: memoryview) -> XStat:
    st = XStat()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            st.metadata_id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 1:
            st.value_kind = 'double_value'
            st.double_value = struct.unpack('<d',
                                            val)[0]  # type: ignore[arg-type]
        elif fnum == 3 and wt == 0:
            st.value_kind = 'uint64_value'
            st.uint64_value = int(val)  # type: ignore[arg-type]
        elif fnum == 4 and wt == 0:
            st.value_kind = 'int64_value'
            st.int64_value = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 5 and wt == 2:
            st.value_kind = 'str_value'
            st.str_value = _decode_str(val)
        elif fnum == 6 and wt == 2:
            st.value_kind = 'bytes_value'
            st.bytes_value = bytes(val)  # type: ignore[arg-type]
        elif fnum == 7 and wt == 0:
            st.value_kind = 'ref_value'
            st.ref_value = int(val)  # type: ignore[arg-type]
    return st


def _parse_xevent(buf: memoryview) -> XEvent:
    ev = XEvent()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            ev.metadata_id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 0:
            ev.offset_ps = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 3 and wt == 0:
            ev.duration_ps = _as_int64(int(val))  # type: ignore[arg-type]
    return ev


def _parse_xevent_metadata(buf: memoryview) -> XEventMetadata:
    md = XEventMetadata()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            md.id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 2:
            md.name = _decode_str(val)
        elif fnum == 5 and wt == 2:
            md.stats.append(_parse_xstat(val))  # type: ignore[arg-type]
    return md


def _parse_xstat_metadata(buf: memoryview) -> XStatMetadata:
    sm = XStatMetadata()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            sm.id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 2:
            sm.name = _decode_str(val)
    return sm


def _parse_xline(buf: memoryview) -> XLine:
    ln = XLine()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            ln.id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 2:
            ln.name = _decode_str(val)
        elif fnum == 3 and wt == 0:
            ln.timestamp_ns = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 4 and wt == 2:
            ln.events.append(_parse_xevent(val))  # type: ignore[arg-type]
        elif fnum == 11 and wt == 2:
            ln.display_name = _decode_str(val)
    return ln


def _parse_xplane(buf: memoryview) -> XPlane:
    plane = XPlane()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            plane.id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 2:
            plane.name = _decode_str(val)
        elif fnum == 3 and wt == 2:
            plane.lines.append(_parse_xline(val))  # type: ignore[arg-type]
        elif fnum == 4 and wt == 2:
            # map<int64, XEventMetadata>
            key = 0
            emd: XEventMetadata | None = None
            for kfn, kwt, kval in _iter_fields(val):  # type: ignore[arg-type]
                if kfn == 1 and kwt == 0:
                    key = _as_int64(int(kval))  # type: ignore[arg-type]
                elif kfn == 2 and kwt == 2:
                    emd = _parse_xevent_metadata(
                        kval)  # type: ignore[arg-type]
            plane.event_metadata[
                key] = emd if emd is not None else XEventMetadata(id=key)
        elif fnum == 5 and wt == 2:
            # map<int64, XStatMetadata>
            key = 0
            smd: XStatMetadata | None = None
            for kfn, kwt, kval in _iter_fields(val):  # type: ignore[arg-type]
                if kfn == 1 and kwt == 0:
                    key = _as_int64(int(kval))  # type: ignore[arg-type]
                elif kfn == 2 and kwt == 2:
                    smd = _parse_xstat_metadata(kval)  # type: ignore[arg-type]
            plane.stat_metadata[
                key] = smd if smd is not None else XStatMetadata(id=key)
    return plane


def parse_xspace(
    data: bytes,
    *,
    keep_plane: Callable[[str], bool] | None = None,
) -> XSpace:
    """Decodes an `XSpace` protobuf from raw bytes, optionally filtering planes."""
    space = XSpace()
    for fnum, wt, val in _iter_fields(data):
        if fnum == 1 and wt == 2:
            assert isinstance(val, memoryview)
            if keep_plane is not None:
                pname = _peek_string_field(val, 2)
                if not keep_plane(pname):
                    continue
            space.planes.append(_parse_xplane(val))
    return space


# ---------------------------------------------------------------------------
# XLA HLO data structures and wire parsers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class Shape:
    element_type: int = 0
    dimensions: list[int] = dataclasses.field(default_factory=list)
    tuple_shapes: list[Shape] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class OpMetadata:
    op_type: str = ''
    op_name: str = ''
    source_file: str = ''
    source_line: int = 0
    stack_frame_id: int = 0


@dataclasses.dataclass(slots=True)
class Payload:
    value: bytes = b''
    id: int = 0
    has_id: bool = False

    def HasField(self, name: str) -> bool:  # pylint: disable=invalid-name
        if name == 'id':
            return self.has_id
        return False


@dataclasses.dataclass(slots=True)
class ReplicaGroup:
    replica_ids: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class IotaReplicaGroupList:
    num_replica_groups: int = 0
    num_devices_per_group: int = 0


@dataclasses.dataclass(slots=True)
class CollectiveDeviceList:
    replica_groups: list[ReplicaGroup] = dataclasses.field(
        default_factory=list)
    iota_replica_group_list: IotaReplicaGroupList | None = None


@dataclasses.dataclass(slots=True)
class DotDimensionNumbers:
    lhs_contracting_dimensions: list[int] = dataclasses.field(
        default_factory=list)
    rhs_contracting_dimensions: list[int] = dataclasses.field(
        default_factory=list)
    lhs_batch_dimensions: list[int] = dataclasses.field(default_factory=list)
    rhs_batch_dimensions: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class ConvolutionDimensionNumbers:
    input_batch_dimension: int = 0
    input_feature_dimension: int = 0
    input_spatial_dimensions: list[int] = dataclasses.field(
        default_factory=list)
    kernel_input_feature_dimension: int = 0
    kernel_output_feature_dimension: int = 0
    kernel_spatial_dimensions: list[int] = dataclasses.field(
        default_factory=list)
    output_batch_dimension: int = 0
    output_feature_dimension: int = 0
    output_spatial_dimensions: list[int] = dataclasses.field(
        default_factory=list)


@dataclasses.dataclass(slots=True)
class WindowDimension:
    size: int = 0
    stride: int = 0
    padding_low: int = 0
    padding_high: int = 0
    window_dilation: int = 0
    base_dilation: int = 0


@dataclasses.dataclass(slots=True)
class Window:
    dimensions: list[WindowDimension] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class HloInstruction:
    id: int = 0
    name: str = ''
    opcode: str = ''
    shape: Shape = dataclasses.field(default_factory=Shape)
    metadata: OpMetadata = dataclasses.field(default_factory=OpMetadata)
    custom_call_target: str = ''
    operand_ids: list[int] = dataclasses.field(default_factory=list)
    called_computation_ids: list[int] = dataclasses.field(default_factory=list)
    backend_config: bytes = b''
    backend_config_payload: Payload | None = None
    replica_groups: list[ReplicaGroup] = dataclasses.field(
        default_factory=list)
    collective_device_list: CollectiveDeviceList | None = None
    iota_collective_device_list: IotaReplicaGroupList | None = None
    dot_dimension_numbers: DotDimensionNumbers | None = None
    convolution_dimension_numbers: ConvolutionDimensionNumbers | None = None
    window: Window | None = None
    feature_group_count: int = 0
    batch_group_count: int = 0

    def HasField(self, name: str) -> bool:  # pylint: disable=invalid-name
        return getattr(self, name, None) is not None


@dataclasses.dataclass(slots=True)
class HloComputation:
    id: int = 0
    name: str = ''
    instructions: list[HloInstruction] = dataclasses.field(
        default_factory=list)


@dataclasses.dataclass(slots=True)
class InstructionSequence:
    instruction_ids: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class HloSchedule:
    sequences: dict[int, InstructionSequence] = dataclasses.field(
        default_factory=dict)


@dataclasses.dataclass(slots=True)
class FileLocation:
    file_name_id: int = 0
    function_name_id: int = 0
    line: int = 0


@dataclasses.dataclass(slots=True)
class StackFrame:
    file_location_id: int = 0
    parent_frame_id: int = 0


@dataclasses.dataclass(slots=True)
class StackFrameIndex:
    file_names: list[str] = dataclasses.field(default_factory=list)
    function_names: list[str] = dataclasses.field(default_factory=list)
    file_locations: list[FileLocation] = dataclasses.field(
        default_factory=list)
    stack_frames: list[StackFrame] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class HloModule:
    name: str = ''
    entry_computation_id: int = 0
    computations: list[HloComputation] = dataclasses.field(
        default_factory=list)
    schedule: HloSchedule | None = None
    stack_frame_index: StackFrameIndex | None = None
    payloads: list[bytes] = dataclasses.field(default_factory=list)

    def HasField(self, name: str) -> bool:  # pylint: disable=invalid-name
        return getattr(self, name, None) is not None


def _parse_shape(buf: memoryview) -> Shape:
    sh = Shape()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 2 and wt == 0:
            sh.element_type = int(val)  # type: ignore[arg-type]
        elif fnum == 3:
            sh.dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 4 and wt == 2:
            sh.tuple_shapes.append(_parse_shape(val))  # type: ignore[arg-type]
    return sh


def _parse_op_metadata(buf: memoryview) -> OpMetadata:
    md = OpMetadata()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            md.op_type = _decode_str(val)
        elif fnum == 2 and wt == 2:
            md.op_name = _decode_str(val)
        elif fnum == 3 and wt == 2:
            md.source_file = _decode_str(val)
        elif fnum == 4 and wt == 0:
            md.source_line = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 15 and wt == 0:
            md.stack_frame_id = _as_int64(int(val))  # type: ignore[arg-type]
    return md


def _parse_payload(buf: memoryview) -> Payload:
    pl = Payload()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            pl.value = bytes(val)  # type: ignore[arg-type]
        elif fnum == 2 and wt == 0:
            pl.id = _as_int64(int(val))  # type: ignore[arg-type]
            pl.has_id = True
    return pl


def _parse_replica_group(buf: memoryview) -> ReplicaGroup:
    rg = ReplicaGroup()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1:
            rg.replica_ids.extend(_unpack_varints(wt, val))
    return rg


def _parse_iota_replica_group_list(buf: memoryview) -> IotaReplicaGroupList:
    iota = IotaReplicaGroupList()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 0:
            iota.num_replica_groups = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 0:
            iota.num_devices_per_group = _as_int64(
                int(val))  # type: ignore[arg-type]
    return iota


def _parse_collective_device_list(buf: memoryview) -> CollectiveDeviceList:
    cdl = CollectiveDeviceList()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            cdl.replica_groups.append(
                _parse_replica_group(val))  # type: ignore[arg-type]
        elif fnum == 2 and wt == 2:
            cdl.iota_replica_group_list = _parse_iota_replica_group_list(
                val)  # type: ignore[arg-type]
    return cdl


def _parse_dot_dims(buf: memoryview) -> DotDimensionNumbers:
    dn = DotDimensionNumbers()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1:
            dn.lhs_contracting_dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 2:
            dn.rhs_contracting_dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 3:
            dn.lhs_batch_dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 4:
            dn.rhs_batch_dimensions.extend(_unpack_varints(wt, val))
    return dn


def _parse_conv_dims(buf: memoryview) -> ConvolutionDimensionNumbers:
    cn = ConvolutionDimensionNumbers()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 3 and wt == 0:
            cn.kernel_input_feature_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 4 and wt == 0:
            cn.kernel_output_feature_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 6:
            cn.kernel_spatial_dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 7 and wt == 0:
            cn.input_batch_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 8 and wt == 0:
            cn.input_feature_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 9 and wt == 0:
            cn.output_batch_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 10 and wt == 0:
            cn.output_feature_dimension = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 11:
            cn.input_spatial_dimensions.extend(_unpack_varints(wt, val))
        elif fnum == 12:
            cn.output_spatial_dimensions.extend(_unpack_varints(wt, val))
    return cn


def _parse_window(buf: memoryview) -> Window:
    win = Window()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            wd = WindowDimension()
            for dfn, dwt, dval in _iter_fields(val):  # type: ignore[arg-type]
                if dwt != 0:
                    continue
                iv = _as_int64(int(dval))  # type: ignore[arg-type]
                if dfn == 1:
                    wd.size = iv
                elif dfn == 2:
                    wd.stride = iv
                elif dfn == 3:
                    wd.padding_low = iv
                elif dfn == 4:
                    wd.padding_high = iv
                elif dfn == 5:
                    wd.window_dilation = iv
                elif dfn == 6:
                    wd.base_dilation = iv
            win.dimensions.append(wd)
    return win


def _parse_instruction(buf: memoryview) -> HloInstruction:
    inst = HloInstruction()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            inst.name = _decode_str(val)
        elif fnum == 2 and wt == 2:
            inst.opcode = _decode_str(val)
        elif fnum == 3 and wt == 2:
            inst.shape = _parse_shape(val)  # type: ignore[arg-type]
        elif fnum == 7 and wt == 2:
            inst.metadata = _parse_op_metadata(val)  # type: ignore[arg-type]
        elif fnum == 15 and wt == 2:
            inst.window = _parse_window(val)  # type: ignore[arg-type]
        elif fnum == 16 and wt == 2:
            inst.convolution_dimension_numbers = _parse_conv_dims(
                val)  # type: ignore[arg-type]
        elif fnum == 28 and wt == 2:
            inst.custom_call_target = _decode_str(val)
        elif fnum == 30 and wt == 2:
            inst.dot_dimension_numbers = _parse_dot_dims(
                val)  # type: ignore[arg-type]
        elif fnum == 35 and wt == 0:
            inst.id = _as_int64(int(val))  # type: ignore[arg-type]
        elif fnum == 36:
            inst.operand_ids.extend(_unpack_varints(wt, val))
        elif fnum == 38:
            inst.called_computation_ids.extend(_unpack_varints(wt, val))
        elif fnum == 43 and wt == 2:
            inst.backend_config = bytes(val)  # type: ignore[arg-type]
        elif fnum == 49 and wt == 2:
            inst.replica_groups.append(
                _parse_replica_group(val))  # type: ignore[arg-type]
        elif fnum == 50 and wt == 0:
            inst.feature_group_count = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 58 and wt == 0:
            inst.batch_group_count = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 87 and wt == 2:
            inst.collective_device_list = _parse_collective_device_list(
                val)  # type: ignore[arg-type]
        elif fnum == 92 and wt == 2:
            inst.iota_collective_device_list = _parse_iota_replica_group_list(
                val)  # type: ignore[arg-type]
        elif fnum == 99 and wt == 2:
            inst.backend_config_payload = _parse_payload(
                val)  # type: ignore[arg-type]
    return inst


def _parse_computation(buf: memoryview) -> HloComputation:
    comp = HloComputation()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            comp.name = _decode_str(val)
        elif fnum == 2 and wt == 2:
            comp.instructions.append(
                _parse_instruction(val))  # type: ignore[arg-type]
        elif fnum == 5 and wt == 0:
            comp.id = _as_int64(int(val))  # type: ignore[arg-type]
    return comp


def _parse_schedule(buf: memoryview) -> HloSchedule:
    sched = HloSchedule()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            key = 0
            seq = InstructionSequence()
            for kfn, kwt, kval in _iter_fields(val):  # type: ignore[arg-type]
                if kfn == 1 and kwt == 0:
                    key = _as_int64(int(kval))  # type: ignore[arg-type]
                elif kfn == 2 and kwt == 2:
                    for sfn, swt, sval in _iter_fields(
                            kval):  # type: ignore[arg-type]
                        if sfn == 1:
                            seq.instruction_ids.extend(
                                _unpack_varints(swt, sval))
            sched.sequences[key] = seq
    return sched


def _parse_stack_frame_index(buf: memoryview) -> StackFrameIndex:
    sfi = StackFrameIndex()
    for fnum, wt, val in _iter_fields(buf):
        if fnum == 1 and wt == 2:
            sfi.file_names.append(_decode_str(val))
        elif fnum == 2 and wt == 2:
            sfi.function_names.append(_decode_str(val))
        elif fnum == 3 and wt == 2:
            loc = FileLocation()
            for lfn, lwt, lval in _iter_fields(val):  # type: ignore[arg-type]
                if lwt != 0:
                    continue
                iv = _as_int64(int(lval))  # type: ignore[arg-type]
                if lfn == 1:
                    loc.file_name_id = iv
                elif lfn == 2:
                    loc.function_name_id = iv
                elif lfn == 3:
                    loc.line = iv
            sfi.file_locations.append(loc)
        elif fnum == 4 and wt == 2:
            fr = StackFrame()
            for sfn, swt, sval in _iter_fields(val):  # type: ignore[arg-type]
                if swt != 0:
                    continue
                iv = _as_int64(int(sval))  # type: ignore[arg-type]
                if sfn == 1:
                    fr.file_location_id = iv
                elif sfn == 2:
                    fr.parent_frame_id = iv
            sfi.stack_frames.append(fr)
    return sfi


def parse_hlo_module(data: bytes | memoryview) -> HloModule:
    """Decodes an `xla.HloModuleProto` from raw wire bytes."""
    mod = HloModule()
    for fnum, wt, val in _iter_fields(data):
        if fnum == 1 and wt == 2:
            mod.name = _decode_str(val)
        elif fnum == 3 and wt == 2:
            mod.computations.append(
                _parse_computation(val))  # type: ignore[arg-type]
        elif fnum == 6 and wt == 0:
            mod.entry_computation_id = _as_int64(
                int(val))  # type: ignore[arg-type]
        elif fnum == 7 and wt == 2:
            mod.schedule = _parse_schedule(val)  # type: ignore[arg-type]
        elif fnum == 17 and wt == 2:
            mod.stack_frame_index = _parse_stack_frame_index(
                val)  # type: ignore[arg-type]
        elif fnum == 22 and wt == 2:
            mod.payloads.append(bytes(val))  # type: ignore[arg-type]
    return mod


def parse_hlo_proto(data: bytes) -> HloModule:
    """Decodes `HloProto.hlo_module` (wire field 1), skipping other fields."""
    for fnum, wt, val in _iter_fields(data):
        if fnum == 1 and wt == 2:
            assert isinstance(val, memoryview)
            return parse_hlo_module(val)
    raise ValueError('HloProto wire payload missing field 1 (hlo_module)')
