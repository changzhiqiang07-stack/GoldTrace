"""Read straight, absolute RS-274X outline strokes. No rasterization or routing edits."""

from __future__ import annotations

import re
import struct
import zlib
from io import BytesIO
from collections.abc import Iterator
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from shapely.geometry import Polygon

_GKO_LIMIT = 2 * 1024 * 1024
_ZIP_LIMIT = 32 * 1024 * 1024
_MAX_POINTS = 40_000
_MAX_LOOPS = 128


def _read_layer(data: bytes) -> bytes:
    if not data.startswith(b"PK"):
        if len(data) > _GKO_LIMIT:
            raise ValueError("单个 GKO 板框不能超过 2 MiB。")
        return data
    if len(data) > _ZIP_LIMIT:
        raise ValueError("板框压缩包不能超过 32 MiB。")
    # Bound central directory parsing before constructing ZipInfo objects.
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 65_557))
    if end < 0 or end + 22 > len(data):
        raise ValueError("无法识别板框压缩包。")
    disk, first, local, total, size, offset, comment = struct.unpack_from("<4H2IH", data, end + 4)
    if (disk or first or local != total or not 1 <= total <= 256 or size > 262144
            or offset + size != end or end + 22 + comment != len(data)):
        raise ValueError("请选择普通的单卷 Gerber ZIP，或直接导入 GKO。")
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) != total or sum(i.file_size for i in entries) > 256 * 1024 * 1024:
                raise ValueError("压缩包目录异常或解压后过大。")
            layers = [i for i in entries if i.filename.lower().endswith(".gko")]
            if len(layers) != 1:
                raise ValueError("压缩包内需要且只能有一个 .GKO 板框，请单独选择所需文件。")
            layer = layers[0]
            if (layer.flag_bits & 1 or layer.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                    or not 0 < layer.file_size <= _GKO_LIMIT
                    or layer.file_size > 250 * layer.compress_size):
                raise ValueError("板框文件过大、已加密或压缩格式不支持。")
            # Read only the requested layer, without extracting any path to disk.
            with archive.open(layer) as stream:
                result = stream.read(_GKO_LIMIT + 1)
            if len(result) != layer.file_size:
                raise ValueError("板框文件长度校验失败。")
            return result
    except (BadZipFile, OSError, RuntimeError, UnicodeError, EOFError, zlib.error) as exc:
        raise ValueError("无法读取压缩包中的 GKO，请检查 ZIP 是否损坏。") from exc


def _coordinate(value: str, digits: tuple[int, int], trailing: bool) -> int:
    raw = value.lstrip("+-")
    if len(raw) > sum(digits):
        raise ValueError("板框坐标超出了声明的 Gerber 位数。")
    if trailing:
        raw = raw.ljust(sum(digits), "0")
    return -int(raw) if value.startswith("-") else int(raw)


def _commands(source: str) -> Iterator[str]:
    """Read one instruction at a time, in linear time even on malformed input."""
    cursor = 0
    while cursor < len(source):
        if source[cursor].isspace():
            cursor += 1
            continue
        delimiter = "%" if source[cursor] == "%" else "*"
        end = source.find(delimiter, cursor + 1)
        if end < 0 or end - cursor > 4096:
            raise ValueError("板框指令未结束或过长。")
        yield source[cursor:end + 1]
        cursor = end + 1


def _strokes(source: str) -> tuple[list[tuple[tuple[int, int], tuple[int, int]]], np.ndarray]:
    # Use integer coordinates for endpoint identity. Floating-point rounding
    # must not bridge a gap, even when it is only one Gerber unit wide.
    units = None
    precision = None
    trailing = False
    current = None
    operation = None
    apertures = set()
    selected = None
    segments = []
    finished = False
    for command in _commands(source):
        if finished:
            raise ValueError("板框含有不完整指令或结束标记后存在数据。")
        if re.match(r"G0?4(?:\s|[^0-9])", command):
            continue
        if len(command) > 2048:
            raise ValueError("板框含有过长指令。")
        if command.startswith("%"):
            if not command.endswith("*%") or command.count("*") != 1:
                raise ValueError("不支持多重扩展指令、宏或阵列，请先转换为直线板框。")
            value = command[1:-2]
            fmt = re.fullmatch(r"FS([LT])AX([1-6])([1-7])Y([1-6])([1-7])", value)
            aperture = re.fullmatch(r"ADD(\d{2,4})C,(\d+(?:\.\d*)?|\.\d+)", value)
            if fmt and precision is None and current is None:
                trailing = fmt[1] == "T"
                precision = ((int(fmt[2]), int(fmt[3])), (int(fmt[4]), int(fmt[5])))
            elif value in ("MOMM", "MOIN") and units is None and current is None:
                units = 1.0 if value == "MOMM" else 25.4
            elif aperture and int(aperture[1]) >= 10 and float(aperture[2]) > 0:
                code = int(aperture[1])
                if code in apertures:
                    raise ValueError("Gerber 光圈编号重复。")
                apertures.add(code)
            elif value in ("LPD", "IPPOS", "TD") or value.startswith(("TF.", "TA.", "TO.", "TD.")):
                continue
            else:
                raise ValueError("仅支持绝对坐标、直线和圆形光圈的正片 GKO。")
            continue
        value = command[:-1].strip()
        if value in ("G01", "G1", "G74", "G75", "G90"):
            continue
        if value in ("M02", "M2"):
            finished = True
            continue
        aperture = re.fullmatch(r"(?:G54)?D(\d{2,4})", value)
        if aperture and int(aperture[1]) >= 10:
            selected = int(aperture[1])
            if selected not in apertures:
                raise ValueError("板框选用了未定义光圈。")
            continue
        if value.startswith(("G02", "G03", "G2", "G3")):
            raise ValueError("暂不支持圆弧或填充区域，请将板框转成直线段后导入。")
        if not precision or not units:
            raise ValueError("板框需要声明绝对坐标位数和毫米或英寸单位。")
        point = re.fullmatch(r"(?:G0?1)?(?:X([+-]?\d+))?(?:Y([+-]?\d+))?(?:D0?([12]))?", value)
        if not point or not value:
            raise ValueError("板框含有闪光、变换、增量坐标或其他未支持指令。")
        if point[3]:
            operation = int(point[3])
        if point[1] is None and point[2] is None:
            continue
        if operation is None or (current is None and (point[1] is None or point[2] is None)):
            raise ValueError("首个板框点必须包含完整的 X、Y 坐标和明确的移动指令。")
        target = tuple(_coordinate(point[i + 1], precision[i], trailing)
                       if point[i + 1] is not None else current[i] for i in range(2))
        if operation == 1:
            if current is None or selected is None:
                raise ValueError("绘制板框前请先选择光圈并指定起点。")
            if current == target:
                raise ValueError("板框存在零长度线段。")
            segments.append((current, target))
            if len(segments) > _MAX_POINTS:
                raise ValueError("板框点数过多，请简化到 40000 个点以内。")
        current = target
    if not finished or not segments:
        raise ValueError("板框为空、未结束或格式无法识别。")
    return segments, np.array([units / 10**digits[1] for digits in precision])


def _loops(segments: list[tuple[tuple[int, int], tuple[int, int]]]) -> list[np.ndarray]:
    """Recover contours even if the Gerber writer shuffled individual line segments."""
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, b in segments:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if any(len(edges) != 2 or edges[0] == edges[1] for edges in neighbors.values()):
        raise ValueError("板框未闭合，或含有重叠、分叉线段。")
    loops = []
    for start in list(neighbors):
        if start not in neighbors:
            continue
        previous, current = None, start
        path = []
        while True:
            path.append(current)
            a, b = neighbors.pop(current)
            previous, current = current, b if a == previous else a
            if current == start:
                break
        loops.append(np.asarray(path, np.int64))
        if len(loops) > _MAX_LOOPS:
            raise ValueError("板框环数超过上限。")
    return loops


def _rings(profile: np.ndarray) -> list[np.ndarray]:
    if (not isinstance(profile, np.ndarray) or profile.dtype != np.float64 or profile.ndim != 2
            or profile.shape[1] != 2 or not 3 <= len(profile) <= _MAX_POINTS + _MAX_LOOPS - 1):
        raise ValueError("精确板框的数据格式或点数不正确。")
    separators = np.flatnonzero(np.isnan(profile).all(axis=1))
    if len(separators) >= _MAX_LOOPS or len(profile) - len(separators) > _MAX_POINTS:
        raise ValueError("板框点数或环数超出限制。")
    rings = [profile[start + 1:end] for start, end in
             zip(np.r_[-1, separators], np.r_[separators, len(profile)])]
    if any(len(ring) < 3 or not np.isfinite(ring).all() or (ring < 0).any() or (ring > 10000).any()
           or (ring == np.roll(ring, 1, axis=0)).all(axis=1).any() for ring in rings):
        raise ValueError("精确板框含有无效坐标或不完整轮廓。")
    return rings


def validate_outline(profile: np.ndarray) -> None:
    """Validate a project-supplied float64 profile, including all optional windows."""
    outer, *holes = _rings(profile)
    polygon = Polygon(outer, holes)
    if (not np.all(outer.min(axis=0) == 0) or not polygon.is_valid or polygon.area <= 0
            or not polygon.boundary.is_simple):
        raise ValueError("仅允许单个完整外框，内窗不得交叉、接触、嵌套或越界。")


def outline_size(profile: np.ndarray) -> tuple[float, float]:
    """Original width and height in millimeters for a normalized profile."""
    validate_outline(profile)
    width, height = np.nanmax(profile, axis=0)
    return float(width), float(height)


def outline_polygon(profile: np.ndarray, width_mm: float, allow_cutouts: bool) -> Polygon:
    """Respect the centerline coordinates verbatim, including sub-20 mm² windows."""
    width, _ = outline_size(profile)
    outer, *holes = _rings(profile * (width_mm / width))
    return Polygon(outer, holes if allow_cutouts else [])


def parse_outline(data: bytes) -> np.ndarray:
    """Return the outer contour then windows in top-left mm separated by NaN rows."""
    try:
        source = _read_layer(data).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("请选择 UTF-8 或 ASCII 编码的 GKO 板框。") from exc
    segments, scale = _strokes(source)
    rings = _loops(segments)
    outer = max(rings, key=lambda ring: Polygon(ring).area)
    origin = np.array([outer[:, 0].min(), outer[:, 1].max()])
    scale[1] *= -1
    pieces = [(outer - origin) * scale]
    for ring in rings:
        if ring is not outer:
            pieces.extend((np.full((1, 2), np.nan), (ring - origin) * scale))
    profile = np.round(np.vstack(pieces), 9)
    validate_outline(profile)
    return profile
