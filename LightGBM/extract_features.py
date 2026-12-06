from contextlib import contextmanager
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from team_features import NAMES, SKIP, feats

NAME = re.compile(r"(?P<visit>.+)_(?:split_(?P<part>[0-4])|join)\.cell$")
UNMON = -1


@contextmanager
def open_cell_archive(path):
    with ZipFile(path) as outer:
        if any(name.endswith(".cell") for name in outer.namelist()):
            yield outer
            return
        members = [entry for entry in outer.infolist() if not entry.is_dir()]
        if len(members) != 1:
            raise ValueError(f"Expected a cell archive or one wrapped ZIP: {path}")
        with tempfile.TemporaryFile() as inner, outer.open(members[0]) as source:
            shutil.copyfileobj(source, inner)
            with ZipFile(inner) as archive:
                yield archive


def load_archive(path, monitored):
    prefix = "mon" if monitored else "unmon"
    meta, vectors = [], []
    with open_cell_archive(path) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename).name
            if entry.is_dir() or not name.endswith(".cell") or name.startswith("._"):
                continue
            match = NAME.fullmatch(name)
            if match is None:
                raise ValueError(f"Unexpected filename: {name}")
            visit, part = match.group("visit", "part")
            label = int(visit.split("-")[0]) if monitored else UNMON
            meta.append((f"{prefix}:{visit}", part, label, entry))
        members = pd.DataFrame([(v, p, y) for v, p, y, _ in meta],
                               columns=["visit_id", "part", "label"])
        check = members.groupby("visit_id").part.agg(
            lambda parts: sorted(parts.dropna()) == list("01234") and parts.isna().sum() == 1)
        if check.empty or not check.all():
            raise ValueError(f"Missing, repeated, or unpaired fragments: {path}")
        rows = []
        for visit, part, label, entry in meta:
            if entry.file_size:
                with archive.open(entry) as stream:
                    packets = np.loadtxt(stream, ndmin=2, encoding="cp949")
                if packets.shape[1] < 2:
                    raise ValueError(f"Expected packet time and direction: {entry.filename}")
                trace = packets[:, 0] * packets[:, 1]
            else:
                trace = np.empty(0)
            values = feats(trace) if len(trace) > SKIP else np.zeros(len(NAMES))
            vectors.append(np.asarray(values, dtype=np.float32))
            rows.append((visit, -1 if part is None else int(part), label, len(trace) <= SKIP))
    frame = pd.DataFrame(np.round(np.stack(vectors), 4), columns=NAMES)
    frame[["visit_id", "part", "label", "all_zero"]] = pd.DataFrame(rows, index=frame.index)
    return frame


