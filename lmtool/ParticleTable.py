'''The particles of an image that lmtool knows, and what it has fitted.'''

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from qtpy.QtCore import (QAbstractTableModel, QModelIndex, Qt,
                         Signal)

_ROOT = QModelIndex()    # the parent of the rows of a table
# what a view passes for a checked box: the enumerations of PyQt6 have a
# value, those of PyQt5 are integers
_CHECKED = getattr(Qt.CheckState.Checked, 'value', Qt.CheckState.Checked)


def radius_of(bbox: tuple, low: int = 30, high: int = 250) -> int:
    '''Radius of the region of interest for a bounding box, in pixels.'''
    _, width, height = bbox
    return int(np.clip(max(width, height) // 2, low, high))


class ParticleTable(QAbstractTableModel):
    '''Table of the particles in an image: where, whether to use, the result.

    A particle is either found by the localizer or added by hand, from the
    region of interest.  It can be left out (its check box) and, once the user
    has estimated or fitted it, it carries the parameters and the result.  The
    table is the model of the view in the Particles tab; it holds no widgets.

    Rows are numbered from zero.  One row at a time is the current one, the
    particle that the region of interest is on.
    '''

    #: Emitted with the row of the current particle, or -1 for none.
    currentChanged = Signal(int)

    COLUMNS = ('', 'x_p', 'y_p', 'source', 'status', 'z_p', 'a_p', 'n_p',
               'chi2', 'confidence')

    #: The parameters that an estimate gives, and that the table shows.  A
    #: table for another kind of particle names its own, and its columns.
    ESTIMATED = ('z_p', 'a_p', 'n_p')

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[dict] = []
        self._current = -1

    # ------------------------------------------------------------------
    # the Qt model
    # ------------------------------------------------------------------

    def rowCount(self, parent: QModelIndex = _ROOT) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = _ROOT) -> int:
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(self,
                   section: int,
                   orientation: Qt.Orientation,
                   role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if (role == Qt.ItemDataRole.DisplayRole
                and orientation == Qt.Orientation.Horizontal):
            return self.COLUMNS[section].replace('chi2', 'χ²')
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        flags = (Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        if index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def data(self,
             index: QModelIndex,
             role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, column = self._rows[index.row()], index.column()
        if column == 0:
            if role == Qt.ItemDataRole.CheckStateRole:
                return (Qt.CheckState.Checked if row['include']
                        else Qt.CheckState.Unchecked)
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight
                       | Qt.AlignmentFlag.AlignVCenter)
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        name = self.COLUMNS[column]
        if name in ('x_p', 'y_p'):
            return f'{self._position(row)[name == "y_p"]:.1f}'
        if name in ('source', 'status'):
            return row[name]
        if name == 'confidence':
            confidence = row['confidence']
            return '' if confidence is None else f'{confidence:.2f}'
        if name in self.ESTIMATED:
            properties = row['properties'] or row['estimate']
            if properties is None:
                return ''
            return f'{properties[name]:.{3 if name != "z_p" else 1}f}'
        result = row['result']
        return '' if result is None else f'{result["redchi"]:.2f}'

    def setData(self,
                index: QModelIndex,
                value: Any,
                role: int = Qt.ItemDataRole.EditRole) -> bool:
        if index.column() == 0 and role == Qt.ItemDataRole.CheckStateRole:
            self._rows[index.row()]['include'] = (
                value == _CHECKED or value == Qt.CheckState.Checked)
            self.dataChanged.emit(index, index, [role])
            return True
        return False

    # ------------------------------------------------------------------
    # the particles
    # ------------------------------------------------------------------

    @staticmethod
    def _position(row: dict) -> tuple[float, float]:
        result = row['result']
        if result is not None:
            return float(result['x_p']), float(result['y_p'])
        return row['x_p'], row['y_p']

    @property
    def count(self) -> int:
        '''Number of particles.'''
        return len(self._rows)

    @property
    def current(self) -> int:
        '''Row of the current particle, or -1.'''
        return self._current

    def setCurrent(self, row: int) -> None:
        '''Make a particle the current one.'''
        row = row if 0 <= row < len(self._rows) else -1
        if row != self._current:
            self._current = row
            self.currentChanged.emit(row)

    def entry(self, row: int) -> dict:
        '''A copy of what the table holds about a particle.

        Keys: ``x_p``, ``y_p``, ``radius``, ``source``, ``include``,
        ``status``, ``properties``, ``result``, ``metadata``, and what the
        detector said: ``estimate`` (``z_p``, ``a_p`` and ``n_p``) and
        ``confidence``, each None if it did not say.
        '''
        return dict(self._rows[row])

    def position(self, row: int) -> tuple[float, float]:
        '''Where the particle is: the fit if there is one, else where it was
        found.'''
        return self._position(self._rows[row])

    def clear(self) -> None:
        '''Forget every particle.'''
        self.beginResetModel()
        self._rows = []
        self._current = -1
        self.endResetModel()
        self.currentChanged.emit(-1)

    def setFound(self, candidates: pd.DataFrame) -> None:
        '''Replace the particles that the localizer found.

        Particles that were added by hand stay.  A detector that estimates
        the particles, as CATCH does, gives the columns ``z_p``, ``a_p`` and
        ``n_p``, and ``confidence``; they are kept with each particle.
        '''
        added = [row for row in self._rows if row['source'] == 'added']
        self.beginResetModel()
        found = zip(candidates['x_p'],
                    candidates['y_p'],
                    candidates['bbox'],
                    strict=True)
        rows = [self._new(x_p, y_p, radius_of(bbox), 'found')
                for x_p, y_p, bbox in found]
        names = self.ESTIMATED
        if set(names) <= set(candidates.columns):
            values = candidates[list(names)].to_numpy(float)
            for row, estimate in zip(rows, values, strict=True):
                if np.isfinite(estimate).all():
                    row['estimate'] = dict(zip(names,
                                               estimate.tolist(),
                                               strict=True))
                    row['status'] = 'estimated'
        if 'confidence' in candidates:
            confidences = candidates['confidence'].to_numpy(float)
            for row, confidence in zip(rows,
                                       confidences.tolist(),
                                       strict=True):
                row['confidence'] = confidence
        self._rows = rows + added
        self._current = -1
        self.endResetModel()
        self.currentChanged.emit(-1)

    def add(self, x_p: float,
            y_p: float,
            radius: int,
            source: str = 'added') -> int:
        '''Add a particle; returns its row.'''
        row = len(self._rows)
        self.beginInsertRows(QModelIndex(), row, row)
        self._rows.append(self._new(x_p, y_p, radius, source))
        self.endInsertRows()
        return row

    def remove(self, row: int) -> None:
        '''Remove a particle.'''
        if not 0 <= row < len(self._rows):
            return
        self.beginRemoveRows(QModelIndex(), row, row)
        del self._rows[row]
        self.endRemoveRows()
        if self._current == row:
            self._current = -1
            self.currentChanged.emit(-1)
        elif self._current > row:
            self._current -= 1

    @staticmethod
    def _new(x_p: float, y_p: float, radius: int, source: str) -> dict:
        return dict(x_p=float(x_p),
                    y_p=float(y_p),
                    radius=int(radius),
                    source=source,
                    include=True,
                    status='new',
                    estimate=None,
                    confidence=None,
                    properties=None,
                    result=None,
                    metadata=None,
                    saved=False)

    def rowAt(self, x_p: float,
              y_p: float,
              tolerance: float = 5.) -> int | None:
        '''Row of the particle nearest to a position, if it is within
        ``tolerance`` pixels.'''
        best, distance = None, tolerance
        for row in range(len(self._rows)):
            x, y = self._position(self._rows[row])
            d = float(np.hypot(x - x_p, y - y_p))
            if d <= distance:
                best, distance = row, d
        return best

    def next(self) -> int | None:
        '''Row of the next particle that is included, after the current one,
        wrapping around; None if none is included.'''
        n = len(self._rows)
        for step in range(1, n + 1):
            row = (self._current + step) % n
            if self._rows[row]['include']:
                return row
        return None

    # ------------------------------------------------------------------
    # what has been done
    # ------------------------------------------------------------------

    def setEstimate(self, row: int, properties: dict) -> None:
        '''Record the parameters that an estimate gave a particle.'''
        entry = self._rows[row]
        entry['properties'] = dict(properties)
        if entry['result'] is None:
            entry['status'] = 'estimated'
        self._changed(row)

    def setResult(self,
                  row: int,
                  properties: dict,
                  result: pd.Series,
                  metadata: pd.Series | None = None) -> None:
        '''Record the parameters and the result of a fit of a particle, and
        what the fit held fixed and its settings (its metadata).'''
        entry = self._rows[row]
        entry['properties'] = dict(properties)
        entry['result'] = result.copy()
        entry['metadata'] = None if metadata is None else metadata.copy()
        entry['status'] = 'fitted'
        entry['saved'] = False
        self._changed(row)

    def unsaved(self) -> int:
        '''Number of checked particles with a fit that is not saved.'''
        return sum(entry['result'] is not None and entry['include']
                   and not entry['saved'] for entry in self._rows)

    def markSaved(self) -> None:
        '''Note that the fits of the checked particles have been saved.'''
        for entry in self._rows:
            if entry['result'] is not None and entry['include']:
                entry['saved'] = True

    def _changed(self, row: int) -> None:
        self.dataChanged.emit(self.index(row, 0),
                              self.index(row, len(self.COLUMNS) - 1))

    def results(self, included: bool = True) -> pd.DataFrame:
        '''The fits, one row per particle (empty if there are none).

        Parameters
        ----------
        included : bool, optional
            Leave out the particles that are not checked.  Default: True.
        '''
        rows = {}
        for number, entry in enumerate(self._rows):
            if entry['result'] is None or (included and not entry['include']):
                continue
            rows[number] = entry['result'].to_dict() | dict(
                source=entry['source'])
        frame = pd.DataFrame.from_dict(rows, orient='index')
        frame.index.name = 'particle'
        return frame

    def metadata(self) -> pd.DataFrame:
        '''What each fit of :meth:`results` held fixed, and its settings,
        one row per particle.'''
        rows = {number: ({} if entry['metadata'] is None
                         else entry['metadata'].to_dict())
                for number, entry in enumerate(self._rows)
                if entry['result'] is not None and entry['include']}
        return pd.DataFrame.from_dict(rows, orient='index', dtype=object)
