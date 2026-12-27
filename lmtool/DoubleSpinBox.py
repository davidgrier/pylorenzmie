from __future__ import annotations

from typing import Any
from qtpy.QtWidgets import QDoubleSpinBox
from qtpy.QtCore import Qt, Signal, Slot
from qtpy.QtGui import QKeyEvent

from pylorenzmie.lmtool.required import required


class DoubleSpinBox(QDoubleSpinBox):
    '''QDoubleSpinBox with float-valued editingFinished and buttonClicked
    signals.

    ``editingFinished`` is emitted only if the user has typed: the box shows
    a rounded value, which must not replace the exact one when the box merely
    loses the focus.
    '''

    buttonClicked = Signal(float)
    editingFinished = Signal(float)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._typed = False
        required(self.lineEdit()).textEdited.connect(self._textEdited)
        # the signal of the base class is hidden by the float signal that
        # this class declares, so listen to the line edit for the loss of
        # focus, and to the keys for Return, which the spin box handles
        # itself and does not pass to the line edit
        required(self.lineEdit()).editingFinished.connect(
            self._editingFinished)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        super().keyPressEvent(event)
        if required(event).key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._editingFinished()

    def stepBy(self, step: int) -> None:
        value = self.value()
        super().stepBy(step)
        if self.value() != value:
            self.buttonClicked.emit(self.value())

    @Slot(str)
    def _textEdited(self, text: str) -> None:
        self._typed = True

    @Slot()
    def _editingFinished(self) -> None:
        if not self._typed:
            return
        self._typed = False
        self.editingFinished.emit(self.value())

    @classmethod
    def example(cls) -> None:
        '''Run a demonstration of the widget, for use as a script.'''
        from pyqtgraph import mkQApp

        def report(value: float) -> None:
            print(f'{value:.2f}', end='\r')

        app = mkQApp()
        widget = cls()
        widget.show()
        widget.valueChanged[float].connect(report)
        app.exec()


if __name__ == '__main__':  # pragma: no cover
    DoubleSpinBox.example()
