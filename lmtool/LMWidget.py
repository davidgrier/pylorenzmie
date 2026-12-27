from typing import Any
from pathlib import Path

from qtpy import uic
from qtpy.QtCore import Signal, Slot
from qtpy.QtWidgets import QFrame

from pylorenzmie.lmtool.LMSession import LMSession
from pylorenzmie.lmtool.ParameterWidget import ParameterWidget
from pylorenzmie.lmtool.parameters import PARAMETERS
from pylorenzmie.lmtool.required import required
from pylorenzmie.theory import LorenzMie

_DIR = Path(__file__).parent


class LMWidget(QFrame):
    '''Parameter-control panel for a LorenzMie model.

    Loads its layout from ``uiFile`` (relative to the lmtool package
    directory) and configures the controls that the layout has from
    :attr:`specs`.  A specification without a control describes a hidden
    parameter, which a fit holds fixed.

    The panel is a view of an :class:`~pylorenzmie.lmtool.LMSession.LMSession`,
    which holds the model, the value of every parameter and which parameters
    a fit holds fixed: editing a control sets the parameter in the session,
    and a change in the session updates the controls.  A panel creates a
    session of its own unless it is given one.

    Parameters
    ----------
    session : LMSession, optional
        Session to display.  Default: a new session of the model class
        :attr:`cls`.
    '''

    cls = LorenzMie
    uiFile = 'LMWidget.ui'
    specs = PARAMETERS

    # the controls that the layout in LMWidget.ui makes
    wavelength: ParameterWidget
    magnification: ParameterWidget
    n_m: ParameterWidget
    polarization: ParameterWidget
    a_p: ParameterWidget
    n_p: ParameterWidget
    x_p: ParameterWidget
    y_p: ParameterWidget
    z_p: ParameterWidget
    k_p: ParameterWidget

    #: Emitted with the name and value of a control that the user changed.
    propertyChanged = Signal(str, float)
    #: Emitted with ``(name, previous value)`` when the user changes the
    #: value of a parameter with its control.
    propertyEdited = Signal(str, float)

    def __init__(self, *args: Any,
                 session: LMSession | None = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        uic.loadUi(_DIR / self.uiFile, self)
        self.session = session if session is not None else LMSession(self.cls)
        self._updating = False
        self._setupControls()
        self.session.setShown([c.objectName() for c in self.controls])
        self._startSession()
        self._connectSignals()

    @property
    def model(self) -> LorenzMie:
        '''The model of the session.'''
        return self.session.model

    def _setupControls(self) -> None:
        '''Configure the controls that the layout has, from the specs.'''
        self.setConfig({spec.name: spec.settings() for spec in self.specs})

    def _startSession(self) -> None:
        '''Give the session the values and the fixed flags of the controls.'''
        self.session.update({c.objectName(): c.value()
                             for c in self.controls})
        for control in self.controls:
            self.session.setFixed(control.objectName(), control.fixed())

    def _connectSignals(self) -> None:
        for control in self.controls:
            control.valueChanged.connect(self._handleChange)
            control.fixedChanged.connect(self._handleFixed)
        self.session.parametersChanged.connect(self._showValues)
        self.session.fixedChanged.connect(self._showFixed)

    @Slot(float)
    def _handleChange(self, value: float) -> None:
        '''The user has changed the control that sends the signal.'''
        if self._updating:
            return
        name = required(self.sender()).objectName()
        previous = self.session.get(name)
        self.session.set(name, value)
        self.propertyChanged.emit(name, value)
        if self.session.get(name) != previous:
            self.propertyEdited.emit(name, previous)

    @Slot(bool)
    def _handleFixed(self, fixed: bool) -> None:
        '''The user has changed the lock that sends the signal.'''
        if not self._updating:
            name = required(self.sender()).objectName()
            self.session.setFixed(name, fixed)

    @Slot(list)
    def _showValues(self, names: list[str]) -> None:
        '''Show values of the session in the controls.'''
        self._updating = True
        try:
            shown = {c.objectName(): c for c in self.controls}
            for name in names:
                if name in shown:
                    shown[name].setValue(self.session.get(name))
        finally:
            self._updating = False

    @Slot(list)
    def _showFixed(self, fixed: list[str]) -> None:
        self._updating = True
        try:
            for control in self.controls:
                control.setFixed(control.objectName() in fixed)
        finally:
            self._updating = False

    @property
    def properties(self) -> dict[str, float]:
        '''Values of the parameters that have controls.'''
        return {control.objectName(): self.session.get(control.objectName())
                for control in self.controls}

    @properties.setter
    def properties(self, properties: dict[str, float]) -> None:
        self.session.update(properties)

    @property
    def fixed(self) -> list[str]:
        '''Names of the properties that a fit must hold constant.

        These are the controls that are checked, and every property of the
        model that has no control: a parameter that the user cannot see
        (for example, the aberration coefficients that the panel does not
        show) must not be fitted.
        '''
        return self.session.fixed

    @fixed.setter
    def fixed(self, fixed: list[str]) -> None:
        for control in self.controls:
            self.session.setFixed(control.objectName(),
                                  control.objectName() in fixed)

    def config(self) -> dict[str, LorenzMie.Properties]:
        '''Return the settings of the controls, by name.'''
        return {c.objectName(): c.settings() for c in self.controls}

    def setConfig(self, config: dict[str, LorenzMie.Properties]) -> None:
        '''Keep the controls that ``config`` names, and apply its settings.'''
        self.controls = []
        for control, settings in config.items():
            widget = self.findChild(ParameterWidget, control)
            if widget is not None:
                self.controls.append(widget)
                widget.setSettings(settings)

    def control(self, name: str) -> ParameterWidget | None:
        '''Return the control of the parameter ``name``, or None if the
        panel does not show it.'''
        return next((c for c in self.controls if c.objectName() == name),
                    None)

    @classmethod
    def example(cls) -> None:
        '''Run a demonstration of the widget, for use as a script.'''
        from pyqtgraph import mkQApp

        def report(name: str, value: float) -> None:
            result = f'{name}: {value}'
            print(f'{result: <30}', end='\r')

        app = mkQApp()
        widget = cls()
        widget.show()
        widget.propertyChanged.connect(report)
        app.exec()


if __name__ == '__main__':  # pragma: no cover
    LMWidget.example()
