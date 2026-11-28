"""Raccourci clavier global de capture, actif depuis n'importe quelle fenêtre.

Le travail est fait par ``chessio/raccourci_global.py`` (portail GlobalShortcuts),
lancé avec le Python du système. La première fois, GNOME demande de confirmer la
touche (Ctrl+Alt+C proposé) ; ensuite chaque appui émet ``activated``, sans que
Chessio prenne le focus : la fenêtre de la partie reste active.
"""

from __future__ import annotations

import json

from PySide6.QtCore import QObject, QProcess, Signal

from chessio.ui.fenetre import clean_environment, helper_path, system_python

HELPER_NAME = "raccourci_global.py"


class GlobalShortcut(QObject):
    ready = Signal(str)  # raccourci accepté : sa description (« Ctrl+Alt+C »)
    activated = Signal()
    failed = Signal(str)
    unavailable = Signal(str)  # PyGObject ou portail absents

    def __init__(self, parent: QObject | None = None, *, trial: bool = False) -> None:
        super().__init__(parent)
        self.trial = trial
        self.trigger = ""
        self.active = False
        self.declined = False  # refusé dans la fenêtre de GNOME : on ne redemande pas
        self._process: QProcess | None = None
        self._pending = b""

    def running(self) -> bool:
        return (
            self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning
        )

    def start(self) -> None:
        """Déclare le raccourci (sans effet s'il est déjà actif)."""
        if self.running() or self.declined:
            return
        python = system_python()
        helper = helper_path(HELPER_NAME)
        if python is None or not helper.is_file():
            self.unavailable.emit("Python du système introuvable.")
            return
        process = QProcess(self)
        process.setProgram(python)
        process.setArguments([str(helper), *(["--essai"] if self.trial else [])])
        process.setProcessEnvironment(clean_environment())
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._on_finished)
        self._process, self._pending = process, b""
        process.start()

    def simulate(self) -> None:
        """Mode d'essai : comme si l'utilisateur pressait le raccourci."""
        if self.running():
            self._process.write(b"simuler\n")

    def stop(self) -> None:
        process, self._process = self._process, None
        self.active = False
        if process is None:
            return
        process.finished.disconnect(self._on_finished)
        if process.state() != QProcess.ProcessState.NotRunning:
            process.write(b"quit\n")
            if not process.waitForFinished(1500):
                process.kill()
                process.waitForFinished(1000)
        process.deleteLater()

    def _read(self) -> None:
        if self._process is None:
            return
        self._pending += bytes(self._process.readAllStandardOutput())
        *lines, self._pending = self._pending.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            event = message.get("event")
            if event == "ready":
                self.active = True
                self.trigger = str(message.get("trigger") or "")
                self.ready.emit(self.trigger)
            elif event == "activated":
                self.activated.emit()
            elif event == "error":
                self.active = False
                text = str(message.get("message", "erreur inconnue"))
                if message.get("code") == "refuse":
                    self.declined = True
                if message.get("code") == "dependances":
                    self.unavailable.emit(text)
                else:
                    self.failed.emit(text)

    def _on_finished(self, *_args) -> None:
        self._read()
        self.active = False
