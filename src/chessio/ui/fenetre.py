"""Capture d'une fenêtre de l'ordinateur, choisie par l'utilisateur (mode capture).

Le travail est fait par ``chessio/capture_fenetre.py``, lancé avec le Python du
système (PyGObject et GStreamer) : GNOME y présente les fenêtres ouvertes,
l'utilisateur choisit celle de sa partie, puis chaque demande renvoie l'image
courante de cette seule fenêtre, même déplacée ou recouverte.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from chessio.engine import BUNDLE_ROOT, FROZEN

HELPER_NAME = "capture_fenetre.py"
# Variables que PyInstaller (ou un environnement Python) impose : le Python du système
# doit retrouver ses propres bibliothèques.
POLLUTING = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "GI_TYPELIB_PATH",
    "GST_PLUGIN_PATH",
    "GST_PLUGIN_SYSTEM_PATH",
    "GST_PLUGIN_SCANNER",
    "GIO_MODULE_DIR",
    "GDK_PIXBUF_MODULE_FILE",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
)


def helper_path(name: str = HELPER_NAME) -> Path:
    """Programme auxiliaire livré en source (exécuté par le Python du système)."""
    if FROZEN:
        return BUNDLE_ROOT / "chessio" / name
    return Path(__file__).resolve().parents[1] / name


def system_python() -> str | None:
    """Le Python du système (celui qui a PyGObject), pas celui de Chessio."""
    for candidate in ("/usr/bin/python3", shutil.which("python3", path="/usr/local/bin:/bin")):
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


def clean_environment() -> QProcessEnvironment:
    env = QProcessEnvironment.systemEnvironment()
    for name in POLLUTING:
        original = env.value(f"{name}_ORIG")  # PyInstaller garde la valeur d'origine
        if original:
            env.insert(name, original)
        else:
            env.remove(name)
    return env


def frame_to_rgb(data: np.ndarray, width: int, height: int, stride: int, fmt: str) -> np.ndarray:
    """Pixels bruts (4 octets par pixel, ordre donné par ``fmt``, ex. « BGRx ») → RGB."""
    if len(fmt) != 4 or not set("RGB") <= set(fmt) or stride < 4 * width:
        raise ValueError(f"format d'image inattendu : {fmt}, {width}×{height}, pas {stride}")
    rows = np.asarray(data, dtype=np.uint8)[: stride * height].reshape(height, stride)
    pixels = rows[:, : 4 * width].reshape(height, width, 4)
    order = [fmt.index("R"), fmt.index("G"), fmt.index("B")]
    return np.ascontiguousarray(pixels[:, :, order])


class WindowCapturer(QObject):
    """Choix d'une fenêtre (par GNOME) puis captures à la demande."""

    ready = Signal(int, int)  # fenêtre choisie : largeur, hauteur
    captured = Signal(object)  # image RGB (numpy)
    failed = Signal(str)
    unavailable = Signal(str)  # éléments du système absents : repli sur tout l'écran
    cancelled = Signal()  # l'utilisateur n'a choisi aucune fenêtre
    closed = Signal()  # partage arrêté (indicateur de GNOME) ou fenêtre fermée

    def __init__(self, parent: QObject | None = None, *, trial: bool = False) -> None:
        super().__init__(parent)
        self.trial = trial
        self.active = False  # une fenêtre est choisie et son flux arrive
        self.size: tuple[int, int] | None = None
        self._process: QProcess | None = None
        self._pending = b""
        self._done = False  # le programme a annoncé sa fin (annulé, fermé, erreur)

    def running(self) -> bool:
        return (
            self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning
        )

    def start(self) -> None:
        """Lance le choix de la fenêtre (GNOME affiche les fenêtres ouvertes)."""
        self.stop()
        python = system_python()
        helper = helper_path()
        if python is None or not helper.is_file():
            self.unavailable.emit("Python du système introuvable.")
            return
        process = QProcess(self)
        process.setProgram(python)
        process.setArguments([str(helper), *(["--essai"] if self.trial else [])])
        process.setProcessEnvironment(clean_environment())
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self._process, self._pending, self._done = process, b"", False
        self.active, self.size = False, None
        process.start()

    def request(self) -> None:
        """Demande l'image courante de la fenêtre (réponse : ``captured`` ou ``failed``)."""
        if not self.active or not self.running():
            self.failed.emit("Aucune fenêtre n'est capturée : choisissez-en une.")
            return
        self._process.write(b"capture\n")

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

    # --- événements du programme auxiliaire --------------------------------------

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
            self._dispatch(message)

    def _dispatch(self, message: dict) -> None:
        event = message.get("event")
        if event == "ready":
            self.active = True
            self.size = (int(message["width"]), int(message["height"]))
            self.ready.emit(*self.size)
        elif event == "frame":
            path = message.get("path", "")
            try:
                data = np.fromfile(path, dtype=np.uint8)
                rgb = frame_to_rgb(
                    data,
                    int(message["width"]),
                    int(message["height"]),
                    int(message["stride"]),
                    str(message["format"]),
                )
            except (OSError, ValueError, KeyError) as exc:
                self.failed.emit(f"Image de la fenêtre illisible : {exc}")
                return
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
            self.size = (rgb.shape[1], rgb.shape[0])
            self.captured.emit(rgb)
        elif event == "cancelled":
            self._done, self.active = True, False
            self.cancelled.emit()
        elif event == "closed":
            self._done, self.active = True, False
            self.closed.emit()
        elif event == "error":
            self._done, self.active = True, False
            text = str(message.get("message", "erreur inconnue"))
            if message.get("code") == "dependances":
                self.unavailable.emit(text)
            else:
                self.failed.emit(f"Capture de la fenêtre impossible : {text}")

    def _on_finished(self, *_args) -> None:
        self._read()
        was_active, self.active = self.active, False
        if self._done:
            return
        if was_active:
            self.closed.emit()
        else:
            self.failed.emit("Le programme de capture de fenêtre s'est arrêté.")

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._done = True
            self.unavailable.emit("Python du système impossible à lancer.")
