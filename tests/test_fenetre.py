"""Capture d'une fenêtre : conversion des images, dialogue avec le programme auxiliaire."""

import os
import subprocess
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from chessio.ui.fenetre import frame_to_rgb, helper_path, system_python  # noqa: E402


def _has_gstreamer() -> bool:
    python = system_python()
    if python is None:
        return False
    probe = "import gi; gi.require_version('Gst', '1.0'); from gi.repository import Gst"
    return subprocess.run([python, "-c", probe], capture_output=True).returncode == 0


gstreamer = pytest.mark.skipif(not _has_gstreamer(), reason="PyGObject/GStreamer absents")


@pytest.mark.parametrize(
    ("fmt", "pixel"),
    [("BGRx", [30, 20, 10, 0]), ("RGBA", [10, 20, 30, 255]), ("xRGB", [0, 10, 20, 30])],
)
def test_frame_to_rgb_orders_channels(fmt, pixel):
    width, height, stride = 3, 2, 16  # 4 octets de remplissage par ligne
    rows = np.zeros((height, stride), dtype=np.uint8)
    rows[:, : 4 * width] = np.tile(pixel, width)
    rgb = frame_to_rgb(rows.ravel(), width, height, stride, fmt)
    assert rgb.shape == (2, 3, 3)
    assert rgb[1, 2].tolist() == [10, 20, 30]


def test_frame_to_rgb_rejects_unknown_format():
    with pytest.raises(ValueError):
        frame_to_rgb(np.zeros(48, dtype=np.uint8), 3, 2, 24, "YUY2")


def test_helper_is_shipped_as_source():
    assert helper_path().is_file()


@gstreamer
def test_window_capturer_protocol():
    """Mode d'essai : une mire GStreamer tient lieu de fenêtre choisie."""
    from chessio.ui.app import create_app
    from chessio.ui.fenetre import WindowCapturer

    app = create_app([])
    capturer = WindowCapturer(trial=True)
    events = []
    capturer.ready.connect(lambda w, h: events.append(("ready", w, h)))
    capturer.captured.connect(lambda rgb: events.append(("image", rgb.shape)))
    capturer.failed.connect(lambda message: events.append(("échec", message)))

    def pump(condition, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end and not condition():
            app.processEvents()
            time.sleep(0.01)
        return condition()

    capturer.start()
    assert pump(lambda: capturer.active), events
    assert events[0] == ("ready", 320, 240)
    capturer.request()
    assert pump(lambda: any(e[0] == "image" for e in events)), events
    assert ("image", (240, 320, 3)) in events
    capturer.stop()
    assert not capturer.running()


def test_unavailable_without_system_python(monkeypatch):
    from chessio.ui import fenetre
    from chessio.ui.app import create_app

    create_app([])
    monkeypatch.setattr(fenetre, "system_python", lambda: None)
    capturer = fenetre.WindowCapturer()
    reasons = []
    capturer.unavailable.connect(reasons.append)
    capturer.start()
    assert reasons and not capturer.running()


@gstreamer
def test_main_window_reads_the_chosen_window(monkeypatch):
    """Fenêtre choisie → camp demandé → première capture lue sans autre clic."""
    import chess

    from chessio.ui.app import create_app
    from chessio.ui.window import MainWindow

    app = create_app([])
    window = MainWindow()
    monkeypatch.setattr(window, "_ask_color", lambda: setattr(window, "my_color", chess.WHITE))
    window.window_capture.trial = True
    window._choose_window()
    end = time.monotonic() + 10
    while time.monotonic() < end and window.image is None:
        app.processEvents()
        time.sleep(0.01)
    assert window.capture_source == "window"
    assert window.image is not None and window.image.shape == (240, 320, 3)
    window.close()
    assert not window.window_capture.running()


@gstreamer
def test_global_shortcut_triggers_a_capture(monkeypatch):
    """Mode d'essai du raccourci global : un appui simulé déclenche la capture."""
    import chess

    from chessio.ui.app import create_app
    from chessio.ui.window import MainWindow

    app = create_app([])
    window = MainWindow()
    window.shortcut.trial = True
    captures = []
    monkeypatch.setattr(window, "_capture", lambda: captures.append(1))
    window.capture_source, window.my_color = "window", chess.WHITE
    window.shortcut.start()
    end = time.monotonic() + 10
    while time.monotonic() < end and not window.shortcut.active:
        app.processEvents()
        time.sleep(0.01)
    assert "Ctrl+Alt+C" in window.shortcut_label.text()
    window.shortcut.simulate()
    end = time.monotonic() + 5
    while time.monotonic() < end and not captures:
        app.processEvents()
        time.sleep(0.01)
    assert captures == [1]
    window.close()
    assert not window.shortcut.running()


@gstreamer
def test_auto_capture_rereads_only_when_the_window_changes(monkeypatch):
    """Capture automatique : toutes les N ms, mais une image inchangée n'est pas relue."""
    import chess

    from chessio.ui.app import create_app
    from chessio.ui.window import MainWindow

    app = create_app([])
    window = MainWindow()
    window._settings.setValue("capture_auto", True)
    monkeypatch.setattr(window, "_ask_color", lambda: setattr(window, "my_color", chess.WHITE))
    reads = []
    monkeypatch.setattr(window, "_set_image", lambda rgb, region=None: reads.append(rgb.shape))
    window.auto_timer.setInterval(150)
    window.window_capture.trial = True
    window._choose_window()
    end = time.monotonic() + 10
    while time.monotonic() < end and not window.window_capture.active:
        app.processEvents()
        time.sleep(0.01)
    window._update_game_box()  # (le camp est fixé par le faux _ask_color)
    assert window.auto_timer.isActive()
    end = time.monotonic() + 2
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert len(reads) == 1  # mire fixe : une seule lecture malgré une dizaine de captures

    window.auto_choice.changed.emit(False)  # « Manuelle (F5) »
    assert not window.auto_timer.isActive()
    window.close()
