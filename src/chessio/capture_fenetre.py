"""Capture d'une fenêtre choisie par l'utilisateur (portail ScreenCast et PipeWire).

Sous Wayland, une application ne peut ni lister les fenêtres des autres ni les
photographier : c'est le portail XDG qui le fait pour elle. Il présente la liste
des fenêtres ouvertes (avec leur aperçu) ; une fois la fenêtre choisie, il ouvre un
flux PipeWire de cette seule fenêtre, même déplacée ou recouverte.

Ce programme est lancé par Chessio avec le Python du *système*, qui fournit
PyGObject et GStreamer (absents de l'environnement de Chessio). Il dialogue par
lignes : Chessio écrit « capture » ou « quit » sur l'entrée standard ; le programme
répond par des événements JSON sur la sortie standard :

    {"event": "ready", "width": …, "height": …}      fenêtre choisie, images reçues
    {"event": "frame", "path": …, "width": …, "height": …, "stride": …, "format": …}
    {"event": "cancelled"}                           choix de la fenêtre annulé
    {"event": "closed"}                              partage arrêté, fenêtre fermée
    {"event": "error", "code": …, "message": …}

L'image (pixels bruts, 4 octets par pixel dans l'ordre de « format ») est écrite
dans un fichier temporaire que Chessio lit puis supprime.

``--essai`` remplace la fenêtre par une mire GStreamer, pour les tests.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading

_print_lock = threading.Lock()


def emit(event: str, **data: object) -> None:
    with _print_lock:
        print(json.dumps({"event": event, **data}), flush=True)


try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gio, GLib, Gst
except (ImportError, ValueError) as exc:
    emit("error", code="dependances", message=f"PyGObject ou GStreamer absent ({exc})")
    sys.exit(2)

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"
SOURCE_WINDOW = 2
RAW_FORMATS = "BGRx, BGRA, RGBx, RGBA, xRGB, ARGB, xBGR, ABGR"


class Missing(Exception):
    """Élément indispensable absent du système."""


class Capture:
    def __init__(self, trial: bool) -> None:
        Gst.init(None)
        self.trial = trial
        if not trial and Gst.ElementFactory.find("pipewiresrc") is None:
            raise Missing("greffon PipeWire de GStreamer absent (paquet gstreamer1.0-pipewire)")
        self.loop = GLib.MainLoop()
        self.bus = None if trial else Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.counter = 0
        self.session: str | None = None
        self.source: tuple[int, int] | None = None  # (descripteur PipeWire, nœud)
        self.pipeline: Gst.Pipeline | None = None
        self.converting = False
        self.lock = threading.Lock()
        self.last: Gst.Sample | None = None  # dernière image reçue
        self.ready = False
        self.waiting = 0  # captures demandées avant la première image
        self.finished = False

    # --- portail ------------------------------------------------------------------

    def _request(self, method: str, signature: str, args: tuple, on_done) -> None:
        """Appel de méthode du portail ; sa réponse arrive par le signal Response."""
        self.counter += 1
        token = f"chessio{os.getpid()}_{self.counter}"
        sender = self.bus.get_unique_name()[1:].replace(".", "_")
        path = f"{PORTAL_PATH}/request/{sender}/{token}"
        holder: dict[str, int] = {}

        def on_response(_conn, _sender, _path, _iface, _signal, values) -> None:
            self.bus.signal_unsubscribe(holder["id"])
            response, results = values.unpack()
            self._guard(on_done, response, results)

        holder["id"] = self.bus.signal_subscribe(
            PORTAL,
            "org.freedesktop.portal.Request",
            "Response",
            path,
            None,
            Gio.DBusSignalFlags.NONE,
            on_response,
        )
        options = args[-1]
        options["handle_token"] = GLib.Variant("s", token)
        self.bus.call_sync(
            PORTAL,
            PORTAL_PATH,
            SCREENCAST,
            method,
            GLib.Variant(signature, args),
            None,
            Gio.DBusCallFlags.NONE,
            -1,
            None,
        )

    def _guard(self, function, *args) -> None:
        """Exécute un rappel ; toute erreur est signalée et termine le programme."""
        try:
            function(*args)
        except GLib.Error as exc:
            self.fail("portail", f"le portail de capture a refusé : {exc.message}")
        except Exception as exc:  # noqa: BLE001 — remonté à Chessio
            self.fail("interne", f"{type(exc).__name__} : {exc}")

    def start(self) -> bool:
        if self.trial:
            self._guard(self._build)
        else:
            self._guard(
                self._request,
                "CreateSession",
                "(a{sv})",
                ({"session_handle_token": GLib.Variant("s", f"chessio{os.getpid()}")},),
                self._on_session,
            )
        return False  # appel unique (GLib.idle_add)

    def _on_session(self, response: int, results: dict) -> None:
        if response != 0:
            self.fail("portail", "le portail n'a pas ouvert de session de capture")
            return
        self.session = str(results["session_handle"])
        self.bus.signal_subscribe(
            PORTAL,
            "org.freedesktop.portal.Session",
            "Closed",
            self.session,
            None,
            Gio.DBusSignalFlags.NONE,
            lambda *_: self.close("closed"),
        )
        # Une fenêtre, sans le pointeur de la souris (mode par défaut : caché).
        options = {
            "types": GLib.Variant("u", SOURCE_WINDOW),
            "multiple": GLib.Variant("b", False),
        }
        self._request("SelectSources", "(oa{sv})", (self.session, options), self._on_selected)

    def _on_selected(self, response: int, _results: dict) -> None:
        if response != 0:
            self.close("cancelled")
            return
        # GNOME présente ici les fenêtres ouvertes ; l'utilisateur choisit la sienne.
        self._request("Start", "(osa{sv})", (self.session, "", {}), self._on_started)

    def _on_started(self, response: int, results: dict) -> None:
        if response != 0 or not results.get("streams"):
            self.close("cancelled")
            return
        node = int(results["streams"][0][0])
        reply, fds = self.bus.call_with_unix_fd_list_sync(
            PORTAL,
            PORTAL_PATH,
            SCREENCAST,
            "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (self.session, {})),
            GLib.VariantType("(h)"),
            Gio.DBusCallFlags.NONE,
            -1,
            None,
            None,
        )
        self.source = (fds.get(reply.unpack()[0]), node)
        self._build()

    # --- flux d'images ---------------------------------------------------------

    def _build(self) -> None:
        """Flux → dernière image gardée en mémoire (sans copie ni conversion)."""
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
        pipeline = Gst.Pipeline.new("capture")
        if self.trial:
            source = Gst.ElementFactory.make("videotestsrc")
            source.set_property("is-live", True)
            Gst.util_set_object_arg(source, "pattern", "checkers-8")  # mire fixe
        else:
            fd, node = self.source
            source = Gst.ElementFactory.make("pipewiresrc")
            source.set_property("fd", fd)
            source.set_property("path", str(node))
            for name, value in (("do-timestamp", True), ("keepalive-time", 1000)):
                if source.find_property(name) is not None:
                    source.set_property(name, value)
        elements = [source]
        if self.converting:
            elements.append(Gst.ElementFactory.make("videoconvert"))
            caps = "video/x-raw,format=RGBx"
        else:
            caps = f"video/x-raw,format={{ {RAW_FORMATS} }}"
            if self.trial:
                caps = "video/x-raw,format=BGRx,width=320,height=240"
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", Gst.Caps.from_string(caps))
        sink = Gst.ElementFactory.make("appsink")
        for name, value in (
            ("emit-signals", True),
            ("max-buffers", 1),
            ("drop", True),
            ("sync", False),
        ):
            sink.set_property(name, value)
        sink.connect("new-sample", self._on_sample)
        elements += [capsfilter, sink]
        for element in elements:
            pipeline.add(element)
        for first, second in zip(elements, elements[1:], strict=False):
            first.link(second)
        watch = pipeline.get_bus()
        watch.add_signal_watch()
        watch.connect("message", self._on_message)
        self.pipeline = pipeline
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.fail("flux", "le flux d'images de la fenêtre n'a pas démarré")

    def _on_sample(self, sink) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        with self.lock:
            self.last = sample
            first = not self.ready
            self.ready = True
            waiting, self.waiting = self.waiting, 0
        if first:
            structure = sample.get_caps().get_structure(0)
            emit(
                "ready",
                width=structure.get_value("width"),
                height=structure.get_value("height"),
            )
        for _ in range(waiting):
            self.send(sample)
        return Gst.FlowReturn.OK

    def _on_message(self, _bus, message) -> None:
        if message.type == Gst.MessageType.EOS:
            self.close("closed")
        elif message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            not_negotiated = "not-negotiated" in (debug or "") or "negotiat" in error.message
            if not self.ready and not self.converting and not_negotiated:
                self.converting = True  # formats bruts refusés : on passe par une conversion
                GLib.idle_add(lambda: self._guard(self._build) or False)
            elif self.ready:
                self.close("closed")  # fenêtre fermée ou partage interrompu
            else:
                self.fail("flux", f"flux d'images impossible : {error.message}")

    # --- commandes de Chessio ------------------------------------------------------

    def send(self, sample: Gst.Sample) -> None:
        structure = sample.get_caps().get_structure(0)
        width, height = structure.get_value("width"), structure.get_value("height")
        buffer = sample.get_buffer()
        ok, info = buffer.map(Gst.MapFlags.READ)
        if not ok:
            emit("error", code="image", message="image de la fenêtre illisible")
            return
        try:
            descriptor, path = tempfile.mkstemp(
                prefix="chessio-fenetre-", suffix=".raw", dir=os.environ.get("XDG_RUNTIME_DIR")
            )
            with os.fdopen(descriptor, "wb") as out:
                out.write(info.data)
            stride = len(info.data) // height
        finally:
            buffer.unmap(info)
        emit(
            "frame",
            path=path,
            width=width,
            height=height,
            stride=stride,
            format=structure.get_value("format"),
        )

    def on_command(self, channel, condition) -> bool:
        line = sys.stdin.readline() if condition & GLib.IOCondition.IN else ""
        command = line.strip()
        if not line or command == "quit":
            self.close(None)
            return False
        if command == "capture":
            with self.lock:
                sample = self.last
                if sample is None:
                    self.waiting += 1
            if sample is not None:
                self.send(sample)
        return True

    # --- fin ---------------------------------------------------------------------

    def fail(self, code: str, message: str) -> None:
        emit("error", code=code, message=message)
        self.close(None)

    def close(self, event: str | None) -> None:
        if self.finished:
            return
        self.finished = True
        if event is not None:
            emit(event)
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
        if self.session is not None:
            try:  # ferme la session : GNOME retire son indicateur de partage
                self.bus.call_sync(
                    PORTAL,
                    self.session,
                    "org.freedesktop.portal.Session",
                    "Close",
                    None,
                    None,
                    Gio.DBusCallFlags.NONE,
                    1000,
                    None,
                )
            except GLib.Error:
                pass
        self.loop.quit()


def main() -> int:
    try:
        capture = Capture(trial="--essai" in sys.argv)
    except Missing as exc:
        emit("error", code="dependances", message=str(exc))
        return 2
    except GLib.Error as exc:
        emit("error", code="portail", message=f"bus de session indisponible : {exc.message}")
        return 2
    channel = GLib.IOChannel.unix_new(sys.stdin.fileno())
    GLib.io_add_watch(
        channel,
        GLib.PRIORITY_DEFAULT,
        GLib.IOCondition.IN | GLib.IOCondition.HUP,
        capture.on_command,
    )
    GLib.idle_add(capture.start)
    capture.loop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
