"""Raccourci clavier global de capture (portail GlobalShortcuts de GNOME).

Sous Wayland, une application ne voit pas les touches tapées dans les autres
fenêtres. Le portail GlobalShortcuts le permet, avec l'accord de l'utilisateur :
GNOME affiche la première fois une fenêtre où il confirme (ou change) la touche ;
ensuite, l'appui sur ce raccourci, depuis n'importe quelle fenêtre (celle de la
partie, par exemple), est signalé à Chessio.

Lancé par Chessio avec le Python du système (PyGObject), il écrit des événements
JSON sur sa sortie standard :

    {"event": "ready", "trigger": "Ctrl+Alt+C"}   raccourci accepté (touche retenue)
    {"event": "activated"}                         raccourci pressé
    {"event": "error", "code": …, "message": …}

« quit » sur l'entrée standard (ou sa fermeture) arrête le programme.
``--essai`` n'appelle pas le portail : « simuler » sur l'entrée standard produit
un événement « activated » (tests).
"""

from __future__ import annotations

import json
import os
import sys


def emit(event: str, **data: object) -> None:
    print(json.dumps({"event": event, **data}), flush=True)


try:
    from gi.repository import Gio, GLib
except ImportError as exc:  # pragma: no cover - dépend du système
    emit("error", code="dependances", message=f"PyGObject absent ({exc})")
    sys.exit(2)

APP_ID = "chessio"  # nom du lanceur chessio.desktop
PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SHORTCUTS = "org.freedesktop.portal.GlobalShortcuts"
SHORTCUT_ID = "capturer"
PREFERRED = "CTRL+ALT+c"


class Shortcut:
    def __init__(self, trial: bool) -> None:
        self.trial = trial
        self.loop = GLib.MainLoop()
        self.bus = None if trial else Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.counter = 0
        self.session: str | None = None
        self.finished = False

    def _request(self, method: str, signature: str, args: tuple, on_done) -> None:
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
        args[-1]["handle_token"] = GLib.Variant("s", token)
        self.bus.call_sync(
            PORTAL,
            PORTAL_PATH,
            SHORTCUTS,
            method,
            GLib.Variant(signature, args),
            None,
            Gio.DBusCallFlags.NONE,
            -1,
            None,
        )

    def _guard(self, function, *args) -> None:
        try:
            function(*args)
        except GLib.Error as exc:
            self.fail("portail", f"le portail des raccourcis a refusé : {exc.message}")
        except Exception as exc:  # noqa: BLE001 — remonté à Chessio
            self.fail("interne", f"{type(exc).__name__} : {exc}")

    def start(self) -> bool:
        if self.trial:
            emit("ready", trigger="Ctrl+Alt+C")
        else:
            self._guard(self._create)
        return False

    def _create(self) -> None:
        # Application hors bac à sable : on se présente au portail sous le nom du
        # lanceur, pour que GNOME sache à qui appartient le raccourci.
        try:
            self.bus.call_sync(
                PORTAL,
                PORTAL_PATH,
                "org.freedesktop.host.portal.Registry",
                "Register",
                GLib.Variant("(sa{sv})", (APP_ID, {})),
                None,
                Gio.DBusCallFlags.NONE,
                -1,
                None,
            )
        except GLib.Error:
            pass  # portail ancien : l'identifiant vient alors du lanceur
        self.bus.signal_subscribe(
            PORTAL,
            SHORTCUTS,
            "Activated",
            PORTAL_PATH,
            None,
            Gio.DBusSignalFlags.NONE,
            self._on_activated,
        )
        options = {"session_handle_token": GLib.Variant("s", f"chessio{os.getpid()}")}
        self._request("CreateSession", "(a{sv})", (options,), self._on_session)

    def _on_session(self, response: int, results: dict) -> None:
        if response != 0:
            self.fail("portail", "le portail n'a pas ouvert de session de raccourcis")
            return
        self.session = str(results["session_handle"])
        shortcut = (
            SHORTCUT_ID,
            {
                "description": GLib.Variant("s", "Chessio : capturer la partie (meilleur coup)"),
                "preferred_trigger": GLib.Variant("s", PREFERRED),
            },
        )
        # La première fois, GNOME demande à l'utilisateur de confirmer la touche.
        self._request(
            "BindShortcuts",
            "(oa(sa{sv})sa{sv})",
            (self.session, [shortcut], "", {}),
            self._on_bound,
        )

    def _on_bound(self, response: int, results: dict) -> None:
        if response != 0:
            self.fail("refuse", "raccourci refusé ou fenêtre de confirmation fermée")
            return
        trigger = ""
        for identifier, properties in results.get("shortcuts", []):
            if identifier == SHORTCUT_ID:
                trigger = str(properties.get("trigger_description", ""))
        emit("ready", trigger=trigger)

    def _on_activated(self, _conn, _sender, _path, _iface, _signal, values) -> None:
        session, identifier = values.unpack()[:2]
        if session == self.session and identifier == SHORTCUT_ID:
            emit("activated")

    def on_command(self, _channel, condition) -> bool:
        line = sys.stdin.readline() if condition & GLib.IOCondition.IN else ""
        command = line.strip()
        if not line or command == "quit":
            self.close()
            return False
        if command == "simuler" and self.trial:
            emit("activated")
        return True

    def fail(self, code: str, message: str) -> None:
        emit("error", code=code, message=message)
        self.close()

    def close(self) -> None:
        if self.finished:
            return
        self.finished = True
        if self.session is not None:
            try:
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
        shortcut = Shortcut(trial="--essai" in sys.argv)
    except GLib.Error as exc:
        emit("error", code="portail", message=f"bus de session indisponible : {exc.message}")
        return 2
    channel = GLib.IOChannel.unix_new(sys.stdin.fileno())
    GLib.io_add_watch(
        channel,
        GLib.PRIORITY_DEFAULT,
        GLib.IOCondition.IN | GLib.IOCondition.HUP,
        shortcut.on_command,
    )
    GLib.idle_add(shortcut.start)
    shortcut.loop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
