"""Tournoi entre deux moteurs UCI, parties jouées en parallèle (mise au point du moteur maison).

Chaque ouverture est jouée deux fois, couleurs inversées, pour que l'ouverture
ne favorise personne. Le score donne l'écart d'Elo avec un intervalle de
confiance à 95 % et la probabilité que A soit le plus fort (LOS).

    .venv/bin/python scripts/tournoi.py nouveau ancien --parties 400 --temps 0.05
    .venv/bin/python scripts/tournoi.py moteur-rs/target/release/chessio-moteur stockfish:2500

Un moteur est un chemin d'exécutable UCI, « stockfish », ou « stockfish:ELO » pour
Stockfish bridé (UCI_LimitStrength). Les ouvertures viennent de
``scripts/ouvertures.fen`` (créées par ``--creer-ouvertures``).

Arbitrage : fins réelles seulement (mat, pat, matériel insuffisant, triple répétition
réalisée, 50 coups) ; abandon quand les deux moteurs voient le même camp perdu, nulle
quand les deux voient une position nulle depuis longtemps. Un moteur qui plante ou joue
un coup illégal perd la partie, puis il est relancé.
"""

from __future__ import annotations

import argparse
import collections
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chessio.engine import find_stockfish  # noqa: E402
from chessio.match import game_end  # noqa: E402

OPENINGS = Path(__file__).with_name("ouvertures.fen")
MAX_PLIES = 400
RESIGN_CP = 900  # abandon : les deux moteurs voient au moins cet écart, pour le même camp…
RESIGN_PLIES = 6  # … pendant ce nombre de demi-coups consécutifs
DRAW_CP = 12  # nulle : les deux moteurs voient des évaluations proches de zéro…
DRAW_PLIES = 16  # … pendant ce nombre de demi-coups, après le coup 40
ENGINE_ERRORS = (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError)


class EngineFailure(Exception):
    """Le moteur du camp ``color`` a planté, dépassé son délai ou joué un coup illégal."""

    def __init__(self, color: chess.Color) -> None:
        super().__init__(color)
        self.color = color


@dataclass(frozen=True)
class Player:
    spec: str

    @property
    def stockfish(self) -> bool:
        name, _, level = self.spec.partition(":")
        return name == "stockfish" and (not level or level.isdigit())

    @property
    def name(self) -> str:
        return self.spec if self.stockfish else Path(self.spec).name

    def open(self, hash_mb: int) -> chess.engine.SimpleEngine:
        elo = None
        command = self.spec
        if self.stockfish:
            _, _, level = self.spec.partition(":")
            elo = int(level) if level else None
            command = str(find_stockfish())
        engine = chess.engine.SimpleEngine.popen_uci(command)
        options = {"Hash": hash_mb, "Threads": 1}
        if elo is not None:
            options |= {"UCI_LimitStrength": True, "UCI_Elo": elo}
        try:
            engine.configure({k: v for k, v in options.items() if k in engine.options})
        except Exception:
            engine.close()
            raise
        return engine


@dataclass
class Score:
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    def summary(self) -> str:
        n = self.games
        if n == 0:
            return "aucune partie"
        s = (self.wins + self.draws / 2) / n
        variance = (self.wins * (1 - s) ** 2 + self.draws * (0.5 - s) ** 2 + self.losses * s**2) / n
        margin = 1.96 * math.sqrt(variance / n)
        low, high = elo(s - margin), elo(s + margin)
        decisive = self.wins + self.losses
        los = (
            0.5 * (1 + math.erf((self.wins - self.losses) / math.sqrt(2 * decisive)))
            if decisive
            else 0.5
        )
        return (
            f"{n} parties  +{self.wins} ={self.draws} -{self.losses}  score {100 * s:.1f} %  "
            f"Elo {elo(s):+.0f} [{low:+.0f} ; {high:+.0f}]  LOS {100 * los:.0f} %"
        )


def elo(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def play_game(
    white: chess.engine.SimpleEngine,
    black: chess.engine.SimpleEngine,
    start: chess.Board,
    limit: dict,
    game: int,
) -> tuple[str, str]:
    """Joue une partie ; renvoie (résultat « 1-0 »…, raison). Lève EngineFailure."""
    board = start.copy()
    clocks = {chess.WHITE: limit.get("base"), chess.BLACK: limit.get("base")}
    inc = limit.get("inc", 0.0)
    decided = 0  # demi-coups consécutifs où les deux moteurs voient le même camp perdu
    quiet = 0  # demi-coups consécutifs d'évaluations nulles
    previous: int | None = None  # évaluation (point de vue des Blancs) du coup précédent
    while (end := game_end(board)) is None and board.ply() < MAX_PLIES:
        mover = board.turn
        engine = white if mover == chess.WHITE else black
        if clocks[mover] is None:
            search = chess.engine.Limit(time=limit["time"])
        else:
            search = chess.engine.Limit(
                white_clock=clocks[chess.WHITE],
                black_clock=clocks[chess.BLACK],
                white_inc=inc,
                black_inc=inc,
            )
        began = time.monotonic()
        try:
            # « game » : python-chess annonce la nouvelle partie au moteur (ucinewgame).
            result = engine.play(board, search, info=chess.engine.INFO_SCORE, game=game)
        except ENGINE_ERRORS as error:
            raise EngineFailure(mover) from error
        if result.move is None or result.move not in board.legal_moves:
            raise EngineFailure(mover)
        if clocks[mover] is not None:
            clocks[mover] -= time.monotonic() - began
            if clocks[mover] <= 0:
                return ("0-1" if mover == chess.WHITE else "1-0"), "temps dépassé"
            clocks[mover] += inc
        board.push(result.move)
        score = result.info.get("score")
        if score is None:
            previous = None
            decided = quiet = 0
            continue
        value = score.white().score(mate_score=100_000)
        agree = previous is not None and (value > 0) == (previous > 0)
        if abs(value) >= RESIGN_CP and agree and abs(previous) >= RESIGN_CP:
            decided += 1
            if decided >= RESIGN_PLIES:
                return ("1-0" if value > 0 else "0-1"), "abandon"
        else:
            decided = 0
        both_quiet = previous is not None and abs(value) <= DRAW_CP and abs(previous) <= DRAW_CP
        quiet = quiet + 1 if both_quiet and board.ply() >= 80 else 0
        if quiet >= DRAW_PLIES:
            return "1/2-1/2", "nulle (évaluations nulles)"
        previous = value
    return end or ("1/2-1/2", "limite de coups")


def create_openings(count: int, seed: int) -> None:
    """Ouvertures équilibrées : 8 demi-coups choisis parmi les bons coups de Stockfish."""
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(str(find_stockfish()))
    engine.configure({"Threads": 1, "Hash": 32})
    found: dict[str, None] = {}
    while len(found) < count:
        board = chess.Board()
        for _ in range(8):
            infos = engine.analyse(board, chess.engine.Limit(depth=8), multipv=5)
            best = infos[0]["score"].relative.score(mate_score=10_000)
            good = [
                info["pv"][0]
                for info in infos
                if "pv" in info and best - info["score"].relative.score(mate_score=10_000) <= 40
            ]
            board.push(rng.choice(good))
        final = engine.analyse(board, chess.engine.Limit(depth=12))["score"].white()
        if final.mate() is None and abs(final.score()) <= 60:
            fen = board.fen()
            if fen not in found:
                found[fen] = None
                print(f"\r{len(found)}/{count} ouvertures", end="", flush=True)
    engine.quit()
    OPENINGS.write_text("\n".join(found) + "\n", encoding="utf-8")
    print(f"\n{OPENINGS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--parties", type=int, default=200)
    parser.add_argument("--temps", type=float, default=0.05, help="secondes par coup")
    parser.add_argument("--tc", help="cadence « base+incrément » en secondes, ex. 8+0.08")
    parser.add_argument("--concurrence", type=int, default=6)
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--graine", type=int, default=1)
    parser.add_argument("--creer-ouvertures", type=int, metavar="N")
    args = parser.parse_args()
    if args.creer_ouvertures:
        create_openings(args.creer_ouvertures, args.graine)
        return
    if not args.a or not args.b:
        parser.error("deux moteurs sont nécessaires")

    a, b = Player(args.a), Player(args.b)
    if args.tc:
        base, _, inc = args.tc.partition("+")
        limit = {"base": float(base), "inc": float(inc or 0)}
    else:
        limit = {"time": args.temps}
    fens = [
        line.strip() for line in OPENINGS.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    random.Random(args.graine).shuffle(fens)
    pairs = (args.parties + 1) // 2
    jobs = [(fens[i % len(fens)], swap) for i in range(pairs) for swap in (False, True)]
    jobs = [(number, fen, swap) for number, (fen, swap) in enumerate(jobs[: args.parties])]

    score = Score()
    reasons: collections.Counter[str] = collections.Counter()
    lock = threading.Lock()
    local = threading.local()
    engines: list[chess.engine.SimpleEngine] = []
    began = time.monotonic()

    def open_pair() -> None:
        local.a, local.b = a.open(args.hash), b.open(args.hash)
        with lock:
            engines.extend((local.a, local.b))

    def run(job: tuple[int, str, bool]) -> None:
        if getattr(local, "a", None) is None:
            open_pair()
        number, fen, swap = job
        white, black = (local.b, local.a) if swap else (local.a, local.b)
        try:
            result, reason = play_game(white, black, chess.Board(fen), limit, number)
        except EngineFailure as failure:
            # Le fautif perd la partie ; les deux moteurs du fil sont relancés.
            result = "0-1" if failure.color == chess.WHITE else "1-0"
            crashed = white if failure.color == chess.WHITE else black
            reason = f"plantage de {a.name if crashed is local.a else b.name}"
            for engine in (local.a, local.b):
                engine.close()
            local.a = local.b = None
        points = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
        if swap:
            points = 1 - points
        with lock:
            reasons[reason] += 1
            if points == 1:
                score.wins += 1
            elif points == 0:
                score.losses += 1
            else:
                score.draws += 1
            minutes = (time.monotonic() - began) / 60
            print(
                f"\r{a.name} contre {b.name} : {score.summary()}  ({minutes:.1f} min)",
                end="",
                flush=True,
            )

    try:
        with ThreadPoolExecutor(args.concurrence) as pool:
            list(pool.map(run, jobs))
    finally:
        # Toujours fermer les moteurs : sinon leurs fils python-chess empêchent de quitter.
        for engine in engines:
            try:
                engine.quit()
            except Exception:
                engine.close()
        print()
    print("Fins de partie : " + ", ".join(f"{r} {n}" for r, n in reasons.most_common()))


if __name__ == "__main__":
    main()
