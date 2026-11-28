"""Réglage de l'évaluation du moteur maison (méthode Texel), entièrement hors ligne.

Trois étapes :

1. ``--donnees N`` : N parties rapides du moteur maison contre lui-même (ouvertures
   variées, quelques coups au hasard), dont chaque position calme est notée par
   Stockfish → ``data/evaluation/positions.txt`` (« FEN;score des Blancs ») ;
2. (par défaut) le moteur relève les caractéristiques de chaque position (commande
   ``traits``), puis les poids sont ajustés pour que l'évaluation, passée dans une
   sigmoïde, colle à celle de Stockfish (descente de gradient Adam, NumPy). Une
   régularisation retient les poids près de ceux de départ (v0.2) : les caractéristiques
   rares ne divergent pas ; sa force est choisie sur des positions mises de côté, par
   blocs de positions consécutives (une même partie ne sert pas aux deux) ;
3. les poids sont écrits dans ``moteur-rs/src/params.rs`` ; recompiler le moteur.

Stockfish note chaque position avec le compteur des 50 coups remis à zéro : il réduit
sinon ses notes quand ce compteur grandit, ce que notre évaluation ne voit pas.
``--renoter`` refait ces notes sur des données existantes ; ``--initial`` écrit les poids
de départ, repris de l'évaluation v0.2.

    .venv/bin/python scripts/regler_evaluation.py --donnees 6000
    .venv/bin/python scripts/regler_evaluation.py
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "evaluation"
POSITIONS = DATA / "positions.txt"
TRAITS = DATA / "traits.bin"
PARAMS = ROOT / "moteur-rs" / "src" / "params.rs"
ENGINE = ROOT / "moteur-rs" / "target" / "release" / "chessio-moteur"
OPENINGS = ROOT / "scripts" / "ouvertures.fen"

# Même ordre que les constantes de moteur-rs/src/eval.rs.
LAYOUT = (
    ("Matériel (P, C, F, T, D, R)", 6),
    ("Tables pièce-case : pion", 64),
    ("Tables pièce-case : cavalier", 64),
    ("Tables pièce-case : fou", 64),
    ("Tables pièce-case : tour", 64),
    ("Tables pièce-case : dame", 64),
    ("Tables pièce-case : roi", 64),
    ("Pion passé, par rangée", 8),
    ("Pion soutenu ou en phalange, par rangée", 8),
    ("Pion doublé", 1),
    ("Pion isolé", 1),
    ("Paire de fous", 1),
    ("Tour sur colonne ouverte", 1),
    ("Tour sur colonne semi-ouverte", 1),
    ("Abri du roi : pions sur la rangée suivante", 1),
    ("Abri du roi : pions deux rangées devant", 1),
    ("Mobilité du cavalier", 9),
    ("Mobilité du fou", 14),
    ("Mobilité de la tour", 15),
    ("Mobilité de la dame", 28),
    ("Attaque du roi adverse, par unités", 40),
    ("Pion qui attaque une pièce", 1),
    ("Pièce mineure qui attaque une tour ou une dame", 1),
    ("Tour qui attaque une dame", 1),
    ("Pièce adverse en prise", 1),
    ("Trait", 1),
    ("Pion passé à la voie libre, par rangée", 8),
    ("Rois et pions passés (distances)", 1),
)
FEATURES = sum(size for _, size in LAYOUT)
OFFSETS = {}
_offset = 0
for _name, _size in LAYOUT:
    OFFSETS[_name] = _offset
    _offset += _size
MAX_PHASE = 24
K = np.log(10) / 400  # pente de la sigmoïde : 400 cp ≈ 10 contre 1


# --- poids de départ -------------------------------------------------------------------


def initial_weights() -> np.ndarray:
    """Poids repris de l'évaluation v0.2 (Python), dans la nouvelle disposition."""
    import chess

    from chessio.moteur import evaluation as v02

    w = np.zeros((FEATURES, 2))
    roles = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    for r, role in enumerate(roles):
        value = v02.PIECE_VALUES[role]
        w[r] = (value, value)
        for square in chess.SQUARES:
            w[6 + 64 * r + square] = (
                v02.MG[chess.WHITE][role][square] - value,
                v02.EG[chess.WHITE][role][square] - value,
            )
    for rank, bonus in enumerate(v02.PASSED_BONUS):
        w[OFFSETS["Pion passé, par rangée"] + rank] = bonus
    w[OFFSETS["Pion doublé"]] = v02.DOUBLED_PAWN
    w[OFFSETS["Pion isolé"]] = v02.ISOLATED_PAWN
    w[OFFSETS["Paire de fous"]] = (v02.BISHOP_PAIR, v02.BISHOP_PAIR)
    w[OFFSETS["Tour sur colonne ouverte"]] = v02.ROOK_OPEN_FILE
    w[OFFSETS["Tour sur colonne semi-ouverte"]] = v02.ROOK_SEMI_OPEN_FILE
    w[OFFSETS["Abri du roi : pions sur la rangée suivante"]] = (v02.KING_SHIELD_PAWN, 0)
    for name, role in (
        ("Mobilité du cavalier", chess.KNIGHT),
        ("Mobilité du fou", chess.BISHOP),
        ("Mobilité de la tour", chess.ROOK),
        ("Mobilité de la dame", chess.QUEEN),
    ):
        mg, eg, typical = v02.MOBILITY[role]
        size = dict(LAYOUT)[name]
        for count in range(size):
            w[OFFSETS[name] + count] = (mg * (count - typical), eg * (count - typical))
    return w


def write_params(weights: np.ndarray, note: str) -> None:
    weights = np.rint(weights).astype(int)
    lines = [
        "//! Poids de l'évaluation : [milieu, finale] pour chaque caractéristique (voir eval.rs).",
        "//!",
        "//! Généré par scripts/regler_evaluation.py, ne pas modifier à la main.",
        f"//! {note}",
        "",
        "#[rustfmt::skip]",
        f"pub const WEIGHTS: [[i32; 2]; {FEATURES}] = [",
    ]
    index = 0
    for name, size in LAYOUT:
        lines.append(f"    // {name}")
        row = []
        for _ in range(size):
            mg, eg = weights[index]
            row.append(f"[{mg}, {eg}]")
            index += 1
            if len(row) == 8:
                lines.append("    " + ", ".join(row) + ",")
                row = []
        if row:
            lines.append("    " + ", ".join(row) + ",")
    lines.append("];")
    PARAMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Poids écrits dans {PARAMS.relative_to(ROOT)}")


def read_params() -> np.ndarray:
    text = PARAMS.read_text(encoding="utf-8")
    body = text[text.index("= [") + 3 : text.rindex("];")]
    numbers = [
        int(x)
        for line in body.splitlines()
        if not line.strip().startswith("//")
        for x in line.replace("[", " ").replace("]", " ").replace(",", " ").split()
    ]
    return np.array(numbers, dtype=float).reshape(FEATURES, 2)


# --- données ------------------------------------------------------------------------------


def _label(judge, fen: str, depth: int) -> str | None:
    """« FEN;note » d'une position calme, ou None (mat en vue, position agitée)."""
    import chess
    import chess.engine

    position = chess.Board(fen)
    position.halfmove_clock = 0  # sinon Stockfish réduit sa note (règle des 50 coups)
    info = judge.analyse(position, chess.engine.Limit(depth=depth))
    score = info["score"].white()
    pv = info.get("pv") or []
    if score.mate() is not None or abs(score.score()) > 2000 or not pv:
        return None
    if position.is_capture(pv[0]) or pv[0].promotion:
        return None  # position agitée : la quiescence la résoudrait
    return f"{fen};{score.score()}"


def _judge():
    import chess.engine

    from chessio.engine import find_stockfish

    judge = chess.engine.SimpleEngine.popen_uci([str(find_stockfish())])
    judge.configure({"Threads": 1, "Hash": 16})
    return judge


def _relabel_worker(args: tuple[list[str], int]) -> list[str]:
    lines, depth = args
    judge = _judge()
    out = [label for line in lines if (label := _label(judge, line.split(";")[0], depth))]
    judge.quit()
    return out


def relabel(positions: Path, workers: int, depth: int) -> None:
    """Refait les notes de Stockfish (compteur des 50 coups remis à zéro)."""
    lines = positions.read_text(encoding="utf-8").splitlines()
    blocks = [(lines[i : i + 500], depth) for i in range(0, len(lines), 500)]
    began = time.monotonic()
    kept = []
    with multiprocessing.Pool(workers) as pool:
        for done, out in enumerate(pool.imap(_relabel_worker, blocks), start=1):
            kept.extend(out)
            minutes = (time.monotonic() - began) / 60
            print(f"\r{done}/{len(blocks)} blocs ({minutes:.1f} min)", end="", flush=True)
    print()
    temporary = positions.with_suffix(".tmp")
    temporary.write_text("\n".join(kept) + "\n", encoding="utf-8")
    temporary.replace(positions)
    print(f"{len(kept)} positions gardées sur {len(lines)}")


def _worker(args: tuple[int, int, int, int, int]) -> list[str]:
    """Joue ``games`` parties et renvoie les positions calmes notées par Stockfish."""
    import chess
    import chess.engine

    games, seed, nodes, depth, index = args
    rng = random.Random(seed)
    openings = OPENINGS.read_text(encoding="utf-8").splitlines()
    player = chess.engine.SimpleEngine.popen_uci([str(ENGINE)])
    player.configure({"Hash": 16})
    judge = _judge()
    out: list[str] = []
    for number in range(games):
        board = chess.Board(rng.choice(openings))
        random_plies = set(rng.sample(range(0, 20), 2))
        positions = []
        while not board.is_game_over() and board.ply() < 260:
            if board.ply() - 8 in random_plies:
                move = rng.choice(list(board.legal_moves))
            else:
                limit = chess.engine.Limit(nodes=nodes)
                move = player.play(board, limit, game=(index, number)).move
            board.push(move)
            if board.ply() >= 16 and not board.is_check():
                positions.append(board.fen())
        for fen in positions[:: 2 if len(positions) > 120 else 1]:
            if label := _label(judge, fen, depth):
                out.append(label)
    player.quit()
    judge.quit()
    return out


def generate(games: int, workers: int, nodes: int, depth: int) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    chunk = 10
    jobs = [(chunk, 1000 + i, nodes, depth, i) for i in range(games // chunk)]
    began = time.monotonic()
    count = 0
    with POSITIONS.open("w", encoding="utf-8") as out, multiprocessing.Pool(workers) as pool:
        for done, lines in enumerate(pool.imap_unordered(_worker, jobs), start=1):
            out.writelines(line + "\n" for line in lines)
            count += len(lines)
            minutes = (time.monotonic() - began) / 60
            print(
                f"\r{done * chunk}/{games} parties, {count} positions ({minutes:.1f} min)",
                end="",
                flush=True,
            )
    print()


# --- réglage ------------------------------------------------------------------------------


def load(
    positions: Path, engine: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Caractéristiques creuses (ligne, colonne, valeur), phases et notes de Stockfish."""
    subprocess.run([str(engine), "traits", str(positions), str(TRAITS)], check=True)
    raw = TRAITS.read_bytes()
    magic, features = struct.unpack_from("<4sI", raw, 0)
    assert magic == b"CHT1" and features == FEATURES, (magic, features, FEATURES)
    offset = 8
    phases, rows, cols, vals = [], [], [], []
    position = 0
    entry = np.dtype([("feature", "<u2"), ("count", "<i2")])
    while offset < len(raw):
        phase, nnz = struct.unpack_from("<BH", raw, offset)
        offset += 3
        items = np.frombuffer(raw, dtype=entry, count=nnz, offset=offset)
        offset += 4 * nnz
        phases.append(phase)
        rows.append(np.full(nnz, position, dtype=np.int32))
        cols.append(items["feature"].astype(np.int32))
        vals.append(items["count"].astype(np.float32))
        position += 1
    scores = np.array(
        [float(line.rsplit(";", 1)[1]) for line in positions.read_text().splitlines()],
        dtype=np.float32,
    )
    assert len(scores) == position, (len(scores), position)
    return (
        np.concatenate(rows),
        np.concatenate(cols),
        np.concatenate(vals),
        np.array(phases, dtype=np.float32),
        scores,
    )


def tune(
    iterations: int, rate: float, positions: Path, engine: Path, strengths: list[float]
) -> None:
    rows, cols, vals, phases, scores = load(positions, engine)
    n = len(scores)
    print(f"{n} positions, {len(rows)} caractéristiques non nulles")
    # Test : 10 % des blocs de 200 positions consécutives (parties entières, ou presque).
    rng = np.random.default_rng(0)
    blocks = np.arange(n) // 200
    test = rng.random(blocks[-1] + 1)[blocks] < 0.1
    train_rows = ~test
    target = 1 / (1 + np.exp(-K * scores))
    mg_part = (vals * phases[rows] / MAX_PHASE).astype(np.float32)
    eg_part = (vals * (MAX_PHASE - phases[rows]) / MAX_PHASE).astype(np.float32)
    prior = initial_weights()
    frozen = np.zeros_like(prior, dtype=bool)
    frozen[5] = True  # matériel du roi : sans objet
    rare = np.bincount(cols, minlength=FEATURES) < 30
    frozen[rare] = True  # trop peu d'exemples : on garde le poids de départ
    print(f"{int(rare.sum())} caractéristiques trop rares, gardées à leur valeur de départ")

    def evaluate(w: np.ndarray) -> np.ndarray:
        contrib = mg_part * w[cols, 0] + eg_part * w[cols, 1]
        return np.bincount(rows, weights=contrib, minlength=n)

    def loss(e: np.ndarray, mask: np.ndarray) -> float:
        p = 1 / (1 + np.exp(-K * e[mask]))
        return float(np.mean((p - target[mask]) ** 2))

    e = evaluate(prior)
    print(f"Erreur de départ : entraînement {loss(e, train_rows):.6f}, test {loss(e, test):.6f}")
    results = []
    for strength in strengths:
        w = prior.copy()
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        beta1, beta2 = 0.9, 0.999
        e = evaluate(w)
        for step in range(1, iterations + 1):
            p = 1 / (1 + np.exp(-K * e))
            g = np.where(train_rows, 2 * (p - target) * p * (1 - p) * K, 0.0) / train_rows.sum()
            gr = g[rows]
            grad = np.stack(
                [
                    np.bincount(cols, weights=gr * mg_part, minlength=FEATURES),
                    np.bincount(cols, weights=gr * eg_part, minlength=FEATURES),
                ],
                axis=1,
            )
            grad += 2 * strength * (w - prior)  # régularisation vers les poids de départ
            grad[frozen] = 0
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad**2
            lr = rate * (0.1 if step > 0.8 * iterations else 1.0)
            w -= lr * (m / (1 - beta1**step)) / (np.sqrt(v / (1 - beta2**step)) + 1e-12)
            e = evaluate(w)
            if step % 50 == 0 or step == iterations:
                print(
                    f"\rrégularisation {strength:g}, étape {step}/{iterations} : "
                    f"entraînement {loss(e, train_rows):.6f}, test {loss(e, test):.6f}",
                    end="",
                    flush=True,
                )
        print()
        results.append((loss(e, test), strength, w))
    best_loss, best_strength, best = min(results, key=lambda r: r[0])
    print(f"Retenu : régularisation {best_strength:g} (erreur de test {best_loss:.6f})")
    write_params(
        best,
        f"Réglé sur {n} positions notées par Stockfish ({iterations} étapes, "
        f"régularisation {best_strength:g}, erreur de test {best_loss:.6f}).",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--initial", action="store_true", help="poids de départ (v0.2)")
    parser.add_argument("--donnees", type=int, metavar="PARTIES")
    parser.add_argument("--processus", type=int, default=max(1, (multiprocessing.cpu_count() - 1)))
    parser.add_argument("--noeuds", type=int, default=3000, help="recherche du moteur, par coup")
    parser.add_argument("--profondeur", type=int, default=9, help="recherche de Stockfish")
    parser.add_argument("--etapes", type=int, default=600)
    parser.add_argument(
        "--regularisation",
        default="0,1e-9,1e-8,1e-7",
        help="forces essayées (séparées par des virgules) ; la meilleure en test est gardée",
    )
    parser.add_argument("--renoter", action="store_true", help="refait les notes de Stockfish")
    parser.add_argument("--pas", type=float, default=1.0)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument("--moteur", type=Path, default=ENGINE, help="moteur qui relève les traits")
    args = parser.parse_args()
    if args.initial:
        write_params(initial_weights(), "Poids de départ : évaluation v0.2 du moteur Python.")
    elif args.donnees:
        generate(args.donnees, args.processus, args.noeuds, args.profondeur)
    elif args.renoter:
        relabel(args.positions, args.processus, args.profondeur)
    else:
        strengths = [float(x) for x in args.regularisation.split(",")]
        tune(args.etapes, args.pas, args.positions, args.moteur, strengths)


if __name__ == "__main__":
    main()
