//! Évaluation statique, en centipions, du point de vue du camp au trait.
//!
//! L'évaluation est une somme de *caractéristiques* (matériel, tables
//! pièce-case, structure de pions, mobilité, attaque du roi, menaces…), chacune
//! pondérée par deux poids, milieu et finale de partie, interpolés selon la
//! phase de jeu. Les poids (`params.rs`) sont réglés automatiquement par
//! `scripts/regler_evaluation.py` (méthode Texel) sur des positions notées par
//! Stockfish : la commande `traits` du moteur lui fournit les caractéristiques
//! de chaque position, calculées par ce même code.

use shakmaty::attacks::{bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks};
use shakmaty::{Bitboard, Board, Color, Position, Role, Square};

use crate::params::WEIGHTS;

// --- caractéristiques -----------------------------------------------------------------

pub const MATERIAL: usize = 0; // 6 : P N B R Q K
pub const PST: usize = 6; // 6 × 64, case vue du camp (a1 = 0 pour les Blancs)
pub const PASSED: usize = 390; // 8 : pion passé, par rangée relative
pub const CONNECTED: usize = 398; // 8 : pion soutenu ou en phalange, par rangée relative
pub const DOUBLED: usize = 406;
pub const ISOLATED: usize = 407;
pub const BISHOP_PAIR: usize = 408;
pub const ROOK_OPEN: usize = 409;
pub const ROOK_SEMI_OPEN: usize = 410;
pub const SHIELD_NEAR: usize = 411; // pions devant le roi, rangée suivante
pub const SHIELD_FAR: usize = 412; // … et celle d'après
pub const MOBILITY_KNIGHT: usize = 413; // 9
pub const MOBILITY_BISHOP: usize = 422; // 14
pub const MOBILITY_ROOK: usize = 436; // 15
pub const MOBILITY_QUEEN: usize = 451; // 28
pub const KING_ATTACK: usize = 479; // 40 : unités d'attaque sur la zone du roi adverse
pub const THREAT_PAWN: usize = 519; // pion qui attaque une pièce
pub const THREAT_MINOR: usize = 520; // cavalier ou fou qui attaque une tour ou une dame
pub const THREAT_ROOK: usize = 521; // tour qui attaque une dame
pub const HANGING: usize = 522; // pièce adverse attaquée et non défendue
pub const TEMPO: usize = 523; // avoir le trait
pub const PASSED_FREE: usize = 524; // 8 : pion passé dont la case d'arrêt est libre et sûre
pub const PASSED_KING_DISTANCE: usize = 532; // rois près ou loin des pions passés
pub const FEATURES: usize = 533;

pub const MAX_PHASE: i32 = 24;
const KING_ATTACK_UNITS: usize = 40;
/// Poids des pièces (N, B, R, Q) dans les unités d'attaque du roi.
const ATTACK_WEIGHTS: [i32; 4] = [2, 2, 3, 5];

/// Reçoit les caractéristiques : `count` est positif pour les Blancs, négatif pour les Noirs.
pub trait Sink {
    fn add(&mut self, feature: usize, count: i32);
}

/// Somme pondérée (milieu, finale) : le calcul ordinaire de l'évaluation.
struct Score {
    mg: i32,
    eg: i32,
}

impl Sink for Score {
    #[inline(always)]
    fn add(&mut self, feature: usize, count: i32) {
        let [mg, eg] = WEIGHTS[feature];
        self.mg += mg * count;
        self.eg += eg * count;
    }
}

/// Relevé des caractéristiques, pour le réglage des poids.
pub struct Trace {
    pub counts: Vec<i32>,
}

impl Sink for Trace {
    fn add(&mut self, feature: usize, count: i32) {
        self.counts[feature] += count;
    }
}

// --- tables précalculées --------------------------------------------------------------

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

#[inline]
fn pawn_attacks(color: Color, pawns: Bitboard) -> Bitboard {
    let p = pawns.0;
    Bitboard(if color.is_white() {
        ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
    } else {
        ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
    })
}

#[inline]
fn relative_rank(square: Square, color: Color) -> usize {
    let rank = square.rank().to_usize();
    if color.is_white() { rank } else { 7 - rank }
}

#[inline]
fn relative_square(square: Square, color: Color) -> usize {
    if color.is_white() {
        square.to_usize()
    } else {
        square.to_usize() ^ 56
    }
}

#[inline]
fn distance(a: Square, b: Square) -> i32 {
    let files = (a.file().to_usize() as i32 - b.file().to_usize() as i32).abs();
    let ranks = (a.rank().to_usize() as i32 - b.rank().to_usize() as i32).abs();
    files.max(ranks)
}

pub struct Tables {
    passed: [[Bitboard; 64]; 2],
    files: [Bitboard; 8],
    adjacent: [Bitboard; 8],
}

impl Tables {
    pub fn new() -> Tables {
        let mut t = Tables {
            passed: [[Bitboard::EMPTY; 64]; 2],
            files: [Bitboard::EMPTY; 8],
            adjacent: [Bitboard::EMPTY; 8],
        };
        for file in 0..8 {
            t.files[file] = Bitboard(FILE_A << file);
        }
        for file in 0..8 {
            if file > 0 {
                t.adjacent[file] |= t.files[file - 1];
            }
            if file < 7 {
                t.adjacent[file] |= t.files[file + 1];
            }
        }
        for color in Color::ALL {
            for square in Square::ALL {
                let file = square.file().to_usize();
                let rank = square.rank().to_usize();
                let span = t.files[file] | t.adjacent[file];
                let mut ahead = Bitboard::EMPTY;
                for r in 0..8 {
                    let in_front = if color.is_white() { r > rank } else { r < rank };
                    if in_front {
                        ahead |= Bitboard(0xff << (8 * r));
                    }
                }
                t.passed[color_index(color)][square.to_usize()] = span & ahead;
            }
        }
        t
    }
}

impl Default for Tables {
    fn default() -> Self {
        Tables::new()
    }
}

#[inline]
pub fn color_index(color: Color) -> usize {
    if color.is_white() { 0 } else { 1 }
}

#[inline]
pub fn role_index(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

pub fn phase(board: &Board) -> i32 {
    let total = (board.knights() | board.bishops()).count() as i32
        + 2 * board.rooks().count() as i32
        + 4 * board.queens().count() as i32;
    total.min(MAX_PHASE)
}

// --- calcul -----------------------------------------------------------------------------

/// Attaques de chaque camp ([Blancs, Noirs]), calculées une fois pour la mobilité,
/// l'attaque du roi et les menaces.
struct Attacks {
    pawns: [Bitboard; 2],
    minors: [Bitboard; 2],
    rooks: [Bitboard; 2],
    all: [Bitboard; 2],
}

/// Mobilité et attaque du roi adverse, en relevant au passage les attaques des pièces.
fn pieces<S: Sink>(board: &Board, sink: &mut S, attacks: &mut Attacks) {
    let occupied = board.occupied();
    for color in Color::ALL {
        let c = color_index(color);
        let sign = if color.is_white() { 1 } else { -1 };
        let own = board.by_color(color);
        // Cases utiles : ni occupées par ses pièces, ni attaquées par un pion adverse.
        let area = !own & !attacks.pawns[1 - c];
        let zone = board
            .king_of(color.other())
            .map_or(Bitboard::EMPTY, |k| king_attacks(k) | Bitboard::from_square(k));
        let mut units = 0;
        let mut minors = Bitboard::EMPTY;
        let mut rooks = Bitboard::EMPTY;
        let mut all = attacks.pawns[c];
        if let Some(king) = board.king_of(color) {
            all |= king_attacks(king);
        }
        for square in board.knights() & own {
            let a = knight_attacks(square);
            sink.add(MOBILITY_KNIGHT + (a & area).count().min(8), sign);
            units += ATTACK_WEIGHTS[0] * (a & zone).count() as i32;
            minors |= a;
        }
        for square in board.bishops() & own {
            let a = bishop_attacks(square, occupied);
            sink.add(MOBILITY_BISHOP + (a & area).count().min(13), sign);
            units += ATTACK_WEIGHTS[1] * (a & zone).count() as i32;
            minors |= a;
        }
        for square in board.rooks() & own {
            let a = rook_attacks(square, occupied);
            sink.add(MOBILITY_ROOK + (a & area).count().min(14), sign);
            units += ATTACK_WEIGHTS[2] * (a & zone).count() as i32;
            rooks |= a;
        }
        for square in board.queens() & own {
            let a = queen_attacks(square, occupied);
            sink.add(MOBILITY_QUEEN + (a & area).count().min(27), sign);
            units += ATTACK_WEIGHTS[3] * (a & zone).count() as i32;
            all |= a;
        }
        sink.add(KING_ATTACK + (units as usize).min(KING_ATTACK_UNITS - 1), sign);
        attacks.minors[c] = minors;
        attacks.rooks[c] = rooks;
        attacks.all[c] = all | minors | rooks;
    }
}

fn side<S: Sink>(board: &Board, t: &Tables, color: Color, sink: &mut S, attacks: &Attacks) {
    let sign = if color.is_white() { 1 } else { -1 };
    let c = color_index(color);
    let them = color.other();
    let own = board.by_color(color);
    let theirs = board.by_color(them);
    let occupied = board.occupied();
    let own_pawns = board.pawns() & own;
    let their_pawns = board.pawns() & theirs;

    // Matériel et tables pièce-case.
    for (r, role) in Role::ALL.iter().enumerate() {
        for square in board.by_role(*role) & own {
            sink.add(MATERIAL + r, sign);
            sink.add(PST + r * 64 + relative_square(square, color), sign);
        }
    }
    if (board.bishops() & own).count() >= 2 {
        sink.add(BISHOP_PAIR, sign);
    }

    // Structure de pions.
    let defended_by_pawn = attacks.pawns[c];
    let their_king = board.king_of(them);
    let our_king = board.king_of(color);
    let mut passed_distance = 0;
    for square in own_pawns {
        let file = square.file().to_usize();
        let rank = relative_rank(square, color);
        if (their_pawns & t.passed[c][square.to_usize()]).is_empty() {
            sink.add(PASSED + rank, sign);
            let stop = if color.is_white() {
                square.offset(8)
            } else {
                square.offset(-8)
            };
            if let Some(stop) = stop {
                if !occupied.contains(stop) && !attacks.all[1 - c].contains(stop) {
                    sink.add(PASSED_FREE + rank, sign);
                }
                if let (Some(ours), Some(theirs)) = (our_king, their_king) {
                    passed_distance += rank as i32 * (distance(theirs, stop) - distance(ours, stop));
                }
            }
        }
        if (own_pawns & t.adjacent[file]).is_empty() {
            sink.add(ISOLATED, sign);
        }
        let phalanx = own_pawns
            & t.adjacent[file]
            & Bitboard(0xff << (8 * square.rank().to_usize()));
        if defended_by_pawn.contains(square) || phalanx.any() {
            sink.add(CONNECTED + rank, sign);
        }
    }
    if passed_distance != 0 {
        sink.add(PASSED_KING_DISTANCE, sign * passed_distance);
    }
    for file in 0..8 {
        let count = (own_pawns & t.files[file]).count() as i32;
        if count > 1 {
            sink.add(DOUBLED, sign * (count - 1));
        }
    }

    // Tours sur colonne ouverte ou semi-ouverte.
    for square in board.rooks() & own {
        let mask = t.files[square.file().to_usize()];
        if (own_pawns & mask).is_empty() {
            if (their_pawns & mask).is_empty() {
                sink.add(ROOK_OPEN, sign);
            } else {
                sink.add(ROOK_SEMI_OPEN, sign);
            }
        }
    }

    // Abri du roi : pions sur sa colonne et les voisines, une et deux rangées devant.
    if let Some(king) = our_king {
        let file = king.file().to_usize();
        let span = t.files[file] | t.adjacent[file];
        let rank = king.rank().to_usize() as i32;
        let forward = if color.is_white() { 1 } else { -1 };
        for (distance, feature) in [(1, SHIELD_NEAR), (2, SHIELD_FAR)] {
            let r = rank + forward * distance;
            if (0..8).contains(&r) {
                let count = (own_pawns & span & Bitboard(0xff << (8 * r))).count() as i32;
                if count > 0 {
                    sink.add(feature, sign * count);
                }
            }
        }
    }

    // Menaces.
    let pieces = board.knights() | board.bishops() | board.rooks() | board.queens();
    let majors = board.rooks() | board.queens();
    let count = (attacks.pawns[c] & theirs & pieces).count() as i32;
    if count > 0 {
        sink.add(THREAT_PAWN, sign * count);
    }
    let count = (attacks.minors[c] & theirs & majors).count() as i32;
    if count > 0 {
        sink.add(THREAT_MINOR, sign * count);
    }
    let count = (attacks.rooks[c] & theirs & board.queens()).count() as i32;
    if count > 0 {
        sink.add(THREAT_ROOK, sign * count);
    }
    let hanging = theirs & !board.kings() & attacks.all[c] & !attacks.all[1 - c];
    if hanging.any() {
        sink.add(HANGING, sign * hanging.count() as i32);
    }
}

fn collect<S: Sink>(board: &Board, turn: Color, t: &Tables, sink: &mut S) {
    let mut attacks = Attacks {
        pawns: [
            pawn_attacks(Color::White, board.pawns() & board.white()),
            pawn_attacks(Color::Black, board.pawns() & board.black()),
        ],
        minors: [Bitboard::EMPTY; 2],
        rooks: [Bitboard::EMPTY; 2],
        all: [Bitboard::EMPTY; 2],
    };
    pieces(board, sink, &mut attacks);
    side(board, t, Color::White, sink, &attacks);
    side(board, t, Color::Black, sink, &attacks);
    sink.add(TEMPO, if turn.is_white() { 1 } else { -1 });
}

/// Score statique en centipions du point de vue du camp au trait.
pub fn evaluate<P: Position>(pos: &P, t: &Tables) -> i32 {
    let board = pos.board();
    let mut score = Score { mg: 0, eg: 0 };
    collect(board, pos.turn(), t, &mut score);
    let game_phase = phase(board);
    // Division entière de Rust : troncature vers zéro, symétrique entre les camps.
    let value = (score.mg * game_phase + score.eg * (MAX_PHASE - game_phase)) / MAX_PHASE;
    if pos.turn().is_white() { value } else { -value }
}

/// Caractéristiques (Blancs moins Noirs) et phase d'une position, pour le réglage.
pub fn trace<P: Position>(pos: &P, t: &Tables) -> (i32, Vec<i32>) {
    let board = pos.board();
    let mut trace = Trace {
        counts: vec![0; FEATURES],
    };
    collect(board, pos.turn(), t, &mut trace);
    (phase(board), trace.counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;
    use shakmaty::{CastlingMode, Chess, EnPassantMode};

    fn position(fen: &str) -> Chess {
        let fen: Fen = fen.parse().unwrap();
        fen.into_position(CastlingMode::Standard).unwrap()
    }

    /// Même position, couleurs inversées (miroir vertical) : même score pour le camp au trait.
    fn mirrored(pos: &Chess) -> Chess {
        let fen = Fen::from_position(pos, EnPassantMode::Legal).to_string();
        let mut parts: Vec<String> = fen.split(' ').map(str::to_string).collect();
        let rows: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|row| {
                row.chars()
                    .map(|c| {
                        if c.is_ascii_uppercase() {
                            c.to_ascii_lowercase()
                        } else {
                            c.to_ascii_uppercase()
                        }
                    })
                    .collect()
            })
            .collect();
        parts[0] = rows.join("/");
        parts[1] = if parts[1] == "w" { "b".into() } else { "w".into() };
        parts[2] = "-".into();
        parts[3] = "-".into();
        position(&parts.join(" "))
    }

    #[test]
    fn evaluation_is_symmetric() {
        let t = Tables::new();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w - - 0 8",
            "8/5pk1/6p1/3P4/4K3/6PP/8/8 w - - 0 1",
            "2r3k1/1q3ppp/p3p3/1p1nP3/3P4/P2B1N2/1PQ2PPP/2R3K1 b - - 0 24",
        ] {
            let pos = position(fen);
            assert_eq!(evaluate(&pos, &t), evaluate(&mirrored(&pos), &t), "{fen}");
        }
    }

    #[test]
    fn trace_reproduces_evaluation() {
        let t = Tables::new();
        let pos = position("2r3k1/1q3ppp/p3p3/1p1nP3/3P4/P2B1N2/1PQ2PPP/2R3K1 w - - 0 24");
        let (game_phase, counts) = trace(&pos, &t);
        let (mut mg, mut eg) = (0, 0);
        for (feature, count) in counts.iter().enumerate() {
            mg += WEIGHTS[feature][0] * count;
            eg += WEIGHTS[feature][1] * count;
        }
        let value = (mg * game_phase + eg * (MAX_PHASE - game_phase)) / MAX_PHASE;
        assert_eq!(value, evaluate(&pos, &t));
    }
}
