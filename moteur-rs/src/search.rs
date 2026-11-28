//! Recherche : négamax alpha-bêta à fenêtre nulle (PVS).
//!
//! Approfondissement itératif avec fenêtres d'aspiration (le résultat d'une
//! itération interrompue est gardé s'il est sûr), table de transposition à deux
//! entrées par case (évaluation statique comprise), hachage de Zobrist
//! incrémental, échange statique (SEE), coup nul adaptatif, élagages (statique,
//! rasoir, frontière, coups tardifs, historique, SEE), réduction itérative
//! interne, réductions des coups tardifs (LMR) modulées par l'historique,
//! quiescence avec table et élagage des prises perdantes. Ordre des coups :
//! coup de la table, bonnes prises (MVV-LVA, historique des prises), coups
//! tueurs, coup réfutation, historiques papillon et de continuation (1 et 2
//! demi-coups), mauvaises prises. MultiPV par exclusion à la racine.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use shakmaty::attacks::{bishop_attacks, rook_attacks};
use shakmaty::zobrist::Zobrist64;
use shakmaty::{Bitboard, Board, Chess, Color, EnPassantMode, Move, MoveList, Position, Role};

use crate::eval::{MATERIAL, Tables, color_index, evaluate, role_index};
use crate::params::WEIGHTS;
use crate::table::{Bound, Entry, NO_EVAL, Table, decode, encode};

// Scores sur 16 bits dans la table : le mat vaut 32 000.
pub const INF: i32 = 32_500;
pub const MATE: i32 = 32_000;
pub const MATE_BOUND: i32 = MATE - 1_000;
pub const MAX_PLY: usize = 128;
const ASPIRATION: i32 = 25;
/// Valeurs pour l'échange statique (SEE) et l'ordre des prises.
const SEE_VALUES: [i32; 6] = [100, 300, 300, 500, 900, 0];
const MVV: [i32; 6] = [100, 320, 330, 500, 900, 0];
const HISTORY_MAX: i32 = 16_384;

const TT_MOVE: i32 = 1 << 30;
const GOOD_CAPTURE: i32 = 1 << 28;
const KILLER: i32 = 1 << 27;
const BAD_CAPTURE: i32 = -(1 << 28);
const UNDER_PROMOTION: i32 = -(1 << 29);

#[derive(Default, Clone)]
pub struct Limits {
    pub depth: Option<u32>,
    pub movetime: Option<Duration>,
    pub nodes: Option<u64>,
    pub wtime: Option<Duration>,
    pub btime: Option<Duration>,
    pub winc: Duration,
    pub binc: Duration,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

impl Limits {
    /// (temps souple, temps dur) : pas de nouvelle itération après le premier
    /// (modulé par la stabilité du meilleur coup), interruption au second.
    fn budget(&self, white: bool) -> (Option<Duration>, Option<Duration>) {
        if self.infinite {
            return (None, None);
        }
        if let Some(movetime) = self.movetime {
            // Temps imposé : on s'en sert entièrement, une itération interrompue
            // n'étant plus perdue.
            let usable = movetime
                .saturating_sub(Duration::from_millis(3))
                .max(Duration::from_millis(1));
            return (Some(usable), Some(usable));
        }
        let remaining = if white { self.wtime } else { self.btime };
        let Some(remaining) = remaining else {
            return (None, None);
        };
        let increment = if white { self.winc } else { self.binc };
        let soft = remaining / self.movestogo.unwrap_or(25).max(1) + increment.mul_f64(0.8);
        let hard = (remaining.mul_f64(0.35).min(soft * 4))
            .saturating_sub(Duration::from_millis(30))
            .max(Duration::from_millis(5));
        (Some(soft.min(hard)), Some(hard))
    }
}

pub struct Line {
    pub score: i32,
    pub moves: Vec<Move>,
}

pub struct Info {
    pub depth: u32,
    pub seldepth: u32,
    pub lines: Vec<Line>,
    pub nodes: u64,
    pub elapsed: Duration,
    pub hashfull: u32,
}

impl Info {
    pub fn best(&self) -> Option<Move> {
        self.lines.first().and_then(|line| line.moves.first().copied())
    }
}

/// Coups (et non demi-coups) avant le mat : positif si l'on mate, négatif sinon.
pub fn mate_in(score: i32) -> Option<i32> {
    if score.abs() < MATE_BOUND {
        return None;
    }
    let moves = (MATE - score.abs() + 1) / 2;
    Some(if score > 0 { moves } else { -moves })
}

#[inline]
pub fn hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Hachage après le coup `m`, mis à jour sans tout recalculer quand c'est possible.
#[inline]
fn child_hash(pos: &Chess, key: u64, m: Move, child: &Chess) -> u64 {
    pos.update_zobrist_hash(Zobrist64(key), m, EnPassantMode::Legal)
        .map_or_else(|| hash(child), |z| z.0)
}

/// Échange statique : le coup `m` du camp `turn` gagne-t-il au moins `threshold`
/// (centipions) une fois tous les échanges sur la case d'arrivée joués ?
pub fn see_ge(board: &Board, turn: Color, m: &Move, threshold: i32) -> bool {
    let (from, to, role) = match *m {
        Move::Normal {
            role,
            from,
            to,
            promotion: None,
            ..
        } => (from, to, role),
        _ => return 0 >= threshold, // roque, prise en passant, promotion
    };
    let mut swap = board.role_at(to).map_or(0, |r| SEE_VALUES[role_index(r)]) - threshold;
    if swap < 0 {
        return false;
    }
    swap = SEE_VALUES[role_index(role)] - swap;
    if swap <= 0 {
        return true;
    }
    let mut occupied = board.occupied() ^ Bitboard::from_square(from) ^ Bitboard::from_square(to);
    let diagonal = board.bishops_and_queens();
    let orthogonal = board.rooks_and_queens();
    let mut attackers = board.attacks_to(to, Color::White, occupied)
        | board.attacks_to(to, Color::Black, occupied);
    let mut stm = turn;
    let mut res = 1;
    loop {
        stm = stm.other();
        attackers &= occupied;
        let ours = attackers & board.by_color(stm);
        if ours.is_empty() {
            break;
        }
        res ^= 1;
        if let Some(sq) = (ours & board.pawns()).first() {
            swap = SEE_VALUES[0] - swap;
            if swap < res {
                break;
            }
            occupied ^= Bitboard::from_square(sq);
            attackers |= bishop_attacks(to, occupied) & diagonal;
        } else if let Some(sq) = (ours & board.knights()).first() {
            swap = SEE_VALUES[1] - swap;
            if swap < res {
                break;
            }
            occupied ^= Bitboard::from_square(sq);
        } else if let Some(sq) = (ours & board.bishops()).first() {
            swap = SEE_VALUES[2] - swap;
            if swap < res {
                break;
            }
            occupied ^= Bitboard::from_square(sq);
            attackers |= bishop_attacks(to, occupied) & diagonal;
        } else if let Some(sq) = (ours & board.rooks()).first() {
            swap = SEE_VALUES[3] - swap;
            if swap < res {
                break;
            }
            occupied ^= Bitboard::from_square(sq);
            attackers |= rook_attacks(to, occupied) & orthogonal;
        } else if let Some(sq) = (ours & board.queens()).first() {
            swap = SEE_VALUES[4] - swap;
            if swap < res {
                break;
            }
            occupied ^= Bitboard::from_square(sq);
            attackers |=
                (bishop_attacks(to, occupied) & diagonal) | (rook_attacks(to, occupied) & orthogonal);
        } else {
            // Le roi ne peut prendre que si l'adversaire n'a plus d'attaquant.
            return if (attackers & !board.by_color(stm)).any() {
                res ^ 1 != 0
            } else {
                res != 0
            };
        }
    }
    res != 0
}

/// Valeur d'une prise à l'échelle de l'évaluation réglée (élagage delta de la quiescence).
#[inline]
fn capture_value(role: Role) -> i32 {
    let [mg, eg] = WEIGHTS[MATERIAL + role_index(role)];
    mg.max(eg)
}

/// Pièce (0..12 : couleur × 6 + rôle) et case d'arrivée d'un coup.
#[inline]
fn moved(turn: Color, m: &Move) -> (usize, usize) {
    (color_index(turn) * 6 + role_index(m.role()), m.to().to_usize())
}

#[inline]
fn continuation_index(previous: (usize, usize), current: (usize, usize)) -> usize {
    ((previous.0 * 64 + previous.1) * 12 + current.0) * 64 + current.1
}

/// Mise à jour d'un historique, bornée en douceur (« gravité »).
#[inline]
fn gravity(entry: &mut i32, bonus: i32) {
    *entry += bonus - *entry * bonus.abs() / HISTORY_MAX;
}

#[inline]
fn stat_bonus(depth: i32) -> i32 {
    (16 * depth * depth + 32 * depth).min(1_200)
}

/// Coups tranquilles examinés au plus, près des feuilles, avant d'abandonner les autres.
#[inline]
fn move_count_limit(depth: i32, improving: bool) -> i32 {
    (3 + depth * depth) / if improving { 1 } else { 2 }
}

#[derive(Clone, Copy)]
struct Frame {
    eval: i32,                     // évaluation statique (NO_EVAL en échec)
    moved: Option<(usize, usize)>, // coup joué depuis ce nœud (None : coup nul)
}

pub struct Searcher {
    tables: Tables,
    table: Arc<Table>,
    killers: Vec<[Option<Move>; 2]>,
    history: Box<[[[i32; 64]; 64]; 2]>,
    capture_history: Box<[[[i32; 6]; 64]; 12]>,
    continuation: Vec<i16>,
    countermoves: Box<[[Option<Move>; 64]; 12]>,
    stack: Vec<Frame>,
    pv: Vec<Vec<Move>>,
    hashes: Vec<u64>, // positions depuis le début de la partie, pour les répétitions
    lmr: Box<[[i32; 64]; 64]>,
    nodes: u64,
    seldepth: u32,
    stop: Arc<AtomicBool>,       // « stop » UCI
    done: Arc<AtomicBool>,       // fin de la recherche principale (arrête les fils auxiliaires)
    shared_nodes: Arc<AtomicU64>, // positions examinées par les fils auxiliaires
    helper: bool,
    deadline: Option<Instant>,
    started: Instant,     // début de la recherche principale
    last_report: Instant, // dernière ligne « info » de progression
    depth_now: u32,       // itération en cours
    node_limit: Option<u64>,
    can_abort: bool,
    aborted: bool,
    partial: Option<(i32, Vec<Move>)>, // meilleur coup déjà sûr de l'itération en cours
}

impl Searcher {
    pub fn new(table: Arc<Table>, stop: Arc<AtomicBool>) -> Searcher {
        let mut lmr = Box::new([[0; 64]; 64]);
        for (depth, row) in lmr.iter_mut().enumerate().skip(1) {
            for (index, value) in row.iter_mut().enumerate().skip(1) {
                *value = (0.8 + (depth as f64).ln() * (index as f64).ln() / 2.2) as i32;
            }
        }
        Searcher {
            tables: Tables::new(),
            table,
            killers: vec![[None, None]; MAX_PLY + 4],
            history: Box::new([[[0; 64]; 64]; 2]),
            capture_history: Box::new([[[0; 6]; 64]; 12]),
            continuation: vec![0; 12 * 64 * 12 * 64],
            countermoves: Box::new([[None; 64]; 12]),
            stack: vec![
                Frame {
                    eval: NO_EVAL,
                    moved: None
                };
                MAX_PLY + 4
            ],
            pv: vec![Vec::new(); MAX_PLY + 4],
            hashes: Vec::new(),
            lmr,
            nodes: 0,
            seldepth: 0,
            stop,
            done: Arc::new(AtomicBool::new(false)),
            shared_nodes: Arc::new(AtomicU64::new(0)),
            helper: false,
            deadline: None,
            started: Instant::now(),
            last_report: Instant::now(),
            depth_now: 0,
            node_limit: None,
            can_abort: false,
            aborted: false,
            partial: None,
        }
    }

    pub fn set_table(&mut self, table: Arc<Table>) {
        self.table = table;
    }

    /// Signaux partagés d'une recherche à plusieurs fils.
    pub fn prepare(&mut self, done: Arc<AtomicBool>, shared_nodes: Arc<AtomicU64>, helper: bool) {
        self.done = done;
        self.shared_nodes = shared_nodes;
        self.helper = helper;
    }

    /// Oublie les historiques (nouvelle partie) ; la table est vidée à part.
    pub fn clear(&mut self) {
        *self.history = [[[0; 64]; 64]; 2];
        *self.capture_history = [[[0; 6]; 64]; 12];
        self.continuation.fill(0);
        *self.countermoves = [[None; 64]; 12];
    }

    pub fn evaluate(&self, pos: &Chess) -> i32 {
        evaluate(pos, &self.tables)
    }

    fn hashfull(&self) -> u32 {
        self.table.hashfull()
    }

    fn total_nodes(&self) -> u64 {
        self.nodes + self.shared_nodes.load(Ordering::Relaxed)
    }

    // --- approfondissement itératif -----------------------------------------------

    pub fn search(
        &mut self,
        root: &Chess,
        game_hashes: &[u64],
        limits: &Limits,
        multipv: usize,
        report: &mut dyn FnMut(&Info),
    ) -> Info {
        let start = Instant::now();
        self.started = start;
        self.last_report = start;
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.table.new_search();
        let (soft, hard) = limits.budget(root.turn().is_white());
        let fixed_time = limits.movetime.is_some();
        self.deadline = hard.map(|h| start + h);
        self.node_limit = limits.nodes;
        self.hashes = game_hashes.to_vec();
        if self.hashes.last() != Some(&hash(root)) {
            self.hashes.push(hash(root));
        }
        for killer in &mut self.killers {
            *killer = [None, None];
        }
        for color in self.history.iter_mut() {
            for row in color.iter_mut() {
                for value in row.iter_mut() {
                    *value /= 2;
                }
            }
        }

        let root_moves = root.legal_moves();
        if root_moves.is_empty() {
            return Info {
                depth: 0,
                seldepth: 0,
                lines: Vec::new(),
                nodes: 0,
                elapsed: start.elapsed(),
                hashfull: 0,
            };
        }
        let multipv = multipv.clamp(1, root_moves.len());
        let max_depth = limits.depth.unwrap_or(MAX_PLY as u32 - 4).min(MAX_PLY as u32 - 4);
        let mut result: Option<Info> = None;
        let mut previous: Vec<i32> = Vec::new();
        let mut stability = 0; // itérations consécutives avec le même meilleur coup
        for depth in 1..=max_depth {
            // Toute itération est interruptible, la première aussi : son résultat partiel,
            // ou à défaut un coup légal, sert de réponse.
            self.can_abort = true;
            self.depth_now = depth;
            self.partial = None;
            let mut lines: Vec<Line> = Vec::new();
            let mut excluded: Vec<Move> = Vec::new();
            for index in 0..multipv {
                let guess = previous.get(index).copied();
                let (score, pv) = self.root(root, depth as i32, &excluded, guess);
                if self.aborted || pv.is_empty() {
                    break;
                }
                excluded.push(pv[0]);
                lines.push(Line { score, moves: pv });
            }
            if self.aborted || lines.len() < multipv {
                // Itération interrompue : son meilleur coup, s'il a été entièrement
                // examiné, vaut mieux que celui de l'itération précédente.
                // Un même coup retrouvé seul (variante d'un coup, score de fenêtre) n'apprend
                // rien : on garde alors la ligne complète de l'itération précédente.
                if multipv == 1
                    && let Some((score, moves)) = self.partial.take()
                    && !moves.is_empty()
                    && !(moves.len() == 1
                        && result.as_ref().and_then(Info::best) == moves.first().copied())
                {
                    let info = Info {
                        depth,
                        seldepth: self.seldepth,
                        lines: vec![Line { score, moves }],
                        nodes: self.total_nodes(),
                        elapsed: start.elapsed(),
                        hashfull: self.hashfull(),
                    };
                    report(&info);
                    result = Some(info);
                }
                break;
            }
            lines.sort_by(|a, b| b.score.cmp(&a.score));
            previous = lines.iter().map(|line| line.score).collect();
            let best_move = lines[0].moves.first().copied();
            let info = Info {
                depth,
                seldepth: self.seldepth,
                lines,
                nodes: self.total_nodes(),
                elapsed: start.elapsed(),
                hashfull: self.hashfull(),
            };
            report(&info);
            let best_score = info.lines[0].score;
            let same = result.as_ref().and_then(Info::best) == best_move;
            stability = if same { stability + 1 } else { 0 };
            result = Some(info);
            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            if let Some(soft) = soft {
                // Meilleur coup stable : on s'arrête plus tôt ; changeant : plus tard.
                let scale = if fixed_time {
                    1.0
                } else {
                    match stability {
                        0 => 1.6,
                        1 => 1.2,
                        2 => 1.0,
                        3 => 0.8,
                        _ => 0.65,
                    }
                };
                if start.elapsed() >= soft.mul_f64(scale) {
                    break;
                }
            }
            if self.node_limit.is_some_and(|limit| self.total_nodes() >= limit) {
                break;
            }
            // Arrêts anticipés, seulement si l'appelant n'a pas fixé la profondeur.
            let free = !limits.infinite && limits.depth.is_none();
            if let Some(mate) = mate_in(best_score)
                && free
                && multipv == 1
                && depth as i32 >= 2 * mate.abs() + 3
            {
                break; // mat trouvé et confirmé
            }
            if root_moves.len() == 1 && free && depth >= 6 {
                break; // coup forcé
            }
        }
        result.unwrap_or_else(|| {
            // Interrompu avant d'avoir fini le premier coup : le coup de la table, ou le
            // premier coup légal.
            let fallback = self
                .probe(hash(root))
                .and_then(|e| decode(root, e.mv))
                .unwrap_or(root_moves[0]);
            Info {
                depth: 0,
                seldepth: self.seldepth,
                lines: vec![Line {
                    score: 0,
                    moves: vec![fallback],
                }],
                nodes: self.total_nodes(),
                elapsed: start.elapsed(),
                hashfull: self.hashfull(),
            }
        })
    }

    /// Fil auxiliaire (Lazy SMP) : même recherche que le fil principal, décalée d'une
    /// profondeur une fois sur deux ; ses résultats n'arrivent au principal que par la
    /// table partagée. S'arrête avec lui.
    pub fn search_helper(&mut self, root: &Chess, game_hashes: &[u64], index: usize) {
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.deadline = None;
        self.node_limit = None;
        self.can_abort = true;
        self.hashes = game_hashes.to_vec();
        if self.hashes.last() != Some(&hash(root)) {
            self.hashes.push(hash(root));
        }
        for killer in &mut self.killers {
            *killer = [None, None];
        }
        if root.legal_moves().is_empty() {
            return;
        }
        let mut guess = None;
        let mut depth = 1 + (index % 2) as i32;
        while depth < MAX_PLY as i32 - 4 {
            let (score, pv) = self.root(root, depth, &[], guess);
            if self.aborted || pv.is_empty() {
                break;
            }
            guess = Some(score);
            depth += 1;
        }
        self.shared_nodes.fetch_add(self.nodes & 2047, Ordering::Relaxed);
    }

    fn check_time(&mut self) {
        let now = Instant::now();
        if self.helper {
            self.shared_nodes.fetch_add(2048, Ordering::Relaxed);
        } else if now.duration_since(self.last_report) >= Duration::from_secs(1) {
            // Ligne de progression chaque seconde : l'interface qui attend une ligne pour
            // vérifier un « Arrêter » n'attend jamais la fin d'une longue itération.
            self.last_report = now;
            let ms = now.duration_since(self.started).as_millis().max(1);
            let nodes = self.total_nodes();
            println!(
                "info depth {} nodes {} nps {} hashfull {} time {}",
                self.depth_now,
                nodes,
                nodes as u128 * 1000 / ms,
                self.hashfull(),
                ms
            );
        }
        if !self.can_abort {
            return;
        }
        if self.done.load(Ordering::Relaxed)
            || self.stop.load(Ordering::Relaxed)
            || self.deadline.is_some_and(|d| now >= d)
            || self.node_limit.is_some_and(|limit| self.total_nodes() >= limit)
        {
            self.aborted = true;
        }
    }

    // --- racine -------------------------------------------------------------------

    fn root(
        &mut self,
        pos: &Chess,
        depth: i32,
        excluded: &[Move],
        guess: Option<i32>,
    ) -> (i32, Vec<Move>) {
        let Some(guess) = guess.filter(|g| depth >= 4 && g.abs() < MATE_BOUND) else {
            return self.root_window(pos, depth, excluded, -INF, INF);
        };
        let mut window = ASPIRATION;
        let (mut alpha, mut beta) = (guess - window, guess + window);
        loop {
            let (score, pv) = self.root_window(pos, depth, excluded, alpha, beta);
            if self.aborted {
                return (score, pv);
            }
            if score <= alpha && alpha > -INF {
                window *= 2;
                beta = (alpha + beta) / 2;
                alpha = (score - window).max(-INF);
            } else if score >= beta && beta < INF {
                window *= 2;
                beta = (score + window).min(INF);
            } else {
                return (score, pv);
            }
            if window > 1_000 {
                alpha = -INF;
                beta = INF;
            }
        }
    }

    fn root_window(
        &mut self,
        pos: &Chess,
        depth: i32,
        excluded: &[Move],
        mut alpha: i32,
        beta: i32,
    ) -> (i32, Vec<Move>) {
        let original_alpha = alpha;
        let key = *self.hashes.last().expect("position racine");
        let tt_move = self.probe(key).and_then(|e| decode(pos, e.mv));
        self.stack[0].eval = if pos.is_check() { NO_EVAL } else { self.evaluate(pos) };
        let mut moves = pos.legal_moves();
        let mut scores = [0i32; 256];
        self.score_moves(pos, &moves, 0, tt_move, 0, &mut scores);
        let turn = pos.turn();
        let mut best_score = -INF;
        let mut best_move = None;
        let mut best_pv = Vec::new();
        let mut first = true;
        for index in 0..moves.len() {
            pick(&mut moves, &mut scores, index);
            let m = moves[index];
            if excluded.contains(&m) {
                continue;
            }
            let mut child = pos.clone();
            child.play_unchecked(m);
            self.stack[0].moved = Some(moved(turn, &m));
            self.hashes.push(child_hash(pos, key, m, &child));
            let score = if first {
                -self.negamax(&child, depth - 1, -beta, -alpha, 1, false, true)
            } else {
                let mut score = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, 1, true, true);
                if !self.aborted && alpha < score && score < beta {
                    score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, false, true);
                }
                score
            };
            self.hashes.pop();
            if self.aborted {
                return (0, Vec::new());
            }
            first = false;
            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = Some(m);
                    best_pv = std::iter::once(m).chain(self.pv[1].iter().copied()).collect();
                    if excluded.is_empty() {
                        self.partial = Some((score, best_pv.clone()));
                    }
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        if best_move.is_none() {
            // Échec bas : on garde tout de même le premier coup pour la ligne.
            best_pv = moves
                .iter()
                .find(|m| !excluded.contains(m))
                .map(|m| vec![*m])
                .unwrap_or_default();
        }
        if excluded.is_empty() {
            let bound = if best_score <= original_alpha {
                Bound::Upper
            } else if best_score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.store(key, depth, best_score, NO_EVAL, bound, best_move, 0);
        }
        (best_score, best_pv)
    }

    // --- négamax --------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Chess,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        cut_node: bool,
        allow_null: bool,
    ) -> i32 {
        let key = *self.hashes.last().expect("position courante");
        let in_check = pos.is_check();
        let mut depth = if in_check { depth + 1 } else { depth }; // extension d'échec
        if depth <= 0 {
            return self.quiescence(pos, key, alpha, beta, ply);
        }
        self.nodes += 1;
        if self.nodes & 2047 == 0 {
            self.check_time();
        }
        if self.aborted {
            return 0;
        }
        self.pv[ply].clear();
        self.seldepth = self.seldepth.max(ply as u32);

        // Nulles : règle des 50 coups (le mat prime), répétition (une seule suffit dans la
        // recherche), matériel insuffisant pour mater.
        if pos.halfmoves() >= 100 {
            return if in_check && pos.legal_moves().is_empty() {
                -MATE + ply as i32
            } else {
                0
            };
        }
        if self.is_repetition(pos.halfmoves()) || insufficient(pos) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.evaluate(pos) };
        }
        // Élagage par distance au mat.
        alpha = alpha.max(-MATE + ply as i32);
        beta = beta.min(MATE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        let pv_node = beta - alpha > 1;
        let entry = self.probe(key);
        let tt_move = entry.and_then(|e| decode(pos, e.mv));
        if let Some(e) = entry
            && !pv_node
            && e.depth >= depth
        {
            let score = from_tt(e.score, ply);
            match e.bound {
                Bound::Exact => return score,
                Bound::Lower if score >= beta => return score,
                Bound::Upper if score <= alpha => return score,
                _ => {}
            }
        }

        // Évaluation statique, précisée par le score de la table quand il le permet.
        let static_eval = if in_check {
            NO_EVAL
        } else {
            match entry {
                Some(e) if e.eval != NO_EVAL => e.eval,
                _ => self.evaluate(pos),
            }
        };
        let mut eval = static_eval;
        if !in_check
            && let Some(e) = entry
        {
            let score = from_tt(e.score, ply);
            let usable = match e.bound {
                Bound::Exact => true,
                Bound::Lower => score > eval,
                Bound::Upper => score < eval,
            };
            if usable && score.abs() < MATE_BOUND {
                eval = score;
            }
        }
        self.stack[ply].eval = static_eval;
        let improving = !in_check && {
            let before = if ply >= 2 && self.stack[ply - 2].eval != NO_EVAL {
                self.stack[ply - 2].eval
            } else if ply >= 4 {
                self.stack[ply - 4].eval
            } else {
                NO_EVAL
            };
            before == NO_EVAL || static_eval > before
        };
        self.killers[ply + 2] = [None, None];

        if !pv_node && !in_check {
            // Élagage statique : loin au-dessus de bêta, l'adversaire évitera cette position.
            if depth <= 8
                && eval.abs() < MATE_BOUND
                && eval - 80 * (depth - improving as i32) >= beta
            {
                return (eval + beta) / 2;
            }
            // Rasoir : très en dessous d'alpha, seules les prises peuvent encore sauver.
            if depth <= 3 && eval + 250 * depth + 100 <= alpha {
                let score = self.quiescence(pos, key, alpha - 1, alpha, ply);
                if score < alpha {
                    return score;
                }
            }
            // Coup nul : si passer son tour suffit encore à dépasser bêta, inutile de chercher.
            if allow_null
                && depth >= 3
                && eval >= beta
                && static_eval >= beta - 15 * depth + 120
                && beta > -MATE_BOUND
                && has_pieces(pos)
                && let Ok(child) = pos.clone().swap_turn()
            {
                let reduction = 3 + depth / 4 + ((eval - beta) / 200).min(3);
                self.stack[ply].moved = None;
                self.hashes.push(hash(&child));
                let score = -self.negamax(
                    &child,
                    depth - reduction,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    !cut_node,
                    false,
                );
                self.hashes.pop();
                if self.aborted {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
        }
        // Réduction itérative interne : sans coup de la table, ce nœud a peu de chances
        // d'être décisif ; on le cherche un peu moins loin.
        if depth >= 4 && tt_move.is_none() && (pv_node || cut_node) {
            depth -= 1;
        }

        // Le coup de la table est essayé avant de générer les autres : s'il réfute la
        // position, la génération et le tri sont épargnés.
        let mut moves = MoveList::new();
        let mut scores = [0i32; 256];
        let mut generated = false;
        if let Some(m) = tt_move {
            moves.push(m);
            scores[0] = TT_MOVE;
        } else {
            moves = pos.legal_moves();
            if moves.is_empty() {
                return if in_check { -MATE + ply as i32 } else { 0 }; // mat ou pat
            }
            self.score_moves(pos, &moves, 0, None, ply, &mut scores);
            generated = true;
        }
        let turn = pos.turn();
        let board = pos.board();
        let non_pawn = has_pieces(pos);
        let original_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = None;
        let mut move_count = 0;
        let mut searched = 0;
        let mut skip_quiets = false;
        let mut quiets = MoveList::new();
        let mut captures = MoveList::new();
        let mut index = 0;
        loop {
            if index == moves.len() {
                if generated {
                    break;
                }
                generated = true;
                let first = moves[0];
                for m in pos.legal_moves() {
                    if m != first {
                        moves.push(m);
                    }
                }
                self.score_moves(pos, &moves, index, None, ply, &mut scores);
                if index == moves.len() {
                    break;
                }
            }
            pick(&mut moves, &mut scores, index);
            let m = moves[index];
            let order = scores[index];
            index += 1;
            let capture = m.is_capture();
            let quiet = !capture && !m.is_promotion();
            if quiet && skip_quiets {
                continue;
            }
            move_count += 1;
            let history = if quiet { self.quiet_history(turn, &m, ply) } else { 0 };
            let mut child = pos.clone();
            child.play_unchecked(m);
            let gives_check = child.is_check();

            // Élagages près des feuilles, une fois un coup sûr trouvé.
            let reduction = self.lmr[depth.min(63) as usize][move_count.min(63) as usize];
            if best_score > -MATE_BOUND && non_pawn {
                let lmr_depth = (depth - 1 - reduction).max(0);
                if quiet {
                    if move_count >= move_count_limit(depth, improving) && !gives_check {
                        skip_quiets = true;
                        continue;
                    }
                    if !in_check
                        && !gives_check
                        && lmr_depth <= 8
                        && static_eval + 110 + 100 * lmr_depth <= alpha
                    {
                        continue;
                    }
                    if !gives_check && lmr_depth <= 4 && history < -3_000 * depth {
                        continue;
                    }
                    if lmr_depth <= 8 && !see_ge(board, turn, &m, -25 * lmr_depth * lmr_depth) {
                        continue;
                    }
                } else if depth <= 8 && order < 0 && !see_ge(board, turn, &m, -90 * depth) {
                    continue;
                }
            }

            self.stack[ply].moved = Some(moved(turn, &m));
            self.hashes.push(child_hash(pos, key, m, &child));
            let new_depth = depth - 1;
            let score = if searched == 0 {
                -self.negamax(
                    &child,
                    new_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    !pv_node && !cut_node,
                    true,
                )
            } else {
                // Réduction des coups tardifs : les derniers coups, bien ordonnés, sont
                // rarement les meilleurs ; on les cherche moins loin, quitte à recommencer.
                let mut r = 0;
                if depth >= 3 && move_count > 1 + pv_node as i32 && (quiet || order < 0) {
                    r = reduction;
                    r -= pv_node as i32;
                    r += cut_node as i32;
                    r += !improving as i32;
                    r -= gives_check as i32;
                    if quiet {
                        r -= history / 10_000;
                        if order >= KILLER {
                            r -= 1; // coup tueur ou réfutation
                        }
                    }
                    r = r.clamp(0, new_depth - 1);
                }
                let mut score = -self.negamax(
                    &child,
                    new_depth - r,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                    true,
                );
                if !self.aborted && r > 0 && score > alpha {
                    score = -self.negamax(
                        &child,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        !cut_node,
                        true,
                    );
                }
                if !self.aborted && pv_node && alpha < score && score < beta {
                    score = -self.negamax(&child, new_depth, -beta, -alpha, ply + 1, false, true);
                }
                score
            };
            self.hashes.pop();
            if self.aborted {
                return 0;
            }
            searched += 1;
            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = Some(m);
                    alpha = score;
                    if pv_node {
                        let mut line = Vec::with_capacity(self.pv[ply + 1].len() + 1);
                        line.push(m);
                        line.extend_from_slice(&self.pv[ply + 1]);
                        self.pv[ply] = line;
                    }
                    if alpha >= beta {
                        break;
                    }
                }
            }
            if best_move != Some(m) {
                if quiet {
                    quiets.push(m);
                } else if capture {
                    captures.push(m);
                }
            }
        }
        if let Some(best) = best_move {
            self.update_stats(pos, best, depth, ply, &quiets, &captures, best_score >= beta);
        }
        let bound = if best_score <= original_alpha {
            Bound::Upper
        } else if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.store(key, depth, best_score, static_eval, bound, best_move, ply);
        best_score
    }

    fn quiescence(&mut self, pos: &Chess, key: u64, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.nodes & 2047 == 0 {
            self.check_time();
        }
        if self.aborted {
            return 0;
        }
        self.pv[ply].clear();
        self.seldepth = self.seldepth.max(ply as u32);
        if ply >= MAX_PLY - 1 {
            return self.evaluate(pos);
        }
        if insufficient(pos) {
            return 0;
        }
        let entry = self.probe(key);
        if let Some(e) = entry {
            let score = from_tt(e.score, ply);
            match e.bound {
                Bound::Exact => return score,
                Bound::Lower if score >= beta => return score,
                Bound::Upper if score <= alpha => return score,
                _ => {}
            }
        }
        let entry_alpha = alpha;
        let in_check = pos.is_check();
        let static_eval;
        let mut best;
        let mut moves;
        if in_check {
            // En échec, pas de « statu quo » : toutes les parades.
            static_eval = NO_EVAL;
            best = -MATE + ply as i32;
            moves = pos.legal_moves();
            if moves.is_empty() {
                return best;
            }
        } else {
            static_eval = match entry {
                Some(e) if e.eval != NO_EVAL => e.eval,
                _ => self.evaluate(pos),
            };
            best = static_eval;
            if best >= beta {
                self.store(key, 0, best, static_eval, Bound::Lower, None, ply);
                return best;
            }
            alpha = alpha.max(best);
            moves = pos.capture_moves();
            for m in pos.promotion_moves() {
                if !m.is_capture() && m.promotion() == Some(Role::Queen) {
                    moves.push(m);
                }
            }
        }
        let turn = pos.turn();
        let board = pos.board();
        let mut scores = [0i32; 256];
        let tt_move = entry.and_then(|e| decode(pos, e.mv));
        for (index, m) in moves.iter().enumerate() {
            scores[index] = if Some(*m) == tt_move {
                TT_MOVE
            } else if let Some(victim) = m.capture() {
                16 * MVV[role_index(victim)] - MVV[role_index(m.role())]
            } else if m.promotion() == Some(Role::Queen) {
                16 * MVV[4]
            } else {
                self.history[color_index(turn)][m.from().map_or(0, |s| s.to_usize())]
                    [m.to().to_usize()]
                    - TT_MOVE / 2
            };
        }
        let mut best_move = None;
        for index in 0..moves.len() {
            pick(&mut moves, &mut scores, index);
            let m = moves[index];
            if !in_check {
                if m.promotion().is_none() {
                    let victim = m.capture().map_or(0, capture_value);
                    if static_eval + victim + 200 <= alpha {
                        continue; // même gagnée, cette prise ne rattraperait pas alpha
                    }
                }
                let safe = m.capture().is_some_and(|victim| {
                    SEE_VALUES[role_index(victim)] >= SEE_VALUES[role_index(m.role())]
                });
                if !safe && !see_ge(board, turn, &m, 0) {
                    continue; // prise perdante
                }
            }
            let mut child = pos.clone();
            child.play_unchecked(m);
            let child_key = child_hash(pos, key, m, &child);
            let score = -self.quiescence(&child, child_key, -beta, -alpha, ply + 1);
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = Some(m);
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best >= beta {
            Bound::Lower
        } else if best > entry_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.store(key, 0, best, static_eval, bound, best_move, ply);
        best
    }

    // --- ordre des coups et historiques ------------------------------------------------

    fn quiet_history(&self, turn: Color, m: &Move, ply: usize) -> i32 {
        let current = moved(turn, m);
        let from = m.from().map_or(0, |s| s.to_usize());
        let mut value = self.history[color_index(turn)][from][current.1];
        for back in [1, 2] {
            if ply >= back
                && let Some(previous) = self.stack[ply - back].moved
            {
                value += self.continuation[continuation_index(previous, current)] as i32;
            }
        }
        value
    }

    /// Note les coups `moves[start..]` pour l'ordre de recherche.
    fn score_moves(
        &self,
        pos: &Chess,
        moves: &MoveList,
        start: usize,
        tt_move: Option<Move>,
        ply: usize,
        scores: &mut [i32; 256],
    ) {
        let turn = pos.turn();
        let board = pos.board();
        let killers = self.killers[ply];
        let counter = if ply >= 1 {
            self.stack[ply - 1].moved.and_then(|(piece, to)| self.countermoves[piece][to])
        } else {
            None
        };
        for (index, m) in moves.iter().enumerate().skip(start) {
            scores[index] = if Some(*m) == tt_move {
                TT_MOVE
            } else if let Some(victim) = m.capture() {
                let (piece, to) = moved(turn, m);
                let value = 16 * MVV[role_index(victim)] - MVV[role_index(m.role())]
                    + self.capture_history[piece][to][role_index(victim)] / 32;
                // Prendre une pièce au moins aussi précieuse ne peut pas perdre.
                let safe = SEE_VALUES[role_index(victim)] >= SEE_VALUES[role_index(m.role())];
                if safe || see_ge(board, turn, m, 0) {
                    GOOD_CAPTURE + value
                } else {
                    BAD_CAPTURE + value
                }
            } else if let Some(promotion) = m.promotion() {
                if promotion == Role::Queen {
                    GOOD_CAPTURE + 16 * MVV[4]
                } else {
                    UNDER_PROMOTION
                }
            } else if Some(*m) == killers[0] {
                KILLER + 2
            } else if Some(*m) == killers[1] {
                KILLER + 1
            } else if Some(*m) == counter {
                KILLER
            } else {
                self.quiet_history(turn, m, ply)
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_stats(
        &mut self,
        pos: &Chess,
        best: Move,
        depth: i32,
        ply: usize,
        quiets: &MoveList,
        captures: &MoveList,
        cutoff: bool,
    ) {
        let turn = pos.turn();
        let bonus = stat_bonus(depth);
        if let Some(victim) = best.capture() {
            let (piece, to) = moved(turn, &best);
            gravity(&mut self.capture_history[piece][to][role_index(victim)], bonus);
        } else if !best.is_promotion() {
            if cutoff {
                let killers = &mut self.killers[ply];
                if killers[0] != Some(best) {
                    killers[1] = killers[0];
                    killers[0] = Some(best);
                }
                if ply >= 1
                    && let Some((piece, to)) = self.stack[ply - 1].moved
                {
                    self.countermoves[piece][to] = Some(best);
                }
            }
            self.update_quiet(turn, &best, ply, bonus);
            for m in quiets {
                self.update_quiet(turn, m, ply, -bonus);
            }
        }
        for m in captures {
            if let Some(victim) = m.capture() {
                let (piece, to) = moved(turn, m);
                gravity(&mut self.capture_history[piece][to][role_index(victim)], -bonus);
            }
        }
    }

    fn update_quiet(&mut self, turn: Color, m: &Move, ply: usize, bonus: i32) {
        let current = moved(turn, m);
        let from = m.from().map_or(0, |s| s.to_usize());
        gravity(&mut self.history[color_index(turn)][from][current.1], bonus);
        for back in [1, 2] {
            if ply >= back
                && let Some(previous) = self.stack[ply - back].moved
            {
                let entry = &mut self.continuation[continuation_index(previous, current)];
                let mut value = *entry as i32;
                gravity(&mut value, bonus);
                *entry = value as i16;
            }
        }
    }

    // --- répétitions et table de transposition ---------------------------------------

    fn is_repetition(&self, halfmoves: u32) -> bool {
        let n = self.hashes.len();
        let current = self.hashes[n - 1];
        let limit = (halfmoves as usize).min(n - 1);
        let mut distance = 2;
        while distance <= limit {
            if self.hashes[n - 1 - distance] == current {
                return true;
            }
            distance += 2;
        }
        false
    }

    #[inline]
    fn probe(&self, key: u64) -> Option<Entry> {
        self.table.probe(key)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn store(
        &mut self,
        key: u64,
        depth: i32,
        score: i32,
        eval: i32,
        bound: Bound,
        mv: Option<Move>,
        ply: usize,
    ) {
        let code = mv.map_or(0, |m| encode(&m));
        self.table.store(key, depth, to_tt(score, ply), eval, bound, code);
    }
}

/// Sélection : amène en `index` le coup restant le mieux noté.
#[inline]
fn pick(moves: &mut MoveList, scores: &mut [i32; 256], index: usize) {
    let mut best = index;
    for other in index + 1..moves.len() {
        if scores[other] > scores[best] {
            best = other;
        }
    }
    if best != index {
        moves.swap(index, best);
        scores.swap(index, best);
    }
}

/// Matériel insuffisant pour mater, des deux côtés (rois seuls, roi et pièce mineure…).
#[inline]
fn insufficient(pos: &Chess) -> bool {
    pos.board().occupied().count() <= 4 && pos.is_insufficient_material()
}

fn has_pieces(pos: &Chess) -> bool {
    let board = pos.board();
    let pieces = board.knights() | board.bishops() | board.rooks() | board.queens();
    (pieces & board.by_color(pos.turn())).any()
}

/// Score de mat compté depuis le nœud stocké, et non depuis la racine.
fn to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;
    use shakmaty::uci::UciMove;
    use shakmaty::CastlingMode;

    fn position(fen: &str) -> Chess {
        let fen: Fen = fen.parse().unwrap();
        fen.into_position(CastlingMode::Standard).unwrap()
    }

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let pos = position(fen);
        let m = UciMove::from_ascii(uci.as_bytes()).unwrap().to_move(&pos).unwrap();
        see_ge(pos.board(), pos.turn(), &m, threshold)
    }

    #[test]
    fn see_pawn_takes_defended_knight_wins() {
        // Pion e4 prend le cavalier d5 défendu par un pion : gain d'environ 2 pions.
        let fen = "4k3/8/4p3/3n4/4P3/8/8/4K3 w - - 0 1";
        assert!(see(fen, "e4d5", 150));
        assert!(!see(fen, "e4d5", 250));
    }

    #[test]
    fn see_queen_takes_defended_pawn_loses() {
        let fen = "4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1";
        assert!(!see(fen, "d1d5", 0));
        assert!(see(fen, "d1d5", -900));
    }

    #[test]
    fn see_xray_rooks() {
        // Tours doublées sur la colonne d contre une tour défendue une fois.
        let fen = "3rk3/8/8/8/8/8/3R4/3RK3 w - - 0 1";
        assert!(see(fen, "d2d8", 0));
    }

    #[test]
    fn incremental_hash_matches_full_hash() {
        let mut pos = Chess::default();
        let mut key = hash(&pos);
        for uci in ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7", "e1g1", "a7a6", "b5d7"] {
            let m = UciMove::from_ascii(uci.as_bytes()).unwrap().to_move(&pos).unwrap();
            let mut child = pos.clone();
            child.play_unchecked(m);
            key = child_hash(&pos, key, m, &child);
            assert_eq!(key, hash(&child), "{uci}");
            pos = child;
        }
    }

    fn search_depth(fen: &str, depth: u32) -> Info {
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(Arc::new(Table::new(16)), stop);
        let pos = position(fen);
        let limits = Limits {
            depth: Some(depth),
            ..Limits::default()
        };
        searcher.search(&pos, &[hash(&pos)], &limits, 1, &mut |_| {})
    }

    #[test]
    fn mate_takes_precedence_over_fifty_move_rule() {
        // Qf1-f8 mate est un coup tranquille : il porte le compteur à 100 demi-coups.
        let info = search_depth("7k/8/6K1/8/8/8/8/5Q2 w - - 99 120", 3);
        let best = info.best().unwrap().to_uci(CastlingMode::Standard).to_string();
        assert_eq!(best, "f1f8");
        assert_eq!(mate_in(info.lines[0].score), Some(1));
    }

    #[test]
    fn insufficient_material_is_a_draw() {
        let info = search_depth("8/8/4k3/8/8/3NK3/8/8 w - - 0 1", 6);
        assert_eq!(info.lines[0].score, 0);
    }

    #[test]
    fn depth_zero_still_answers() {
        let info = search_depth("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0);
        assert!(info.best().is_some());
    }

    #[test]
    fn finds_mate_in_two() {
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(Arc::new(Table::new(16)), stop);
        let pos = position("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
        let limits = Limits {
            depth: Some(4),
            ..Limits::default()
        };
        let info = searcher.search(&pos, &[hash(&pos)], &limits, 1, &mut |_| {});
        assert_eq!(
            info.best().unwrap().to_uci(CastlingMode::Standard).to_string(),
            "h5f7"
        );
        assert_eq!(mate_in(info.lines[0].score), Some(1));
    }
}
