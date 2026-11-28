//! Chessio Moteur (lot L4) : moteur d'échecs maison en Rust, protocole UCI.
//!
//! Même logique que le moteur Python v0.2 (`chessio/moteur`), avec la génération
//! de coups par bitboards et tables d'attaque « magiques » de shakmaty et le
//! hachage de Zobrist. La recherche tourne dans un fil à part : le moteur répond
//! à tout moment à `isready` et s'arrête sur `stop`. `go perft N` détaille le
//! perft par coup, comme Stockfish.

mod eval;
mod params;
mod search;
mod table;

use std::io::{self, BufRead, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Position, PositionError, perft};

use search::{Info, Limits, Searcher, hash, mate_in};
use table::Table;

const NAME: &str = "Chessio Moteur";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_HASH_MB: usize = 64;
const MAX_THREADS: usize = 64;

fn uci_score(score: i32) -> String {
    match mate_in(score) {
        Some(mate) => format!("mate {mate}"),
        None => format!("cp {score}"),
    }
}

fn print_info(info: &Info) {
    let ms = info.elapsed.as_millis().max(1);
    let nps = info.nodes as u128 * 1000 / ms;
    for (index, line) in info.lines.iter().enumerate() {
        let pv: Vec<String> = line
            .moves
            .iter()
            .map(|m| m.to_uci(CastlingMode::Standard).to_string())
            .collect();
        println!(
            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {} pv {}",
            info.depth,
            info.seldepth,
            index + 1,
            uci_score(line.score),
            info.nodes,
            nps,
            info.hashfull,
            ms,
            pv.join(" ")
        );
    }
}

fn print_bestmove(info: &Info) {
    match info.best() {
        Some(best) => match info.lines[0].moves.get(1) {
            Some(ponder) => println!(
                "bestmove {} ponder {}",
                best.to_uci(CastlingMode::Standard),
                ponder.to_uci(CastlingMode::Standard)
            ),
            None => println!("bestmove {}", best.to_uci(CastlingMode::Standard)),
        },
        None => println!("bestmove 0000"),
    }
}

fn parse_limits(tokens: &[&str]) -> Limits {
    let mut limits = Limits::default();
    let mut index = 0;
    while index < tokens.len() {
        // Une valeur négative ou illisible vaut 0 : un temps « épuisé » limite la
        // recherche au lieu de la rendre illimitée.
        let value = tokens
            .get(index + 1)
            .map(|v| v.parse::<i64>().unwrap_or(0).max(0) as u64);
        let ms = value.map(Duration::from_millis);
        match tokens[index] {
            "infinite" => limits.infinite = true,
            "depth" => limits.depth = value.map(|v| v.clamp(1, 200) as u32),
            // Mat en N coups : 2N - 1 demi-coups suffisent, on garde une marge.
            "mate" => limits.depth = value.map(|v| (2 * v.clamp(1, 60) + 1) as u32),
            "nodes" => limits.nodes = value,
            "movetime" => limits.movetime = ms,
            "wtime" => limits.wtime = ms,
            "btime" => limits.btime = ms,
            "winc" => limits.winc = ms.unwrap_or_default(),
            "binc" => limits.binc = ms.unwrap_or_default(),
            "movestogo" => limits.movestogo = value.map(|v| v as u32),
            _ => {}
        }
        index += 1;
    }
    limits
}

/// Lit une FEN en tolérant ce que python-chess accepte (droits de roque ou case de prise
/// en passant incohérents, matériel « en trop », échec impossible d'une position composée).
fn fen_position(text: &str) -> Result<Chess, String> {
    let fen: Fen = text.parse().map_err(|e| format!("FEN illisible ({e})"))?;
    fen.into_position(CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .or_else(PositionError::ignore_invalid_ep_square)
        .or_else(PositionError::ignore_too_much_material)
        .or_else(PositionError::ignore_impossible_check)
        .map_err(|e| format!("position refusée ({e})"))
}

/// « position startpos|fen … [moves …] » : la position et les hachages de la partie.
fn parse_position(tokens: &[&str]) -> Result<(Chess, Vec<u64>), String> {
    let moves_at = tokens.iter().position(|t| *t == "moves");
    let (setup, moves) = match moves_at {
        Some(i) => (&tokens[..i], &tokens[i + 1..]),
        None => (tokens, &[][..]),
    };
    let mut pos = match setup.first() {
        Some(&"startpos") => Chess::default(),
        Some(&"fen") => fen_position(&setup[1..].join(" "))?,
        _ => return Err("« position » attend startpos ou fen".into()),
    };
    let mut hashes = vec![hash(&pos)];
    for text in moves {
        let m = UciMove::from_ascii(text.as_bytes())
            .ok()
            .and_then(|uci| uci.to_move(&pos).ok())
            .ok_or_else(|| format!("coup illégal : {text}"))?;
        pos.play_unchecked(m);
        hashes.push(hash(&pos));
    }
    Ok((pos, hashes))
}

/// `chessio-moteur traits ENTRÉE SORTIE` : caractéristiques de l'évaluation pour chaque
/// position (une FEN par ligne, suivie éventuellement de « ;… »), au format binaire lu par
/// `scripts/regler_evaluation.py` : « CHT1 », nombre de caractéristiques (u32), puis par
/// position la phase (u8), le nombre d'entrées (u16) et les couples (caractéristique u16,
/// valeur i16), en petit-boutiste.
fn traits(input: &str, output: &str) -> io::Result<()> {
    let tables = eval::Tables::new();
    let reader = io::BufReader::new(std::fs::File::open(input)?);
    let mut out = BufWriter::new(std::fs::File::create(output)?);
    out.write_all(b"CHT1")?;
    out.write_all(&(eval::FEATURES as u32).to_le_bytes())?;
    for (number, line) in reader.lines().enumerate() {
        let line = line?;
        let text = line.split(';').next().unwrap_or("");
        let Ok(position) = fen_position(text) else {
            eprintln!("ligne {} : FEN invalide", number + 1);
            out.write_all(&[0, 0, 0])?; // enregistrement vide, pour garder l'alignement
            continue;
        };
        let (phase, counts) = eval::trace(&position, &tables);
        let items: Vec<(u16, i16)> = counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count != 0)
            .map(|(feature, count)| (feature as u16, *count as i16))
            .collect();
        out.write_all(&[phase as u8])?;
        out.write_all(&(items.len() as u16).to_le_bytes())?;
        for (feature, count) in items {
            out.write_all(&feature.to_le_bytes())?;
            out.write_all(&count.to_le_bytes())?;
        }
    }
    out.flush()
}

fn perft_divide(pos: &Chess, depth: u32) {
    let start = Instant::now();
    let mut total = 0;
    for m in pos.legal_moves() {
        let mut child = pos.clone();
        child.play_unchecked(m);
        let count = if depth > 1 { perft(&child, depth - 1) } else { 1 };
        total += count;
        println!("{}: {count}", m.to_uci(CastlingMode::Standard));
    }
    println!();
    println!("Nodes searched: {total}");
    println!("Time: {} ms", start.elapsed().as_millis());
}

struct Engine {
    /// Un chercheur par fil ; le premier est le principal (Lazy SMP).
    searchers: Arc<Mutex<Vec<Searcher>>>,
    table: Arc<Table>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    position: Chess,
    hashes: Vec<u64>,
    /// Dernière « position » refusée : « go » répond alors « bestmove 0000 » au lieu de
    /// chercher la position précédente.
    invalid: bool,
    multipv: usize,
    tables: eval::Tables,
}

impl Engine {
    fn new() -> Engine {
        let stop = Arc::new(AtomicBool::new(false));
        let start = Chess::default();
        let table = Arc::new(Table::new(DEFAULT_HASH_MB));
        Engine {
            searchers: Arc::new(Mutex::new(vec![Searcher::new(
                Arc::clone(&table),
                Arc::clone(&stop),
            )])),
            table,
            stop,
            thread: None,
            hashes: vec![hash(&start)],
            position: start,
            invalid: false,
            multipv: 1,
            tables: eval::Tables::new(),
        }
    }

    fn stop_search(&mut self) {
        if let Some(handle) = self.thread.take() {
            self.stop.store(true, Ordering::Relaxed);
            let _ = handle.join();
        }
        self.stop.store(false, Ordering::Relaxed);
    }

    fn go(&mut self, limits: Limits) {
        let searchers = Arc::clone(&self.searchers);
        let stop = Arc::clone(&self.stop);
        let position = self.position.clone();
        let hashes = self.hashes.clone();
        let multipv = self.multipv;
        // Pile large : la recherche est récursive (jusqu'à 128 demi-coups).
        let builder = thread::Builder::new().name("recherche".into()).stack_size(64 << 20);
        self.thread = Some(builder.spawn(move || {
            let mut pool = searchers.lock().expect("moteur");
            let done = Arc::new(AtomicBool::new(false));
            let shared_nodes = Arc::new(AtomicU64::new(0));
            for (index, searcher) in pool.iter_mut().enumerate() {
                searcher.prepare(Arc::clone(&done), Arc::clone(&shared_nodes), index > 0);
            }
            let (main, helpers) = pool.split_first_mut().expect("au moins un fil");
            thread::scope(|scope| {
                for (index, helper) in helpers.iter_mut().enumerate() {
                    let (position, hashes) = (&position, &hashes);
                    thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn_scoped(scope, move || helper.search_helper(position, hashes, index + 1))
                        .expect("fil auxiliaire");
                }
                let info = main.search(&position, &hashes, &limits, multipv, &mut print_info);
                done.store(true, Ordering::Relaxed);
                if limits.infinite {
                    // UCI : en analyse infinie, « bestmove » n'est envoyé qu'après « stop ».
                    while !stop.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                // Réponse aussitôt, sans attendre que les fils auxiliaires s'arrêtent.
                print_bestmove(&info);
            });
        }).expect("fil de recherche"));
    }

    /// Traite une commande ; renvoie `false` sur « quit ».
    fn handle(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some((&command, args)) = tokens.split_first() else {
            return true;
        };
        match command {
            "uci" => {
                println!("id name {NAME} {VERSION}");
                println!("id author Chessio");
                println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max 4096");
                println!("option name MultiPV type spin default 1 min 1 max 64");
                println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                self.stop_search();
                self.table.clear();
                for searcher in self.searchers.lock().expect("moteur").iter_mut() {
                    searcher.clear();
                }
            }
            "setoption" => {
                self.stop_search();
                let text = args.join(" ");
                if let Some((name, value)) = text
                    .strip_prefix("name ")
                    .and_then(|rest| rest.split_once(" value "))
                {
                    let value = value.trim().parse::<usize>().unwrap_or(1);
                    match name.trim().to_lowercase().as_str() {
                        "hash" => {
                            self.table = Arc::new(Table::new(value.clamp(1, 4096)));
                            for searcher in self.searchers.lock().expect("moteur").iter_mut() {
                                searcher.set_table(Arc::clone(&self.table));
                            }
                        }
                        "threads" => {
                            let mut pool = self.searchers.lock().expect("moteur");
                            let wanted = value.clamp(1, MAX_THREADS);
                            while pool.len() < wanted {
                                pool.push(Searcher::new(Arc::clone(&self.table), Arc::clone(&self.stop)));
                            }
                            pool.truncate(wanted);
                        }
                        "multipv" => self.multipv = value.clamp(1, 64),
                        _ => {}
                    }
                }
            }
            "position" => {
                self.stop_search();
                match parse_position(args) {
                    Ok((position, hashes)) => {
                        self.position = position;
                        self.hashes = hashes;
                        self.invalid = false;
                    }
                    Err(reason) => {
                        println!("info string {reason}");
                        self.invalid = true;
                    }
                }
            }
            "go" => {
                self.stop_search();
                if args.first() == Some(&"perft") {
                    let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(1);
                    perft_divide(&self.position, depth);
                } else if self.invalid {
                    println!("info string position invalide : aucun coup proposé");
                    println!("bestmove 0000");
                } else {
                    self.go(parse_limits(args));
                }
            }
            "stop" => self.stop_search(),
            "eval" => {
                // Sans verrou : « eval » répond même pendant une recherche.
                let score = eval::evaluate(&self.position, &self.tables);
                println!("eval {score}");
            }
            "quit" => {
                self.stop_search();
                return false;
            }
            _ => {}
        }
        true
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "traits" {
        if let Err(error) = traits(&args[2], &args[3]) {
            eprintln!("traits : {error}");
            std::process::exit(1);
        }
        return;
    }
    let mut engine = Engine::new();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if !engine.handle(line.trim()) {
            break;
        }
    }
    engine.stop_search();
}
