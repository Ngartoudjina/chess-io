//! Table de transposition, partagée entre les fils de recherche (« Lazy SMP »).
//!
//! Chaque entrée tient en deux mots de 64 bits : les données, et la clé de la
//! position combinée (ou exclusif) avec ces données. Une écriture concurrente
//! inachevée donne une combinaison incohérente, que la lecture rejette : les fils
//! partagent la table sans verrou. Deux entrées par case : on remplace la plus
//! ancienne, puis la moins profonde.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Move, Role, Square};

/// Évaluation statique absente (position en échec).
pub const NO_EVAL: i32 = i32::MIN;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub mv: u16,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
    age: u8,
}

#[derive(Default)]
struct Slot {
    key: AtomicU64,
    data: AtomicU64,
}

pub struct Table {
    buckets: Vec<[Slot; 2]>,
    age: AtomicU8,
}

/// Coup sur 16 bits : départ, arrivée (notation UCI, roque compris), promotion.
pub fn encode(m: &Move) -> u16 {
    match m.to_uci(CastlingMode::Standard) {
        UciMove::Normal {
            from,
            to,
            promotion,
        } => {
            let promotion = match promotion {
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                Some(Role::Queen) => 4,
                _ => 0,
            };
            from.to_usize() as u16 | (to.to_usize() as u16) << 6 | promotion << 12
        }
        _ => 0,
    }
}

/// Coup de la table, s'il est légal dans `pos` (une collision de clés reste possible).
pub fn decode(pos: &Chess, code: u16) -> Option<Move> {
    if code == 0 {
        return None;
    }
    let from = Square::new((code & 63) as u32);
    let to = Square::new(((code >> 6) & 63) as u32);
    let promotion = match code >> 12 {
        1 => Some(Role::Knight),
        2 => Some(Role::Bishop),
        3 => Some(Role::Rook),
        4 => Some(Role::Queen),
        _ => None,
    };
    UciMove::Normal {
        from,
        to,
        promotion,
    }
    .to_move(pos)
    .ok()
}

fn pack(mv: u16, score: i32, eval: i32, depth: i32, bound: Bound, age: u8) -> u64 {
    let eval = if eval == NO_EVAL {
        i16::MIN
    } else {
        eval.clamp(-30_000, 30_000) as i16
    };
    let bound = match bound {
        Bound::Upper => 1u64,
        Bound::Lower => 2,
        Bound::Exact => 3,
    };
    u64::from(mv)
        | u64::from(score.clamp(-32_767, 32_767) as i16 as u16) << 16
        | u64::from(eval as u16) << 32
        | ((depth + 1).clamp(1, 255) as u64) << 48
        | bound << 56
        | u64::from(age & 63) << 58
}

fn unpack(data: u64) -> Entry {
    let eval = (data >> 32) as u16 as i16;
    Entry {
        mv: data as u16,
        score: i32::from((data >> 16) as u16 as i16),
        eval: if eval == i16::MIN {
            NO_EVAL
        } else {
            i32::from(eval)
        },
        depth: ((data >> 48) & 0xff) as i32 - 1,
        bound: match (data >> 56) & 3 {
            3 => Bound::Exact,
            2 => Bound::Lower,
            _ => Bound::Upper,
        },
        age: ((data >> 58) & 63) as u8,
    }
}

impl Table {
    /// Table d'environ `mb` Mo (nombre de cases arrondi à une puissance de 2).
    pub fn new(mb: usize) -> Table {
        let wanted = (mb.max(1) * 1024 * 1024 / std::mem::size_of::<[Slot; 2]>()).max(1024);
        let size = 1usize << (usize::BITS - 1 - wanted.leading_zeros());
        Table {
            buckets: (0..size).map(|_| Default::default()).collect(),
            age: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for slot in bucket {
                slot.key.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Nouvelle recherche : les entrées des précédentes deviennent remplaçables.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    fn current_age(&self) -> u8 {
        self.age.load(Ordering::Relaxed) & 63
    }

    #[inline]
    fn bucket(&self, key: u64) -> &[Slot; 2] {
        &self.buckets[key as usize & (self.buckets.len() - 1)]
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        for slot in self.bucket(key) {
            let data = slot.data.load(Ordering::Relaxed);
            if data != 0 && slot.key.load(Ordering::Relaxed) ^ data == key {
                return Some(unpack(data));
            }
        }
        None
    }

    /// `score` est déjà compté depuis le nœud (scores de mat ajustés par l'appelant).
    pub fn store(&self, key: u64, depth: i32, score: i32, eval: i32, bound: Bound, mv: u16) {
        let age = self.current_age();
        let bucket = self.bucket(key);
        let mut chosen = 0;
        let mut same: Option<Entry> = None;
        let mut lowest = i32::MAX;
        for (index, slot) in bucket.iter().enumerate() {
            let data = slot.data.load(Ordering::Relaxed);
            if data != 0 && slot.key.load(Ordering::Relaxed) ^ data == key {
                chosen = index;
                same = Some(unpack(data));
                break;
            }
            let worth = if data == 0 {
                -1_000
            } else {
                let entry = unpack(data);
                entry.depth - if entry.age == age { 0 } else { 100 }
            };
            if worth < lowest {
                lowest = worth;
                chosen = index;
            }
        }
        if let Some(old) = same
            && old.age == age
            && depth + 3 < old.depth
        {
            return; // on garde l'analyse plus profonde de la même position
        }
        let mv = if mv == 0 { same.map_or(0, |old| old.mv) } else { mv };
        let data = pack(mv, score, eval, depth, bound, age);
        let slot = &bucket[chosen];
        slot.key.store(key ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Relaxed);
    }

    /// Remplissage en ‰ (entrées de la recherche en cours), sur un échantillon.
    pub fn hashfull(&self) -> u32 {
        let age = self.current_age();
        let sample = self.buckets.len().min(500);
        let used = self.buckets[..sample]
            .iter()
            .flatten()
            .filter(|slot| {
                let data = slot.data.load(Ordering::Relaxed);
                data != 0 && unpack(data).age == age
            })
            .count();
        (used * 1000 / (2 * sample)) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_round_trip() {
        for (score, eval, depth, bound) in [
            (31_990, NO_EVAL, 0, Bound::Lower),
            (-31_990, -250, 64, Bound::Upper),
            (17, 12, 9, Bound::Exact),
        ] {
            let e = unpack(pack(1234, score, eval, depth, bound, 61));
            assert_eq!((e.mv, e.score, e.eval, e.depth, e.bound, e.age), (1234, score, eval, depth, bound, 61));
        }
    }

    #[test]
    fn moves_round_trip() {
        use shakmaty::Position;
        let pos = Chess::default();
        for m in pos.legal_moves() {
            assert_eq!(decode(&pos, encode(&m)), Some(m));
        }
    }
}
