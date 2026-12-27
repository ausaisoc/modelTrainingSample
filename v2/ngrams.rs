//! Reference row selection for a future memory experiment. No weights are loaded.
const BANK: u32 = 65536;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct History(Option<u32>, Option<u32>);
impl History {
    // Consume the input at t once, then use these rows in both passes predicting t+1.
    pub fn consume(&mut self, id: u32, payload: bool) -> [Option<u32>; 8] {
        let mut rows = [None; 8];
        if !payload {
            *self = Self::default();
            return rows;
        }
        for (i, slot) in rows.iter_mut().enumerate() {
            let mut hash = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
            let tokens = [self.0, self.1, Some(id)];
            let suffix = &tokens[if i < 4 { 1 } else { 0 }..];
            if suffix.iter().any(Option::is_none) {
                continue;
            }
            for token in suffix.iter().flatten() {
                hash = (hash ^ *token as u64).wrapping_mul(0xbf58476d1ce4e5b9);
                hash ^= hash >> 31;
            }
            *slot = Some(i as u32 * BANK + (hash >> 48) as u32);
        }
        *self = Self(self.1, Some(id));
        rows
    }
}

#[test]
fn causal_windows_and_boundaries() {
    let mut h = History::default();
    assert_eq!(h.consume(1, true), [None; 8]);
    let two = h.consume(2, true);
    assert!(two[..4].iter().all(Option::is_some));
    assert!(two[4..].iter().all(Option::is_none));
    let three = h.consume(3, true);
    for (i, id) in three.iter().enumerate() {
        assert_eq!(id.unwrap() / BANK, i as u32);
    }
    let mut shorter = History::default();
    shorter.consume(2, true);
    assert_eq!(shorter.consume(3, true)[..4], three[..4]);
    assert_eq!(h.consume(0, false), [None; 8]);
    assert_eq!(h.consume(4, true), [None; 8]);
}
