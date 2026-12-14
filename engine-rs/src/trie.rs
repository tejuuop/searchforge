//! Prefix trie (arena-allocated) with weighted terminals.
//!
//! Used twice by the index:
//! * over surface words, for instant prefix autocomplete;
//! * over stemmed index terms, for Levenshtein fuzzy expansion (`<= 2` edits)
//!   using the classic "one DP row per trie edge" walk, which prunes whole
//!   subtrees as soon as every cell in the row exceeds the edit budget.

use serde::{Deserialize, Serialize};

/// Hard cap on fuzzy edit distance.
pub const MAX_EDIT_DISTANCE: usize = 2;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Node {
    /// Children sorted by char, for binary search.
    children: Vec<(char, u32)>,
    /// Terminal weight (document frequency). `0` = not a word end.
    weight: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trie {
    nodes: Vec<Node>,
    words: usize,
}

/// A fuzzy match produced by [`Trie::fuzzy_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzyMatch {
    pub term: String,
    pub distance: usize,
    pub weight: u32,
}

impl Default for Trie {
    fn default() -> Self {
        Self::new()
    }
}

struct FuzzyCtx<'a> {
    target: &'a [char],
    max_dist: usize,
    buf: String,
    out: Vec<FuzzyMatch>,
}

impl Trie {
    pub fn new() -> Self {
        Self { nodes: vec![Node::default()], words: 0 }
    }

    /// Number of distinct words with positive weight.
    pub fn len(&self) -> usize {
        self.words
    }

    pub fn is_empty(&self) -> bool {
        self.words == 0
    }

    fn child(&self, node: u32, c: char) -> Option<u32> {
        let children = &self.nodes[node as usize].children;
        children
            .binary_search_by_key(&c, |&(ch, _)| ch)
            .ok()
            .map(|i| children[i].1)
    }

    fn find(&self, word: &str) -> Option<u32> {
        word.chars().try_fold(0u32, |node, c| self.child(node, c))
    }

    /// Add `delta` to the weight of `word`, creating it if needed.
    pub fn insert(&mut self, word: &str, delta: u32) {
        if word.is_empty() || delta == 0 {
            return;
        }
        let mut node = 0u32;
        for c in word.chars() {
            node = match self.child(node, c) {
                Some(next) => next,
                None => {
                    let next = self.nodes.len() as u32;
                    self.nodes.push(Node::default());
                    let children = &mut self.nodes[node as usize].children;
                    let pos = children.binary_search_by_key(&c, |&(ch, _)| ch).unwrap_err();
                    children.insert(pos, (c, next));
                    next
                }
            };
        }
        let n = &mut self.nodes[node as usize];
        if n.weight == 0 {
            self.words += 1;
        }
        n.weight += delta;
    }

    /// Subtract `delta` from the weight of `word`. Returns `false` if absent.
    /// Nodes are left in place (cheap tombstoning); the word stops matching
    /// once its weight reaches zero.
    pub fn decrement(&mut self, word: &str, delta: u32) -> bool {
        let Some(node) = self.find(word) else { return false };
        let n = &mut self.nodes[node as usize];
        if n.weight == 0 {
            return false;
        }
        n.weight = n.weight.saturating_sub(delta);
        if n.weight == 0 {
            self.words -= 1;
        }
        true
    }

    /// Weight of `word` (0 if absent).
    pub fn weight(&self, word: &str) -> u32 {
        self.find(word).map_or(0, |n| self.nodes[n as usize].weight)
    }

    /// All words starting with `prefix`, best first: weight desc, then shorter,
    /// then alphabetical. Returns at most `limit` entries.
    pub fn prefix_search(&self, prefix: &str, limit: usize) -> Vec<(String, u32)> {
        if limit == 0 || prefix.is_empty() {
            return Vec::new();
        }
        let Some(start) = self.find(prefix) else { return Vec::new() };
        let mut out = Vec::new();
        let mut buf = prefix.to_string();
        self.collect(start, &mut buf, &mut out);
        out.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then(a.0.len().cmp(&b.0.len()))
                .then_with(|| a.0.cmp(&b.0))
        });
        out.truncate(limit);
        out
    }

    fn collect(&self, node: u32, buf: &mut String, out: &mut Vec<(String, u32)>) {
        let n = &self.nodes[node as usize];
        if n.weight > 0 {
            out.push((buf.clone(), n.weight));
        }
        for &(c, child) in &n.children {
            buf.push(c);
            self.collect(child, buf, out);
            buf.pop();
        }
    }

    /// Every word within `max_dist` (capped at [`MAX_EDIT_DISTANCE`])
    /// Levenshtein edits of `word`, sorted by distance asc, weight desc, term.
    pub fn fuzzy_search(&self, word: &str, max_dist: usize) -> Vec<FuzzyMatch> {
        let target: Vec<char> = word.chars().collect();
        let mut ctx = FuzzyCtx {
            target: &target,
            max_dist: max_dist.min(MAX_EDIT_DISTANCE),
            buf: String::new(),
            out: Vec::new(),
        };
        let first_row: Vec<usize> = (0..=target.len()).collect();
        for &(c, child) in &self.nodes[0].children {
            self.fuzzy_walk(child, c, &first_row, &mut ctx);
        }
        let mut out = ctx.out;
        out.sort_unstable_by(|a, b| {
            a.distance
                .cmp(&b.distance)
                .then(b.weight.cmp(&a.weight))
                .then_with(|| a.term.cmp(&b.term))
        });
        out
    }

    fn fuzzy_walk(&self, node: u32, c: char, prev: &[usize], ctx: &mut FuzzyCtx<'_>) {
        let cols = ctx.target.len() + 1;
        let mut row = Vec::with_capacity(cols);
        row.push(prev[0] + 1);
        for i in 1..cols {
            let insert = row[i - 1] + 1;
            let delete = prev[i] + 1;
            let replace = prev[i - 1] + usize::from(ctx.target[i - 1] != c);
            row.push(insert.min(delete).min(replace));
        }
        ctx.buf.push(c);
        let n = &self.nodes[node as usize];
        let dist = row[cols - 1];
        if dist <= ctx.max_dist && n.weight > 0 {
            ctx.out.push(FuzzyMatch { term: ctx.buf.clone(), distance: dist, weight: n.weight });
        }
        // Prune: if no cell can still reach the budget, no descendant can.
        if row.iter().copied().min().unwrap_or(usize::MAX) <= ctx.max_dist {
            for &(next_c, child) in &n.children {
                self.fuzzy_walk(child, next_c, &row, ctx);
            }
        }
        ctx.buf.pop();
    }

    /// Rough heap footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<Node>()
            + self
                .nodes
                .iter()
                .map(|n| n.children.capacity() * std::mem::size_of::<(char, u32)>())
                .sum::<usize>()
    }
}

/// Plain two-row Levenshtein edit distance (insert/delete/substitute = 1).
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + usize::from(ca != cb));
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trie(words: &[(&str, u32)]) -> Trie {
        let mut t = Trie::new();
        for &(w, n) in words {
            t.insert(w, n);
        }
        t
    }

    #[test]
    fn prefix_autocomplete_ranks_by_weight() {
        let t = trie(&[("rust", 10), ("rustc", 3), ("rustup", 5), ("ruby", 7), ("python", 9)]);
        let got = t.prefix_search("rus", 10);
        assert_eq!(
            got,
            vec![("rust".into(), 10), ("rustup".into(), 5), ("rustc".into(), 3)]
        );
        assert_eq!(t.prefix_search("ru", 2), vec![("rust".into(), 10), ("ruby".into(), 7)]);
        assert!(t.prefix_search("java", 5).is_empty());
        assert!(t.prefix_search("", 5).is_empty());
    }

    #[test]
    fn insert_accumulates_and_decrement_removes() {
        let mut t = trie(&[("index", 1), ("index", 1), ("indexer", 1)]);
        assert_eq!(t.len(), 2);
        assert_eq!(t.weight("index"), 2);
        assert!(t.decrement("index", 2));
        assert_eq!(t.weight("index"), 0);
        assert_eq!(t.len(), 1);
        assert_eq!(t.prefix_search("ind", 5), vec![("indexer".into(), 1)]);
        assert!(!t.decrement("missing", 1));
    }

    #[test]
    fn levenshtein_known_values() {
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("flaw", "lawn"), 2);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("rust", "rust"), 0);
        assert_eq!(levenshtein("databse", "database"), 1);
    }

    #[test]
    fn fuzzy_search_matches_bruteforce_levenshtein() {
        let words = ["database", "databases", "datastore", "date", "postgres", "data", "rust"];
        let t = trie(&words.map(|w| (w, 1)));
        for query in ["databse", "dta", "postgers", "rsut", "xyz"] {
            for max in 0..=2 {
                let mut got: Vec<String> =
                    t.fuzzy_search(query, max).into_iter().map(|m| m.term).collect();
                got.sort();
                let mut want: Vec<String> = words
                    .iter()
                    .filter(|w| levenshtein(query, w) <= max)
                    .map(|w| w.to_string())
                    .collect();
                want.sort();
                assert_eq!(got, want, "query={query} max={max}");
            }
        }
    }

    #[test]
    fn fuzzy_search_orders_by_distance_then_weight_and_caps_at_two() {
        let t = trie(&[("cache", 1), ("catch", 9), ("cached", 4)]);
        let got = t.fuzzy_search("cach", 5); // budget is capped to 2
        let summary: Vec<(&str, usize)> =
            got.iter().map(|m| (m.term.as_str(), m.distance)).collect();
        // catch & cache are both 1 edit away; catch wins on weight.
        assert_eq!(summary, vec![("catch", 1), ("cache", 1), ("cached", 2)]);
        assert!(t.fuzzy_search("zzzzzz", 5).is_empty());
    }
}
