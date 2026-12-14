//! Ranking math: Okapi BM25, cosine similarity, Reciprocal Rank Fusion.

use std::collections::HashMap;

/// BM25 term-frequency saturation.
pub const BM25_K1: f32 = 1.5;
/// BM25 document-length normalization strength.
pub const BM25_B: f32 = 0.75;
/// RRF smoothing constant (Cormack et al., 2009).
pub const RRF_K: f32 = 60.0;

/// BM25 inverse document frequency (the "+1" variant, always positive):
/// `ln(1 + (N - df + 0.5) / (df + 0.5))`.
pub fn idf(n_docs: u32, doc_freq: u32) -> f32 {
    let n = n_docs as f32;
    let df = doc_freq as f32;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// One term's Okapi BM25 contribution for a document:
/// `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`.
pub fn bm25_term(tf: u32, doc_len: u32, avg_doc_len: f32, idf: f32) -> f32 {
    let tf = tf as f32;
    let len_ratio = if avg_doc_len > 0.0 { doc_len as f32 / avg_doc_len } else { 1.0 };
    let norm = 1.0 - BM25_B + BM25_B * len_ratio;
    idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * norm)
}

/// Dot product. For L2-normalized vectors this *is* cosine similarity.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn l2_norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Scale `v` to unit length in place. Returns `false` (leaving `v` untouched)
/// for zero or non-finite vectors, which have no direction.
pub fn l2_normalize(v: &mut [f32]) -> bool {
    let norm = l2_norm(v);
    if !norm.is_finite() || norm <= f32::EPSILON {
        return false;
    }
    v.iter_mut().for_each(|x| *x /= norm);
    true
}

/// Cosine similarity for arbitrary (not necessarily normalized) vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let denom = l2_norm(a) * l2_norm(b);
    if denom <= f32::EPSILON {
        0.0
    } else {
        dot(a, b) / denom
    }
}

/// RRF contribution of a 1-based `rank`: `1 / (k + rank)`.
pub fn rrf_contribution(rank: usize, k: f32) -> f32 {
    1.0 / (k + rank as f32)
}

/// Weighted Reciprocal Rank Fusion over ranked id lists (best first).
/// `score(d) = Σ weight_i / (k + rank_i(d))`; lists with weight `<= 0` are
/// ignored so `alpha = 1.0` / `0.0` degrade to a single ranking.
pub fn reciprocal_rank_fusion(lists: &[(&[u32], f32)], k: f32) -> Vec<(u32, f32)> {
    let mut acc: HashMap<u32, f32> = HashMap::new();
    for &(list, weight) in lists {
        if weight <= 0.0 {
            continue;
        }
        for (i, &doc) in list.iter().enumerate() {
            *acc.entry(doc).or_insert(0.0) += weight * rrf_contribution(i + 1, k);
        }
    }
    let mut fused: Vec<(u32, f32)> = acc.into_iter().collect();
    rank_desc(&mut fused);
    fused
}

/// Sort `(id, score)` pairs best-first; ties broken by id for determinism.
pub fn rank_desc(scored: &mut [(u32, f32)]) {
    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn idf_rewards_rare_terms() {
        assert!(idf(100, 1) > idf(100, 10));
        assert!(idf(100, 10) > idf(100, 90));
        assert!(idf(100, 100) > 0.0, "+1 variant never goes negative");
        assert!(close(idf(6, 1), (1.0f32 + 5.5 / 1.5).ln()));
    }

    #[test]
    fn bm25_saturates_tf_and_penalizes_length() {
        let i = idf(10, 2);
        let s1 = bm25_term(1, 100, 100.0, i);
        let s2 = bm25_term(2, 100, 100.0, i);
        let s10 = bm25_term(10, 100, 100.0, i);
        assert!(s2 > s1 && s10 > s2);
        assert!(s10 < i * (BM25_K1 + 1.0), "bounded by idf*(k1+1)");
        assert!(s2 - s1 > s10 - bm25_term(9, 100, 100.0, i), "diminishing returns");
        // Same tf, longer document -> lower score.
        assert!(bm25_term(1, 50, 100.0, i) > bm25_term(1, 200, 100.0, i));
        // At avg length the normalization factor is exactly 1.
        assert!(close(bm25_term(1, 100, 100.0, i), i * 2.5 / 2.5));
    }

    #[test]
    fn cosine_and_normalization() {
        let mut v = vec![3.0, 4.0];
        assert!(l2_normalize(&mut v));
        assert!(close(v[0], 0.6) && close(v[1], 0.8));
        assert!(close(cosine(&[1.0, 0.0], &[10.0, 0.0]), 1.0));
        assert!(close(cosine(&[1.0, 0.0], &[0.0, 5.0]), 0.0));
        assert!(close(cosine(&[1.0, 0.0], &[-2.0, 0.0]), -1.0));
        let mut zero = vec![0.0, 0.0];
        assert!(!l2_normalize(&mut zero));
    }

    #[test]
    fn rrf_blends_rankings() {
        let bm25 = [1u32, 2, 3];
        let vector = [3u32, 2, 1];
        let fused = reciprocal_rank_fusion(&[(&bm25, 0.5), (&vector, 0.5)], RRF_K);
        // doc 2 is 2nd in both: 1/62. docs 1 & 3: .5/61 + .5/63 (slightly higher).
        let score = |id| fused.iter().find(|(d, _)| *d == id).unwrap().1;
        assert!(close(score(2), 1.0 / 62.0));
        assert!(close(score(1), 0.5 / 61.0 + 0.5 / 63.0));
        assert_eq!(fused[0].0, 1, "tie between 1 and 3 broken by id");

        // alpha = 1.0 -> only the first list counts.
        let pure = reciprocal_rank_fusion(&[(&bm25, 1.0), (&[9u32], 0.0)], RRF_K);
        assert_eq!(pure.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2, 3]);
    }
}
