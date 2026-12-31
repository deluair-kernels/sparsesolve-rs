use crate::{Csc, Error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuMethod {
    GilbertPeierls,
    Multifrontal,
}

#[derive(Debug)]
struct Columns {
    ptr: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl Columns {
    fn new(n: usize) -> Self {
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0);
        Self {
            ptr,
            entries: Vec::new(),
        }
    }

    fn finish(&mut self) {
        self.ptr.push(self.entries.len());
    }

    fn get(&self, k: usize) -> &[(usize, f64)] {
        &self.entries[self.ptr[k]..self.ptr[k + 1]]
    }

    // Bucket by destination, preserving source order within each bucket.
    fn scatter(
        n: usize,
        indices: impl Iterator<Item = usize>,
        entries: impl Iterator<Item = (usize, usize, f64)>,
    ) -> Self {
        let mut ptr = vec![0; n + 1];
        for j in indices {
            ptr[j + 1] += 1;
        }
        for j in 0..n {
            ptr[j + 1] += ptr[j];
        }
        let mut cursor = ptr[..n].to_vec();
        let mut out = vec![(0, 0.); ptr[n]];
        for (j, i, x) in entries {
            out[cursor[j]] = (i, x);
            cursor[j] += 1;
        }
        Self { ptr, entries: out }
    }
}

/// Partial-pivoted PAQ = LU. Both strict triangles address original rows,
/// so the workspace for the two substitutions is the right hand side itself.
#[derive(Debug)]
pub struct Lu {
    lower: Columns,
    upper: Columns,
    pivots: Vec<usize>,
    diagonal: Vec<f64>,
    swaps: Vec<(usize, usize)>,
}

const NONE: usize = usize::MAX;

impl Lu {
    pub(crate) fn factor(a: &Csc, order: &[usize], method: LuMethod) -> Result<Self, Error> {
        let n = a.n;
        let mut lu = Self {
            lower: Columns::new(n),
            upper: Columns::new(n),
            pivots: Vec::with_capacity(n),
            diagonal: Vec::with_capacity(n),
            swaps: Vec::new(),
        };
        match method {
            LuMethod::GilbertPeierls => lu.gilbert_peierls(a, order)?,
            LuMethod::Multifrontal => lu.multifrontal(a, order)?,
        }
        // Cycle decomposition of the final scatter from pivot rows to variables.
        let mut dest = vec![NONE; n];
        for (&r, &j) in lu.pivots.iter().zip(order) {
            dest[r] = j;
        }
        for start in 0..n {
            let mut r = start;
            while dest[r] != NONE && dest[r] != start {
                lu.swaps.push((start, dest[r]));
                r = std::mem::replace(&mut dest[r], NONE);
            }
            dest[r] = NONE;
        }
        Ok(lu)
    }

    /// Stored coefficients of both triangles, counting the implicit unit diagonal.
    pub fn nnz(&self) -> usize {
        self.lower.entries.len() + self.upper.entries.len() + 2 * self.pivots.len()
    }

    pub fn log_abs_det(&self) -> f64 {
        self.diagonal.iter().map(|d| d.abs().ln()).sum()
    }

    pub fn solve_in_place(&self, b: &mut [f64]) -> Result<(), Error> {
        if b.len() != self.pivots.len() {
            return Err(Error::Dimension);
        }
        for (k, &r) in self.pivots.iter().enumerate() {
            let v = b[r];
            for &(i, x) in self.lower.get(k) {
                b[i] -= x * v;
            }
        }
        for (k, &r) in self.pivots.iter().enumerate().rev() {
            b[r] /= self.diagonal[k];
            let v = b[r];
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            for &(i, x) in self.upper.get(k) {
                b[i] -= x * v;
            }
        }
        for &(i, j) in &self.swaps {
            b.swap(i, j);
        }
        Ok(())
    }

    fn gilbert_peierls(&mut self, a: &Csc, order: &[usize]) -> Result<(), Error> {
        let n = a.n;
        let mut pivot_index = vec![NONE; n];
        let mut marked = vec![NONE; n];
        let mut work = vec![0.; n];
        let mut stack = Vec::with_capacity(n);
        let mut post = Vec::with_capacity(n);
        let mut candidates = Vec::with_capacity(n);
        for (k, &j) in order.iter().enumerate() {
            post.clear();
            candidates.clear();
            for t in a.p[j]..a.p[j + 1] {
                let root = a.i[t];
                work[root] = a.x[t];
                if marked[root] == k {
                    continue;
                }
                marked[root] = k;
                stack.push((root, 0));
                // DFS only through previously factored columns. Unpivoted rows
                // are leaves and become the candidate set for this pivot.
                while let Some((r, offset)) = stack.last_mut() {
                    let c = pivot_index[*r];
                    if c == NONE {
                        candidates.push(*r);
                        stack.pop();
                    } else if let Some(&(i, _)) = self.lower.get(c).get(*offset) {
                        *offset += 1;
                        if marked[i] != k {
                            marked[i] = k;
                            stack.push((i, 0));
                        }
                    } else {
                        post.push(*r);
                        stack.pop();
                    }
                }
            }
            for &r in post.iter().rev() {
                let u = std::mem::take(&mut work[r]);
                if !u.is_finite() {
                    return Err(Error::NonFinite);
                }
                if u != 0. {
                    self.upper.entries.push((r, u));
                    for &(i, x) in self.lower.get(pivot_index[r]) {
                        work[i] -= x * u;
                    }
                }
            }
            self.upper.finish();
            let mut pivot = NONE;
            let mut diag = 0.0_f64;
            for &r in &candidates {
                let x = work[r];
                if !x.is_finite() {
                    return Err(Error::NonFinite);
                }
                if x.abs() > diag.abs() {
                    pivot = r;
                    diag = x;
                }
            }
            if pivot == NONE {
                return Err(Error::Singular(k));
            }
            pivot_index[pivot] = k;
            self.pivots.push(pivot);
            self.diagonal.push(diag);
            for &r in &candidates {
                let x = std::mem::take(&mut work[r]);
                if r != pivot && x != 0. {
                    self.lower.entries.push((r, x / diag));
                }
            }
            self.lower.finish();
        }
        Ok(())
    }

    fn multifrontal(&mut self, a: &Csc, order: &[usize]) -> Result<(), Error> {
        let n = a.n;
        // Each input row is an element, arriving at its first ordered column.
        let rows = Columns::scatter(
            n,
            a.i.iter().copied(),
            order
                .iter()
                .enumerate()
                .flat_map(|(k, &j)| (a.p[j]..a.p[j + 1]).map(move |t| (a.i[t], k, a.x[t]))),
        );
        let mut first_row = vec![NONE; n];
        let mut next_row = vec![NONE; n];
        for r in (0..n).rev() {
            if let Some(&(j, _)) = rows.get(r).first() {
                next_row[r] = std::mem::replace(&mut first_row[j], r);
            }
        }

        // Pending child Schur complements, bucketed by the leftmost
        // remaining column. Each active row belongs to exactly one element.
        let mut children = vec![NONE; n];
        let mut next_child = vec![NONE; n];
        let mut pending: Vec<Option<Front>> = std::iter::repeat_with(|| None).take(n).collect();
        let mut spare = Front::default();
        let mut slot = vec![NONE; n];
        let mut upper_rows = Columns::new(n);
        for k in 0..n {
            let mut front = std::mem::take(&mut spare);
            front.cols.clear();
            front.rows.clear();
            let mut r = first_row[k];
            while r != NONE {
                front.rows.push(r);
                for &(j, _) in rows.get(r) {
                    front.include(j, &mut slot);
                }
                r = next_row[r];
            }
            let mut child = children[k];
            while child != NONE {
                let block = pending[child].as_ref().unwrap();
                front.rows.extend_from_slice(&block.rows[1..]);
                for &j in &block.cols[1..] {
                    front.include(j, &mut slot);
                }
                child = next_child[child];
            }
            if front.rows.is_empty() {
                return Err(Error::Singular(k));
            }
            front.cols.sort_unstable();
            let width = front.cols.len();
            for (s, &j) in front.cols.iter().enumerate() {
                slot[j] = s;
            }
            front.data.clear();
            front.data.resize(width * front.rows.len(), 0.);
            let mut panels = front.data.chunks_exact_mut(width);
            r = first_row[k];
            while r != NONE {
                let row = panels.next().unwrap();
                for &(j, x) in rows.get(r) {
                    row[slot[j]] = x;
                }
                r = next_row[r];
            }
            child = children[k];
            while child != NONE {
                let block = pending[child].take().unwrap();
                for src in block.data.chunks_exact(block.cols.len()).skip(1) {
                    let row = panels.next().unwrap();
                    for (&j, &x) in block.cols[1..].iter().zip(&src[1..]) {
                        row[slot[j]] = x;
                    }
                }
                spare = block;
                child = next_child[child];
            }
            for &j in &front.cols {
                slot[j] = NONE;
            }

            let mut pivot = 0;
            let mut diag = 0.0_f64;
            for (s, row) in front.data.chunks_exact(width).enumerate() {
                if row[0].abs() > diag.abs() {
                    diag = row[0];
                    pivot = s;
                }
            }
            if diag == 0. {
                return Err(Error::Singular(k));
            }
            if pivot != 0 {
                front.rows.swap(0, pivot);
                let (top, bottom) = front.data.split_at_mut(pivot * width);
                top[..width].swap_with_slice(&mut bottom[..width]);
            }
            self.pivots.push(front.rows[0]);
            self.diagonal.push(diag);
            let (u, tail) = front.data.split_at_mut(width);
            for (&j, &v) in front.cols[1..].iter().zip(&u[1..]) {
                if v != 0. {
                    upper_rows.entries.push((j, v));
                }
            }
            upper_rows.finish();
            for (&i, row) in front.rows[1..].iter().zip(tail.chunks_exact_mut(width)) {
                if row[0] == 0. {
                    continue;
                }
                let l = row[0] / diag;
                self.lower.entries.push((i, l));
                for (x, &v) in row[1..].iter_mut().zip(&u[1..]) {
                    *x -= l * v;
                }
                if row[1..].iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite);
                }
            }
            self.lower.finish();
            if width > 1 && front.rows.len() > 1 {
                let parent = front.cols[1];
                next_child[k] = std::mem::replace(&mut children[parent], k);
                pending[k] = Some(front);
            } else {
                spare = front;
            }
        }
        self.upper = Columns::scatter(
            n,
            upper_rows.entries.iter().map(|t| t.0),
            self.pivots
                .iter()
                .enumerate()
                .flat_map(|(k, &r)| upper_rows.get(k).iter().map(move |&(j, x)| (j, r, x))),
        );
        Ok(())
    }
}

#[derive(Default)]
struct Front {
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Vec<f64>,
}

impl Front {
    fn include(&mut self, j: usize, slot: &mut [usize]) {
        if slot[j] == NONE {
            slot[j] = 0;
            self.cols.push(j);
        }
    }
}
