//! Repeated natural-order five-point Dirichlet solves, excluding factorization.
use sparsesolve_core::{Csc, LuMethod, Ordering};
use std::{hint::black_box, time::Instant};
fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|x| x.parse::<usize>().unwrap());
    let (side, runs, batch) = (
        args.next().unwrap(),
        args.next().unwrap(),
        args.next().unwrap(),
    );
    let n = side * side;
    let mut entries = Vec::with_capacity(n * 5);
    let mut rhs = vec![0.; n];
    let parabola = |i: usize| (i + 1) * (side - i);
    for (j, v) in rhs.iter_mut().enumerate() {
        entries.push((j, j, 4.));
        for d in [1, side] {
            if j >= d && (d == side || j % side != 0) {
                entries.extend([(j, j - d, -1.), (j - d, j, -1.)]);
            }
        }
        *v = 2. * (parabola(j / side) + parabola(j % side)) as f64;
    }
    let a = Csc::from_triplets(n, entries).unwrap();
    let lu = a
        .analyze(Ordering::Natural)
        .lu(&a, LuMethod::GilbertPeierls)
        .unwrap();
    let mut x = rhs.clone();
    for run in 0..runs + 2 {
        let start = Instant::now();
        for _ in 0..batch {
            x.copy_from_slice(&rhs);
            lu.solve_in_place(black_box(&mut x)).unwrap();
            black_box(&x);
        }
        let ns = start.elapsed().as_nanos();
        if run >= 2 {
            println!("{ns}")
        }
    }
    println!("{}", lu.nnz());
    for v in x {
        println!("{v:.17e}")
    }
}
