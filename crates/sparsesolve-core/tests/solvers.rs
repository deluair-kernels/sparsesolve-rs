use sparsesolve_core::*;
const ORDERS: [Ordering; 4] = [
    Ordering::Natural,
    Ordering::Amd,
    Ordering::Colamd,
    Ordering::NestedDissection,
];

#[test]
fn grid_reuse_and_refinement() {
    let side = 13;
    let n = side * side;
    let mut entries = vec![];
    let mut rhs = vec![0.; n];
    for i in 0..n {
        entries.push((i, i, 4.));
        rhs[i] += 4. * (i + 1) as f64;
        for d in [1, side] {
            if i >= d && (d == side || i % side != 0) {
                entries.extend([(i, i - d, -1.), (i - d, i, -1.)]);
                rhs[i] -= (i - d + 1) as f64;
                rhs[i - d] -= (i + 1) as f64;
            }
        }
    }
    let a = Csc::from_triplets(n, entries).unwrap();
    let twice = a
        .with_values(a.values().iter().map(|x| 2. * x).collect())
        .unwrap();
    for order in ORDERS {
        let s = a.analyze(order).symbolic(&a).unwrap();
        assert_eq!(s.parents().iter().filter(|x| x.is_none()).count(), 1);
        assert_eq!(
            s.supernodes().flatten().collect::<Vec<_>>(),
            (0..n).collect::<Vec<_>>()
        );
        assert!(s.supernodes().any(|p| p.len() > 1));
        for (matrix, scale) in [(&a, 1.), (&twice, 0.5)] {
            let mut x = rhs.clone();
            s.factor(matrix).unwrap().solve_in_place(&mut x).unwrap();
            let m = s.mixed(matrix).unwrap().solve(&rhs, 1e-14, 8).unwrap();
            assert!(m.converged && m.corrections > 0);
            for (j, (u, v)) in x.iter().zip(m.x).enumerate() {
                let expected = (j + 1) as f64 * scale;
                assert!((u - expected).abs() < 1e-9 && (v - expected).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn zero_diagonal_and_signed_regularization() {
    let a = Csc::from_csr(3, vec![0, 1, 2, 3], vec![1, 0, 2], vec![2., 2., 0.]).unwrap();
    for pivot in [Pivot::BunchKaufman, Pivot::Rook] {
        let s = a.analyze(Ordering::Natural);
        assert!(matches!(
            s.ldl(&a, pivot, Default::default()),
            Err(Error::Singular(_))
        ));
        let l = s
            .ldl(
                &a,
                pivot,
                Regularization {
                    static_shift: 0.125,
                    dynamic_floor: 0.25,
                    signs: vec![1, -1, -1],
                },
            )
            .unwrap();
        assert_eq!(l.diagonal_shifts(), [0.125, -0.125, -0.25]);
        assert_eq!(l.inertia(), (1, 2, 0));
        let mut b = [4.125, 1.75, -0.75];
        l.solve_in_place(&mut b).unwrap();
        for (v, w) in b.into_iter().zip([1., 2., 3.]) {
            assert!((v - w).abs() < 1e-14)
        }
    }
}
#[test]
fn pivoted_csr() {
    let a = Csc::from_csr(
        3,
        vec![0, 1, 3, 5],
        vec![1, 0, 2, 0, 1],
        vec![3., 2., 4., 1., 1.],
    )
    .unwrap();
    for order in ORDERS {
        for method in [LuMethod::GilbertPeierls, LuMethod::Multifrontal] {
            let f = a.analyze(order).lu(&a, method).unwrap();
            let mut x = [6., 14., 3.];
            f.solve_in_place(&mut x).unwrap();
            assert_eq!(x, [1., 2., 3.]);
            assert!((f.log_abs_det() - 12f64.ln()).abs() < 1e-14);
        }
    }
}
#[test]
fn invalid_structure_and_failed_factorizations() {
    assert!(Csc::new(2, vec![0, 2, 1], vec![0], vec![0.]).is_err());
    assert!(Csc::new(1, vec![0, 2], vec![0, 0], vec![0., 1.]).is_err());
    assert!(Csc::from_triplets(1, vec![(0, 0, f64::NAN)]).is_err());
    let a = Csc::from_triplets(2, vec![(0, 0, 1.), (0, 0, 2.), (1, 1, -2.)]).unwrap();
    assert_eq!(a.values(), [3., -2.]);
    let s = a.analyze(Ordering::Natural).symbolic(&a).unwrap();
    assert!(matches!(s.factor(&a), Err(Error::NotPositiveDefinite(1))));
    let b = Csc::from_triplets(2, vec![(0, 1, 1.)]).unwrap();
    assert!(matches!(s.factor(&b), Err(Error::PatternMismatch)));
    assert!(matches!(
        b.analyze(Ordering::Amd).symbolic(&b),
        Err(Error::NotSymmetric)
    ));
    for m in [LuMethod::GilbertPeierls, LuMethod::Multifrontal] {
        assert!(matches!(
            b.analyze(Ordering::Colamd).lu(&b, m),
            Err(Error::Singular(_))
        ));
    }
}
