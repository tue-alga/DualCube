use super::*;

#[test]
fn nonfinite_system() {
    let path =
        dualcube_tests::mesh("tetrahedron.obj");
    let mesh = Mesh::<CONTRACTION>::from_obj(&path).unwrap().0;
    let mut state = ContractionState::new(&mesh);
    contract_once(&mut state).unwrap();
    assert!(state.solver.is_factorized());
    let previous = state.positions.clone();

    state.wl = f64::INFINITY;
    contract_once(&mut state).unwrap();

    assert!(state.unstable);
    assert_eq!(state.positions, previous);
}

#[test]
fn writes_positions() {
    let path =
        dualcube_tests::mesh("blub_crane.obj");
    let mesh = Mesh::<CONTRACTION>::from_obj(&path).unwrap().0;
    let contracted = run(&mesh, 3, DEFAULT_STEP).unwrap();
    let mut state = ContractionState::new(&mesh);
    for _ in 0..3 {
        contract_once(&mut state).unwrap();
    }
    for (&v, &position) in state.vert_ids.iter().zip(&state.positions) {
        assert_eq!(contracted.position(v), position);
    }
}

#[test]
fn stages_in_order() {
    let path =
        dualcube_tests::mesh("blub_crane.obj");
    let mesh = Mesh::<CONTRACTION>::from_obj(&path).unwrap().0;
    let (contracted, stages) = run_with_stages(&mesh, 3, DEFAULT_STEP).unwrap();
    assert_eq!(stages.len(), 4);
    let vertices = mesh.vert_ids();
    for (i, &v) in vertices.iter().enumerate() {
        assert_eq!(stages[0][i], mesh.position(v));
        assert_eq!(stages[3][i], contracted.position(v));
    }
    assert_ne!(stages[1], stages[0]);
}
