use crate::{Error, Landmarks, Search};
use rand::{RngExt, SeedableRng, rngs::StdRng};

// A random directed graph with `n` nodes, ~`m` edges of weight 1 to 10, as adjacency lists.
fn random_graph(rng: &mut StdRng, n: usize, m: usize) -> Vec<Vec<(usize, u64)>> {
    let mut out = vec![vec![]; n];
    for _ in 0..m {
        let (a, b) = (rng.random_range(0..n), rng.random_range(0..n));
        out[a].push((b, rng.random_range(1..=10)));
    }
    out
}

// The cheapest cost from the starts to every node (Bellman-Ford).
fn distances(graph: &[Vec<(usize, u64)>], starts: &[(usize, u64)]) -> Vec<Option<u64>> {
    let mut d = vec![None; graph.len()];
    for &(s, c) in starts {
        d[s] = Some(d[s].map_or(c, |x: u64| x.min(c)));
    }
    for _ in 0..graph.len() {
        for a in 0..graph.len() {
            let Some(da) = d[a] else { continue };
            for &(b, w) in &graph[a] {
                if d[b].is_none_or(|db| da + w < db) {
                    d[b] = Some(da + w);
                }
            }
        }
    }
    d
}

#[test]
fn cheapest_paths_match_bellman_ford() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut search = Search::<usize, u64, u64>::new();
    for _ in 0..200 {
        let n = rng.random_range(2..60);
        let m = rng.random_range(0..4 * n);
        let graph = random_graph(&mut rng, n, m);
        let starts = [(rng.random_range(0..n), 0), (rng.random_range(0..n), rng.random_range(0..5))];
        let expected = distances(&graph, &starts);
        let goal = rng.random_range(0..n);
        let result = search.run(starts, |&a, _, out| out.extend(graph[a].iter().map(|&(b, w)| (b, w, w))), |_| 0, |&a| a == goal);
        match expected[goal] {
            None => assert_eq!(result, Err(Error::NoPath)),
            Some(cost) => {
                let path = result.unwrap();
                assert_eq!(path.cost, cost);
                assert_eq!(path.edges.len() + 1, path.nodes.len());
                let start = starts.iter().filter(|s| s.0 == path.nodes[0]).map(|s| s.1).min().unwrap();
                assert_eq!(start + path.edges.iter().sum::<u64>(), cost);
                for (pair, &w) in path.nodes.windows(2).zip(&path.edges) {
                    assert!(graph[pair[0]].contains(&(pair[1], w)));
                }
            }
        }
        // The dense search, from both starts at once (at zero), to every node: the same distances, along paths whose
        // steps are edges.
        let sources = [starts[0].0, starts[1].0];
        let expected = distances(&graph, &sources.map(|s| (s, 0)));
        let paths = crate::shortest_paths(n, sources, |a| graph[a].iter().map(|&(b, w)| (b, w as f64)), |_| false);
        for (v, &d) in expected.iter().enumerate() {
            assert_eq!(paths.distance[v], d.map_or(f64::INFINITY, |d| d as f64));
            let path = paths.path_to(v);
            assert_eq!(path.is_empty(), d.is_none());
            if let Some(d) = d {
                assert!(sources.contains(&path[0]) && path[path.len() - 1] == v);
                let length: u64 = path.windows(2).map(|p| graph[p[0]].iter().filter(|e| e.0 == p[1]).map(|e| e.1).min().unwrap()).sum();
                assert_eq!(length, d);
            }
        }
    }
}

#[test]
fn landmark_bounds_are_admissible() {
    let mut rng = StdRng::seed_from_u64(2);
    let mut search = Search::<usize, f64>::new();
    for _ in 0..100 {
        let n = rng.random_range(2..60);
        let m = rng.random_range(0..4 * n);
        let graph = random_graph(&mut rng, n, m);
        let landmarks = Landmarks::new(n, 4, |v, out| out.extend(graph[v].iter().map(|&(w, c)| (w, c as f64))));
        let source = rng.random_range(0..n);
        let exact = distances(&graph, &[(source, 0)]);
        for (t, &exact_t) in exact.iter().enumerate() {
            let bound = landmarks.bound(source, t);
            match exact_t {
                Some(d) => assert!(bound <= d as f64 + 1e-9, "{bound} > {d}"),
                None => assert!(bound >= 0.),
            }
            let towards = landmarks.towards(t);
            let path = search.run([(source, 0.)], |&a, _, out| out.extend(graph[a].iter().map(|&(b, w)| (b, w as f64, ()))), |&a| towards(a), |&a| a == t);
            assert_eq!(path.ok().map(|p| p.cost), exact[t].map(|d| d as f64));
        }
    }
}

#[test]
fn lexicographic_costs() {
    // Two routes from 0 to 3 tie on the first cost; the second (through 2) wins on the second cost. A step never returns
    // along its edge.
    let graph: [&[(u8, (u32, u32))]; 4] = [&[(1, (1, 1)), (2, (1, 0))], &[(3, (1, 0)), (0, (1, 0))], &[(3, (1, 0))], &[]];
    let mut search = Search::<u8, (u32, u32), (u8, u8)>::new();
    let path = search
        .run(
            [(0, (0, 0))],
            |&a, edge, out| {
                let back = edge.map(|&(from, _)| from);
                out.extend(graph[a as usize].iter().filter(|s| Some(s.0) != back).map(|&(b, c)| (b, c, (a, b))));
            },
            |_| (0, 0),
            |&a| a == 3,
        )
        .unwrap();
    assert_eq!(path.nodes, [0, 2, 3]);
    assert_eq!(path.edges, [(0, 2), (2, 3)]);
    assert_eq!(path.cost, (2, 0));
}

#[test]
fn limits_stop_the_search() {
    let mut search = Search::<u64, u64>::new().limit(100, usize::MAX);
    let result = search.run([(0, 0)], |&a, _, out| out.push((a + 1, 1, ())), |_| 0, |_| false);
    assert_eq!(result, Err(Error::Limit));
    assert_eq!(search.expanded(), 101);
}
