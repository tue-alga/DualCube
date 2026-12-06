//! Turns of loops at input edges, taken out before drawing.
//!
//! A loop may cross an input edge and cross it right back, with nothing between its two crossings on the edge: it
//! bounds a face of nothing but the edge (a turn). Pulling it back across the edge changes nothing of the loops (no
//! crossing with another loop, no region), but leaving it in makes the drawing put the turn ever closer to the edge
//! the deeper turns nest in each other, until it lies on the edge, and loops on an edge overlap. So `realize` draws a
//! map without turns: every turn is undone, innermost first, until none is left.

use super::*;

impl LoopMap {
    /// The map with every turn of a loop at an input edge undone (see the module).
    pub(crate) fn without_turns(&self) -> Self {
        let mut map = self.clone();
        let mut dead_halves = vec![false; map.halves.len()];
        let mut dead_faces = vec![false; map.faces.len()];
        loop {
            let mut undone = false;
            for f in 0..map.faces.len() {
                if !dead_faces[f] && map.undo_turn(f, &mut dead_halves, &mut dead_faces) {
                    undone = true;
                }
            }
            if !undone {
                break;
            }
        }
        if dead_halves.iter().any(|&d| d) {
            map.compact(&dead_halves, &dead_faces);
        }
        map
    }

    // The half-edges around face `f`, from its first.
    fn cycle(&self, f: usize) -> Vec<usize> {
        let start = self.faces[f].half;
        let mut result = vec![start];
        let mut h = self.halves[start].next;
        while h != start {
            result.push(h);
            h = self.halves[h].next;
        }
        result
    }

    // Undo the turn that bounds face `f`, if it is one: a single loop piece, between two crossings of the loop with one
    // input edge, and pieces of that edge through nothing else. False if it is none, or the faces around it are not
    // as a turn has them.
    fn undo_turn(&mut self, f: usize, dead_halves: &mut Vec<bool>, dead_faces: &mut Vec<bool>) -> bool {
        let cycle = self.cycle(f);
        let loops: Vec<usize> = cycle.iter().copied().filter(|&h| self.halves[h].piece.wall().is_some()).collect();
        let [turn] = loops[..] else {
            return false;
        };
        let Piece::Loop(id, forward) = self.halves[turn].piece else {
            return false;
        };
        let mut edge = None;
        for &h in &cycle {
            if h == turn {
                continue;
            }
            let Piece::Mesh(e) = self.halves[h].piece else {
                return false;
            };
            if edge.is_some_and(|edge| edge != e) {
                return false;
            }
            edge = Some(e);
        }
        if edge.is_none() {
            return false;
        }
        let (a, b) = (self.halves[turn].origin, self.target(turn));
        // (Between its ends, the edge passes only vertices of nothing else.)
        for &h in &cycle {
            let v = self.halves[h].origin;
            if v != a && v != b && (self.points[v] != Point::Other || self.outgoing(v).len() != 2) {
                return false;
            }
        }
        if a == b || self.points[a] != Point::OnEdge || self.points[b] != Point::OnEdge || self.outgoing(a).len() != 4 || self.outgoing(b).len() != 4 {
            return false;
        }
        // The pieces of the loop before and after the turn, leaving its ends.
        let back = self.halves[turn].twin;
        let other = |map: &Self, v: usize, not: usize| map.outgoing(v).into_iter().find(|&h| h != not && map.halves[h].piece.wall() == Some(id));
        let (Some(to_x), Some(to_y)) = (other(self, a, turn), other(self, b, back)) else {
            return false;
        };
        let (x, y) = (self.target(to_x), self.target(to_y));
        if x == y || x == b || y == a {
            return false;
        }
        // The faces: the turn and the one beyond it in its triangle; on the other side of the edge, the one between
        // the pieces before and after the turn, and those beside them.
        let beyond = self.halves[back].face;
        let sides = |map: &Self, h: usize| [map.halves[h].face, map.halves[map.halves[h].twin].face];
        let (s1, s2) = (sides(self, to_x), sides(self, to_y));
        let mut all = vec![s1[0], s1[1], s2[0], s2[1]];
        all.sort_unstable();
        all.dedup();
        if beyond == f || s1[0] == s1[1] || s2[0] == s2[1] || all.len() != 3 || all.contains(&f) || all.contains(&beyond) {
            return false;
        }
        let merged = self.remove_edge(turn, dead_halves, dead_faces);
        debug_assert_eq!(merged, beyond);
        // (Both removals keep the face on the side of the twin: the second keeps the first's face or merges it away.)
        let first = self.remove_edge(to_x, dead_halves, dead_faces);
        let merged = self.remove_edge(to_y, dead_halves, dead_faces);
        debug_assert!(first == merged || dead_faces[first]);
        let find = |map: &Self, v: usize| map.outgoing(v).into_iter().find(|&h| map.halves[h].face == merged);
        let (Some(hx), Some(hy)) = (find(self, x), find(self, y)) else {
            unreachable!("both ends of the joined pieces lie on the joined face");
        };
        self.connect(hx, hy, Piece::Loop(id, forward));
        dead_halves.extend([false, false]);
        dead_faces.push(false);
        self.points[a] = Point::Other;
        self.points[b] = Point::Other;
        true
    }

    // Remove the edge of half-edge `h`, whose sides are different faces: they become one (the face of `h`'s twin),
    // which is returned.
    fn remove_edge(&mut self, h: usize, dead_halves: &mut [bool], dead_faces: &mut [bool]) -> usize {
        let t = self.halves[h].twin;
        let (hh, th) = (self.halves[h], self.halves[t]);
        let (keep, gone) = (th.face, hh.face);
        self.halves[hh.prev].next = th.next;
        self.halves[th.next].prev = hh.prev;
        self.halves[th.prev].next = hh.next;
        self.halves[hh.next].prev = th.prev;
        // (Around each end, the next half-edge leaves it.)
        if self.leaving[hh.origin] == h {
            self.leaving[hh.origin] = th.next;
        }
        if self.leaving[th.origin] == t {
            self.leaving[th.origin] = hh.next;
        }
        dead_halves[h] = true;
        dead_halves[t] = true;
        dead_faces[gone] = true;
        self.faces[keep].half = hh.next;
        let start = hh.next;
        let mut k = start;
        loop {
            self.halves[k].face = keep;
            k = self.halves[k].next;
            if k == start {
                break;
            }
        }
        keep
    }

    // Drop the removed half-edges and faces, renumbering the others.
    fn compact(&mut self, dead_halves: &[bool], dead_faces: &[bool]) {
        let number = |dead: &[bool]| {
            let mut next = 0;
            dead.iter()
                .map(|&d| {
                    let n = next;
                    next += usize::from(!d);
                    if d { usize::MAX } else { n }
                })
                .collect::<Vec<_>>()
        };
        let (half, face) = (number(dead_halves), number(dead_faces));
        let halves = std::mem::take(&mut self.halves);
        self.halves = halves
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| !dead_halves[i])
            .map(|(_, h)| Half { twin: half[h.twin], next: half[h.next], prev: half[h.prev], origin: h.origin, face: face[h.face], piece: h.piece })
            .collect();
        let faces = std::mem::take(&mut self.faces);
        self.faces = faces.into_iter().enumerate().filter(|&(i, _)| !dead_faces[i]).map(|(_, f)| Face { half: half[f.half], triangle: f.triangle }).collect();
        for l in &mut self.leaving {
            if *l != usize::MAX {
                *l = half[*l];
            }
        }
        for r in self.roots.values_mut() {
            *r = half[*r];
        }
    }
}
