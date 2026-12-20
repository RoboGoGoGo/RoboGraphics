//! Track visible points on a deforming surface using their material coordinates.
//! Particle trajectories use a compact radial interpolation of displacements.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
type V = [f32; 3];

fn delta(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sum(a: V, b: V, w: f32) -> V {
    std::array::from_fn(|i| a[i] + b[i] * w)
}
fn point(bytes: &[u8]) -> V {
    std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

struct Item {
    lo: V,
    hi: V,
    ids: [usize; 3],
}
struct Node {
    lo: V,
    hi: V,
    first: usize,
    end: usize,
    children: Option<[usize; 2]>,
}

fn build(items: &mut [Item], first: usize, tree: &mut Vec<Node>) -> usize {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for f in items.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(f.lo[k]);
            hi[k] = hi[k].max(f.hi[k]);
        }
    }
    let children = if items.len() > 8 {
        let size = delta(hi, lo);
        let k = (0..3).max_by(|&a, &b| size[a].total_cmp(&size[b])).unwrap();
        let n = items.len() / 2;
        items.select_nth_unstable_by(n, |a, b| {
            (a.lo[k] + a.hi[k]).total_cmp(&(b.lo[k] + b.hi[k]))
        });
        let (left, right) = items.split_at_mut(n);
        Some([build(left, first, tree), build(right, first + n, tree)])
    } else {
        None
    };
    tree.push(Node {
        lo,
        hi,
        first,
        end: first + items.len(),
        children,
    });
    tree.len() - 1
}

struct Scene {
    items: Vec<Item>,
    tree: Vec<Node>,
    source: Vec<V>,
    target: Vec<V>,
    radius: f32,
}
struct Sample {
    offset: V,
    weight: f32,
    error: f32,
}
impl Scene {
    fn query(&self, n: usize, p: V, result: &mut Sample) {
        let node = &self.tree[n];
        if (0..3).any(|i| p[i] < node.lo[i] || p[i] > node.hi[i]) {
            return;
        }
        if let Some(children) = node.children {
            for child in children {
                self.query(child, p, result);
            }
            return;
        }
        for f in &self.items[node.first..node.end] {
            let [i, j, k] = f.ids;
            let a = self.source[i];
            let d = delta(p, a);
            if self.radius > 0. {
                let w = 1. - dot(d, d) / (self.radius * self.radius);
                if w > 0. {
                    let weight = w * w * w;
                    result.offset = sum(result.offset, delta(self.target[i], a), weight);
                    result.weight += weight;
                }
                continue;
            }
            let u = delta(self.source[j], a);
            let v = delta(self.source[k], a);
            let (uu, uv, vv, du, dv) = (dot(u, u), dot(u, v), dot(v, v), dot(d, u), dot(d, v));
            let det = uu * vv - uv * uv;
            if det <= 1e-9 * uu * vv {
                continue;
            }
            let s = (vv * du - uv * dv) / det;
            let t = (uu * dv - uv * du) / det;
            if s < -0.001 || t < -0.001 || s + t > 1.001 {
                continue;
            }
            let residual = sum(sum(d, u, -s), v, -t);
            let error = dot(residual, residual);
            if error < result.error {
                let b = self.target[i];
                let moved = sum(
                    sum(b, delta(self.target[j], b), s),
                    delta(self.target[k], b),
                    t,
                );
                result.offset = delta(moved, p);
                result.error = error;
                result.weight = 1.;
            }
        }
    }
}

#[pyfunction]
pub fn track<'py>(
    py: Python<'py>,
    vertices: &[u8],
    faces: &[u8],
    points: &[u8],
    radius: f32,
    tolerance: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad =
        || PyValueError::new_err("Expected matching XYZ trajectories and valid triangle indices");
    if !vertices.len().is_multiple_of(24)
        || !faces.len().is_multiple_of(12)
        || !points.len().is_multiple_of(12)
        || vertices.is_empty()
        || !radius.is_finite()
        || radius < 0.
        || !tolerance.is_finite()
        || tolerance < 0.
        || (radius > 0.) != faces.is_empty()
    {
        return Err(bad());
    }
    let (source, target): (Vec<V>, Vec<V>) = vertices
        .as_chunks::<24>()
        .0
        .iter()
        .map(|v| (point(v), point(&v[12..])))
        .unzip();
    let mut items = Vec::new();
    let pad = radius.max(tolerance);
    let count = if faces.is_empty() {
        source.len()
    } else {
        faces.len() / 12
    };
    for i in 0..count {
        let ids = if radius > 0. {
            [i; 3]
        } else {
            std::array::from_fn(|j| {
                let base = i * 12 + j * 4;
                u32::from_le_bytes(faces[base..base + 4].try_into().unwrap()) as usize
            })
        };
        if ids.iter().any(|&id| id >= source.len()) {
            return Err(bad());
        }
        let lo = std::array::from_fn(|j| {
            ids.iter()
                .map(|&id| source[id][j])
                .fold(f32::INFINITY, f32::min)
                - pad
        });
        let hi = std::array::from_fn(|j| {
            ids.iter()
                .map(|&id| source[id][j])
                .fold(f32::NEG_INFINITY, f32::max)
                + pad
        });
        items.push(Item { lo, hi, ids });
    }
    let mut tree = Vec::new();
    let root = build(&mut items, 0, &mut tree);
    let scene = Scene {
        items,
        tree,
        source,
        target,
        radius,
    };
    let data = py.allow_threads(|| {
        let mut out = Vec::with_capacity(points.len());
        for row in points.as_chunks::<12>().0 {
            let p = point(row);
            let mut hit = Sample {
                offset: [0.; 3],
                weight: 0.,
                error: tolerance * tolerance,
            };
            scene.query(root, p, &mut hit);
            let next = if hit.weight > 0. {
                sum(p, hit.offset, hit.weight.recip())
            } else {
                [f32::NAN; 3]
            };
            for v in next {
                out.extend(v.to_le_bytes());
            }
        }
        out
    });
    Ok(PyBytes::new(py, &data))
}
