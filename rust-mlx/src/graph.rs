//! A reusable tensor program. Handles cannot outlive the graph which owns the nodes.
use std::{
    cell::RefCell,
    ffi::{c_char, CStr},
    ops::{Add, Div, Mul, Sub},
};
#[repr(C)]
pub struct Op {
    tag: *const c_char,
    x: i32,
    y: i32,
    z: i32,
    args: [i32; 5],
    scalar: f32,
}
#[derive(Default)]
pub struct Graph {
    pub ops: RefCell<Vec<Op>>,
    pub weights: RefCell<Vec<(String, Vec<i32>, f32)>>,
}
#[derive(Clone, Copy)]
pub struct T<'g> {
    g: &'g Graph,
    pub id: i32,
}

impl Graph {
    fn node(&self, name: &'static CStr, xyz: [i32; 3], args: &[i32], scalar: f32) -> T<'_> {
        let mut ops = self.ops.borrow_mut();
        let id = ops.len() as i32;
        let mut dims = [0; 5];
        dims[..args.len()].copy_from_slice(args);
        ops.push(Op {
            tag: name.as_ptr(),
            x: xyz[0],
            y: xyz[1],
            z: xyz[2],
            args: dims,
            scalar,
        });
        T { g: self, id }
    }
    pub fn input(&self) -> T<'_> {
        self.node(c"input", [0; 3], &[], 0.)
    }
    pub fn constant(&self, x: f32) -> T<'_> {
        self.node(c"const", [0; 3], &[], x)
    }
    pub fn range(&self, n: i32) -> T<'_> {
        self.node(c"range", [0; 3], &[n], 0.)
    }
    pub fn zeros(&self, shape: &[i32]) -> T<'_> {
        self.node(c"zeros", [0; 3], shape, 0.)
    }
    pub fn eye(&self, n: i32) -> T<'_> {
        self.node(c"eye", [0; 3], &[n], 0.)
    }
    pub fn weight(&self, name: String, dims: &[i32], std: f32) -> T<'_> {
        let mut w = self.weights.borrow_mut();
        let index = if let Some(i) = w.iter().position(|p| p.0 == name) {
            assert_eq!(w[i].1, dims);
            i
        } else {
            w.push((name, dims.to_vec(), std));
            w.len() - 1
        };
        self.node(c"param", [0; 3], &[index as i32], 0.)
    }
    pub fn count(&self) -> i64 {
        self.weights
            .borrow()
            .iter()
            .map(|(_, shape, _)| shape.iter().map(|&n| n as i64).product::<i64>())
            .sum()
    }
}
impl<'g> T<'g> {
    pub fn op(self, tag: &'static CStr, args: &[i32]) -> Self {
        self.g.node(tag, [self.id, 0, 0], args, 0.)
    }
    pub fn pair(self, tag: &'static CStr, b: Self, args: &[i32]) -> Self {
        assert!(std::ptr::eq(self.g, b.g));
        self.g.node(tag, [self.id, b.id, 0], args, 0.)
    }
    fn triple(self, tag: &'static CStr, b: Self, c: Self) -> Self {
        assert!(std::ptr::eq(self.g, b.g) && std::ptr::eq(self.g, c.g));
        self.g.node(tag, [self.id, b.id, c.id], &[], 0.)
    }
    pub fn select(self, yes: Self, no: Self) -> Self {
        self.triple(c"where", yes, no)
    }
    pub fn routed(self, w: Self, ids: Self) -> Self {
        self.triple(c"routed", w, ids)
    }
    pub fn mm(self, b: Self) -> Self {
        self.pair(c"mm", b, &[])
    }
    pub fn linear(self, w: Self) -> Self {
        self.pair(c"linear", w, &[])
    }
    pub fn swap(self, i: i32, j: i32) -> Self {
        self.op(c"swap", &[i, j])
    }
    pub fn t(self) -> Self {
        self.swap(-1, -2)
    }
    pub fn view(self, dims: &[i32]) -> Self {
        self.op(c"view", dims)
    }
    pub fn slice(self, axis: i32, start: i32, n: i32) -> Self {
        self.op(c"slice", &[axis, start, n])
    }
    pub fn chunk(self, i: i32, n: i32) -> Self {
        self.slice(-1, i * n, n)
    }
    pub fn sum(self, axis: i32) -> Self {
        self.op(c"sum", &[axis])
    }
    pub fn mean(self, axis: i32) -> Self {
        self.op(c"mean", &[axis])
    }
    pub fn cat(self, other: Self, axis: i32) -> Self {
        self.pair(c"cat", other, &[axis])
    }
    pub fn sigmoid(self) -> Self {
        self.op(c"sigmoid", &[])
    }
    pub fn silu(self) -> Self {
        self * self.sigmoid()
    }
    pub fn exp(self) -> Self {
        self.op(c"exp", &[])
    }
    pub fn normalized(self) -> Self {
        self.op(c"normalized", &[])
    }
    pub fn rms(self, w: Self) -> Self {
        self.pair(c"rms", w, &[])
    }
    pub fn rope(self, stride: i32) -> Self {
        self.op(c"rope", &[stride])
    }
    pub fn order(self) -> Self {
        self.op(c"order", &[])
    }
    pub fn take(self, ids: Self) -> Self {
        self.pair(c"take", ids, &[])
    }
    pub fn softmax(self) -> Self {
        self.op(c"softmax", &[])
    }
    pub fn ge(self, b: Self) -> Self {
        self.pair(c"ge", b, &[])
    }
    pub fn scale(self, x: f32) -> Self {
        self * self.g.constant(x)
    }
}
macro_rules! bin {
    ($tr:ident,$method:ident,$tag:expr) => {
        impl<'g> $tr for T<'g> {
            type Output = Self;
            fn $method(self, b: Self) -> Self {
                self.pair($tag, b, &[])
            }
        }
    };
}
bin!(Add, add, c"add");
bin!(Sub, sub, c"sub");
bin!(Mul, mul, c"mul");
bin!(Div, div, c"div");
