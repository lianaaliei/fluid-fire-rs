//! Fluid Fire — real-time 3D "Stable Fluids" (Jos Stam) smoke and fire on the GPU.
//!
//! Every simulation step runs as WGSL compute shaders through wgpu:
//!   curl -> forces (vorticity + buoyancy + emitter) -> divergence
//!   -> Jacobi pressure solve -> projection -> semi-Lagrangian advection.
//! The result is drawn with a volume ray marcher in a fragment shader.
//!
//! Controls
//!   left mouse drag   orbit camera          mouse wheel   zoom
//!   right mouse drag  paint fire and wind   R             reset
//!   Q / A             buoyancy up / down    W / S         swirl up / down
//!   E / D             cooling up / down     Esc           quit

use std::sync::Arc;
use std::time::Instant;

use winit::dpi::LogicalSize;
use winit::event::{ElementState, Event, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowBuilder};

/// Grid resolution: the simulation box is N x N x N cells. Must be a multiple of 4.
const N: u32 = 64;
/// Jacobi iterations for the pressure solve, per simulation step.
const ITER: usize = 28;
/// Simulation steps per rendered frame.
const SUBSTEPS: usize = 2;
/// tan(fov / 2) of the camera.
const TAN_HALF: f32 = 0.714;

// ---------------------------------------------------------------------------
// tiny vector helpers
// ---------------------------------------------------------------------------
type V3 = [f32; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}
fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / length(a))
}

// ---------------------------------------------------------------------------
// camera
// ---------------------------------------------------------------------------
struct Camera {
    yaw: f32,
    pitch: f32,
    dist: f32,
}
