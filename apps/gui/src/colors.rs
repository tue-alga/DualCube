//! The colors of the renders: the color schemes of the axes, the grays, and the magma scale.

use dualcube::prelude::*;

/// An sRGB color, its channels between 0 and 1.
pub type Kolor = [f32; 3];

pub const BLACK: Kolor = [0.145, 0.145, 0.145];

// The gray of the charcoal surfaces (the dark model and polycube under the loops; see `charcoal`), as the bits of an f32.
static CHARCOAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The color of the charcoal surfaces: `BLACK`, unless set (`--charcoal`, see `set_charcoal`).
pub fn charcoal() -> Kolor {
    match CHARCOAL.load(std::sync::atomic::Ordering::Relaxed) {
        0 => BLACK,
        bits => [f32::from_bits(bits); 3],
    }
}

/// Sets the gray of the charcoal surfaces (before they are built).
pub fn set_charcoal(gray: f32) {
    CHARCOAL.store(gray.clamp(1e-3, 1.).to_bits(), std::sync::atomic::Ordering::Relaxed);
}
pub const DARK_GRAY: Kolor = [0.15, 0.15, 0.15];
pub const GRAY: Kolor = [0.25, 0.25, 0.25];
pub const LIGHT_GRAY: Kolor = [0.5, 0.5, 0.5];
/// The paths (polycube edges) and other dark lines.
pub const PATH: Kolor = [0.17, 0.17, 0.18];
// Shown where a value is missing (e.g., an unscored triangle).
pub const PALE_YELLOW: Kolor = [242. / 255., 242. / 255., 181. / 255.];

/// A color scheme of the axes X, Y and Z: of the faces (primal) and of the loops (dual). The same presets as Polycuber.
pub struct Palette {
    pub name: &'static str,
    pub faces: [Kolor; 3],
    pub loops: [Kolor; 3],
}

// A color from its hex code.
const fn hex(rgb: u32) -> Kolor {
    [((rgb >> 16) & 255) as f32 / 255., ((rgb >> 8) & 255) as f32 / 255., (rgb & 255) as f32 / 255.]
}

const fn palette_of(name: &'static str, loops: [u32; 3], faces: [u32; 3]) -> Palette {
    Palette { name, faces: [hex(faces[0]), hex(faces[1]), hex(faces[2])], loops: [hex(loops[0]), hex(loops[1]), hex(loops[2])] }
}

/// The color schemes (the first is the default): [Nord](https://www.nordtheme.com), Maxim's, ALGO's (around its blue
/// #00a2de), grays for print,
/// [Okabe-Ito](https://jfly.uni-koeln.de/color/) (distinct for color-blind readers), and the muted earth colors of
/// the color bars of [U.S. Graphics](https://usgraphics.com).
pub const PALETTES: [Palette; 6] = [
    palette_of("Nord", [0xbf616a, 0x81a1c1, 0xebcb8b], [0xbf616a, 0x81a1c1, 0xebcb8b]),
    palette_of("Maxim", [0xe5534b, 0x5a54e0, 0xecd66e], [0xf27a75, 0x7a75f2, 0xf2f2b5]),
    palette_of("ALGO", [0xf03a2e, 0x00a2de, 0xffe8a3], [0xf03a2e, 0x00a2de, 0xffe8a3]),
    palette_of("Grayscale", [0x8a8a8a, 0xd4d4d4, 0xf2f2f2], [0x8a8a8a, 0xd4d4d4, 0xf2f2f2]),
    palette_of("Okabe-Ito", [0xe69e66, 0x66aad1, 0x66c5ab], [0xe69e66, 0x66aad1, 0x66c5ab]),
    palette_of("USGC-Earth", [0xa82e4e, 0x2e7d63, 0xe6b02f], [0xcb8295, 0x82b1a1, 0xf0d082]),
];

static PALETTE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The current color scheme (see `set_palette`).
pub fn palette() -> &'static Palette {
    &PALETTES[PALETTE.load(std::sync::atomic::Ordering::Relaxed).min(PALETTES.len() - 1)]
}

/// Use the color scheme with the given index in `PALETTES` (shown from the next render refresh).
pub fn set_palette(index: usize) {
    PALETTE.store(index.min(PALETTES.len() - 1), std::sync::atomic::Ordering::Relaxed);
}

/// The color of a value between 0 and 1 (clamped) on the [magma](https://bids.github.io/colormap/) scale.
#[must_use]
pub fn magma(value: f32) -> Kolor {
    let color = colorous::MAGMA.eval_continuous(f64::from(value));
    [color.r, color.g, color.b].map(|channel| f32::from(channel) / 255.)
}

/// Whether an axis color is for its faces (primal) or its loops (dual).
#[derive(Copy, Clone, Debug)]
pub enum Perspective {
    Primal,
    Dual,
}

/// The color of an axis in the current color scheme: of its faces (primal) or of its loops (dual).
pub fn from_direction(direction: Direction, perspective: Perspective) -> Kolor {
    let palette = palette();
    let colors = match perspective {
        Perspective::Primal => palette.faces,
        Perspective::Dual => palette.loops,
    };
    // (The up axis in the color of Y, and Y in the color of the up axis, see `set_up_axis`.)
    let up = UP.load(std::sync::atomic::Ordering::Relaxed);
    let axis = direction as usize;
    colors[if axis == up { 1 } else if axis == 1 { up } else { axis }]
}

// The axis that is up on the screen (0, 1, 2: X, Y, Z), see `set_up_axis`.
static UP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// The model stands up along this axis (0, 1, 2: X, Y, Z; `--up`): it gets the color of Y, and Y its color, so that
/// models standing up along different axes look alike.
pub fn set_up_axis(axis: usize) {
    UP.store(axis.min(2), std::sync::atomic::Ordering::Relaxed);
}

pub fn to_bevy(color: Kolor) -> bevy::color::Color {
    bevy::color::Color::srgb(color[0], color[1], color[2])
}
