//! The GUI of `DualCube`: load a mesh or a solution, compute polycube segmentations via dual loops (Snoep, Speckmann,
//! Verbeek: [Polycubes via dual loops](https://doi.org/10.1137/1.9781611978575.7), IMR 2025, and [Robust construction
//! of polycube segmentations via dual loops](https://doi.org/10.1111/cgf.70195), SGP 2025), and inspect every stage.
//!
//! The work runs in background `jobs` (initialization, the skeleton pipeline, the optimization);
//! `render` turns the results into scenes, `ui` holds the menus and windows, `controls` the manual editing, and `cli`
//! the startup commands.

// Bevy systems take their resources as arguments, and the results of the jobs are moved only once.
#![allow(clippy::too_many_arguments, clippy::large_enum_variant)]

mod cli;
mod colors;
mod controls;
mod diagnostics;
mod jobs;
mod render;
mod resources;
mod ui;

use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::log::{Level, LogPlugin};
use bevy::prelude::*;
use bevy::window::WindowMode;
use bevy::winit::{UpdateMode, WinitSettings};
use resources::{InputResource, SolutionResource};

// A faster allocator than that of the system when many threads allocate at once (as in the optimization).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> AppExit {
    prioritize_thread();
    // (The saved style first, so that the command line overrides it.)
    ui::theme::load_style();
    let launch = cli::Launch::from_env_or_exit();
    let headless = launch.screenshot.is_some();
    App::new()
        .insert_resource(launch.configuration())
        .insert_resource(launch)
        .init_resource::<InputResource>()
        .init_resource::<SolutionResource>()
        .init_resource::<resources::SkeletonResource>()
        .insert_resource(WinitSettings {
            focused_mode: UpdateMode::Continuous,
            unfocused_mode: UpdateMode::Reactive {
                wait: std::time::Duration::from_millis(200),
                react_to_device_events: false,
                react_to_user_events: false,
                react_to_window_events: false,
            },
        })
        .insert_resource(GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 1.0,
            ..Default::default()
        })
        .add_plugins(
            DefaultPlugins
                // The threads that run the systems (see `prioritize_thread`).
                .set(TaskPoolPlugin {
                    task_pool_options: TaskPoolOptions {
                        compute: bevy::app::TaskPoolThreadAssignmentPolicy {
                            on_thread_spawn: Some(std::sync::Arc::new(prioritize_thread)),
                            ..TaskPoolOptions::default().compute
                        },
                        ..default()
                    },
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "DualCube".to_owned(),
                        mode: WindowMode::Windowed,
                        // Screenshots render in a hidden window of a fixed size.
                        visible: !headless,
                        resolution: if headless {
                            bevy::window::WindowResolution::new(1920, 1080)
                        } else {
                            bevy::window::WindowResolution::default()
                        },
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .set(LogPlugin {
                    custom_layer: ui::footer::capture,
                    // (Release builds only have levels up to info, see `release_max_level_info`.)
                    level: if cfg!(debug_assertions) {
                        Level::TRACE
                    } else {
                        Level::INFO
                    },
                    // Quiet in release builds (`RUST_LOG` overrides this).
                    filter: if cfg!(debug_assertions) {
                        "info,dualcube=debug"
                    } else {
                        "warn"
                    }
                    .to_owned(),
                    ..default()
                }),
        )
        .add_plugins((
            FrameTimeDiagnosticsPlugin::default(),
            diagnostics::UsagePlugin,
        ))
        // Our own plugins: the camera, the toon shading, the axes gizmo, and the window icon.
        .add_plugins((
            bevy_orbit_camera::OrbitCameraPlugin,
            bevy_toon::ToonPlugin,
            bevy_axes_gizmo::AxesGizmoPlugin {
                // (Then following the style, see `render::sync_style`.)
                colors: colors::palette().faces.map(colors::to_bevy),
                width: 3.,
                ..default()
            },
            bevy_wicon::WindowIconPlugin::new(include_bytes!("../assets/logo-512.png")),
        ))
        // The application itself: jobs, rendering, UI, and controls.
        .add_plugins((
            ui::UiPlugin,
            jobs::JobPlugin,
            controls::ControlsPlugin,
            render::RenderPlugin,
        ))
        .add_systems(Startup, (maximize, cli::start))
        .add_systems(Update, (cli::place_camera, cli::screenshot))
        .run()
}

/// Runs the current thread before the threads of the jobs, e.g., an optimization that keeps all cores busy: for the
/// threads that make the frames (the main thread, the render thread, and the threads that run the systems), so that
/// the view stays smooth (e.g., the live view of an optimization). (Only on Windows; elsewhere raising the priority of a
/// thread needs privileges.)
pub(crate) fn prioritize_thread() {
    #[cfg(windows)]
    // SAFETY: sets the priority of the current thread (the handle of `GetCurrentThread` needs no closing).
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

/// Starts maximized (a regular window with its borders, filling the screen).
fn maximize(mut window: Single<'_, '_, &mut Window>) {
    if window.visible {
        window.set_maximized(true);
    }
}

#[cfg(test)]
mod tests;
