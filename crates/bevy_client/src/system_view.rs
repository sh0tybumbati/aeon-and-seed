//! On-demand 3D single-system & interactive 3D galaxy renderer supporting:
//! - Deep-space procedural starfield skybox (follows camera at infinite scale)
//! - Seamless 3D-noise procedural textures for every planet archetype & star photosphere
//! - Atmospheric glow shells, star corona halos, gas-giant rings, and gentle axial rotation
//! - `ViewportMode::System3D`:
//!   - `ViewMode::Representative`: Comparative lineup + translucent 3D Goldilocks solvent bands
//!   - `ViewMode::TrueScale`: True astronomical AU positions & km radii via `DVec3` floating origin
//!     + Keplerian orbital motion + jitter-free double-precision orbital path rings
//!   - Floating 2D projected body labels (`Star`, `b`, `c [H2O]`, `d-I [ABIO]`)
//! - `ViewportMode::Galaxy3D`:
//!   - Interactive 3D galactic bulge/spiral disk star cloud, translucent 3D panspermia wavefronts,
//!     3D seeding/lineage arcs, supernova starbursts, and 3D star click-picking

use bevy::asset::RenderAssetUsages;
use bevy::camera::Viewport;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::math::DVec3;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::window::PrimaryWindow;
use sim_core::{
    MoonClass, OriginType, PlanetClass, SolventFlags, derive_star_position_by_id, rng::splitmix64,
};

use crate::state::{FocusTarget, SimRunner, ViewMode, ViewportMode};
use crate::ui::{
    BOTTOM_DOCK_HEIGHT, LEFT_PANEL_WIDTH, RIGHT_PANEL_WIDTH, TOP_BAR_HEIGHT, UiAction,
    UiBlocksOrbit,
};

/// 1 scene unit in TrueScale = 10,000 km (Earth radius ≈ 0.637 units, Sun radius ≈ 69.57 units, 1 AU ≈ 14,959.8 units).
const KM_PER_TRUE_UNIT: f64 = 10_000.0;
/// 1 scene unit in Galaxy3D = 1,000 light-years (50,000 ly disk radius => 50 units).
const GALAXY_LY_PER_UNIT: f32 = 1_000.0;
/// Maximum number of floating 2D projected 3D body labels rendered over the center viewport.
pub const MAX_3D_LABELS: usize = 24;

#[inline]
fn ly_to_galaxy_3d(pos: [f32; 3]) -> Vec3 {
    Vec3::new(
        pos[0] / GALAXY_LY_PER_UNIT,
        (pos[2] * 1.8) / GALAXY_LY_PER_UNIT,
        -pos[1] / GALAXY_LY_PER_UNIT,
    )
}

#[derive(Component)]
pub struct SystemCamera;

#[derive(Component)]
pub struct SystemSunLight;

#[derive(Component)]
pub struct BackgroundStarfield;

#[derive(Component)]
pub struct SystemEntity;

#[derive(Component)]
pub struct GalaxyEntity;

#[derive(Component)]
pub struct GalaxyStarNode {
    pub star_index: u32,
    pub pos_3d: Vec3,
}

#[derive(Clone, Debug)]
pub struct ProjectedLabel {
    pub screen_pos: Vec2,
    pub text: String,
    pub color: Color,
}

#[derive(Resource, Default)]
pub struct ProjectedBodyLabels {
    pub items: Vec<ProjectedLabel>,
}

#[derive(Component)]
pub struct RepresentativeBand {
    pub rep_center: Vec3,
    pub half_width: f32,
}

#[derive(Component)]
pub struct SystemBody {
    pub target: FocusTarget,
    pub parent_planet: Option<usize>,
    pub rep_pos: Vec3,
    pub rep_radius: f32,
    pub true_pos_km: DVec3,
    pub true_radius_km: f64,
    pub semi_major_axis_km: f64,
    pub orbit_angle: f64,
    pub orbit_speed_rad: f64,
    pub spin_speed: f32,
    pub solvent_flags: SolventFlags,
    pub biosphere_origin: OriginType,
    pub is_spacefaring: bool,
    pub label_text: String,
}

#[derive(Resource)]
pub struct SystemCameraState {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub last_viewport_mode: ViewportMode,
    pub last_mode: ViewMode,
    pub last_focus: FocusTarget,
    pub last_star: Option<u32>,
    pub drag_accum_px: f32,
    pub pressed_in_viewport: bool,
    /// Logical pixel bounds of the center 3D viewport: `(min_x, min_y, max_x, max_y)`.
    pub viewport_logical: (f32, f32, f32, f32),
}

impl Default for SystemCameraState {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.28,
            distance: 18.0,
            last_viewport_mode: ViewportMode::System3D,
            last_mode: ViewMode::Representative,
            last_focus: FocusTarget::Star,
            last_star: None,
            drag_accum_px: 0.0,
            pressed_in_viewport: false,
            viewport_logical: (LEFT_PANEL_WIDTH, TOP_BAR_HEIGHT, 1000.0, 700.0),
        }
    }
}

pub struct SystemViewPlugin;

impl Plugin for SystemViewPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SystemCameraState>()
            .init_resource::<ProjectedBodyLabels>()
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.42, 0.52, 0.72),
                brightness: 95.0,
                affects_lightmapped_meshes: true,
            })
            .add_systems(Startup, (setup_3d_camera, setup_background_starfield))
            .add_systems(
                Update,
                (
                    sync_3d_camera_viewport,
                    rebuild_system_meshes,
                    rebuild_galaxy_3d_scene,
                    handle_orbit_camera_and_picking,
                    apply_dual_scale_and_floating_origin,
                    draw_system_gizmos,
                    project_3d_labels,
                )
                    .chain(),
            );
    }
}

fn setup_3d_camera(mut commands: Commands) {
    commands.spawn((
        SystemCamera,
        Camera3d::default(),
        Camera {
            order: 0,
            clear_color: ClearColorConfig::Custom(Color::srgb(0.015, 0.022, 0.044)),
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            near: 0.02,
            ..default()
        }),
        Transform::from_xyz(0.0, 5.0, 18.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Dynamic directional sun light (reoriented from star -> focused planet in TrueScale)
    commands.spawn((
        SystemSunLight,
        DirectionalLight {
            illuminance: 18_000.0,
            color: Color::WHITE,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(-10.0, 6.0, 8.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

/// Spawns a persistent deep-space starfield shell scaled dynamically behind the camera.
fn setup_background_starfield(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let dot_mesh = meshes.add(Sphere::new(1.0).mesh().uv(6, 4));
    let palette = [
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.75, 0.86, 1.0),
            emissive: LinearRgba::rgb(0.75, 0.86, 1.0),
            unlit: true,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.96, 1.0),
            emissive: LinearRgba::rgb(0.95, 0.96, 1.0),
            unlit: true,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.90, 0.72),
            emissive: LinearRgba::rgb(1.0, 0.90, 0.72),
            unlit: true,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.55, 0.65, 0.85),
            emissive: LinearRgba::rgb(0.45, 0.55, 0.75),
            unlit: true,
            ..default()
        }),
    ];

    commands
        .spawn((
            BackgroundStarfield,
            Transform::default(),
            Visibility::Visible,
        ))
        .with_children(|root| {
            let count = 240u64;
            for i in 0..count {
                let h0 = splitmix64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A2_F1E1);
                let h1 = splitmix64(h0);
                let h2 = splitmix64(h1);
                let u = ((h0 >> 40) as f32) / ((1u32 << 24) as f32);
                let v = ((h1 >> 40) as f32) / ((1u32 << 24) as f32);
                let s = ((h2 >> 40) as f32) / ((1u32 << 24) as f32);

                let theta = u * std::f32::consts::TAU;
                let z = v * 2.0 - 1.0;
                let r_xy = (1.0 - z * z).max(0.0).sqrt();
                let dir = Vec3::new(r_xy * theta.cos(), z, r_xy * theta.sin());

                let radius = 0.0014 + s * s * 0.0032;
                let mat = palette[(i as usize) % palette.len()].clone();
                root.spawn((
                    Mesh3d(dot_mesh.clone()),
                    MeshMaterial3d(mat),
                    Transform::from_translation(dir).with_scale(Vec3::splat(radius)),
                ));
            }
        });
}

fn sync_3d_camera_viewport(
    window_q: Query<&Window, With<PrimaryWindow>>,
    mut cam_q: Query<&mut Camera, With<SystemCamera>>,
    mut cam_state: ResMut<SystemCameraState>,
) {
    let Ok(win) = window_q.single() else {
        return;
    };
    let Ok(mut cam) = cam_q.single_mut() else {
        return;
    };

    let sf = win.scale_factor();
    let phys_w = win.physical_width();
    let phys_h = win.physical_height();

    let x0 = (LEFT_PANEL_WIDTH * sf).round() as u32;
    let y0 = (TOP_BAR_HEIGHT * sf).round() as u32;
    let right_pad = (RIGHT_PANEL_WIDTH * sf).round() as u32;
    let bottom_pad = (BOTTOM_DOCK_HEIGHT * sf).round() as u32;

    let vp_w = phys_w.saturating_sub(x0 + right_pad).max(64);
    let vp_h = phys_h.saturating_sub(y0 + bottom_pad).max(64);

    if x0 + vp_w <= phys_w && y0 + vp_h <= phys_h {
        cam.viewport = Some(Viewport {
            physical_position: UVec2::new(x0, y0),
            physical_size: UVec2::new(vp_w, vp_h),
            ..default()
        });
    } else {
        cam.viewport = None;
    }

    cam_state.viewport_logical = (
        LEFT_PANEL_WIDTH,
        TOP_BAR_HEIGHT,
        (win.width() - RIGHT_PANEL_WIDTH).max(LEFT_PANEL_WIDTH + 64.0),
        (win.height() - BOTTOM_DOCK_HEIGHT).max(TOP_BAR_HEIGHT + 64.0),
    );
}

// ==================== Seamless 3D Procedural Planet & Star Textures ====================

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u64) -> f32 {
    let k = (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ seed;
    ((splitmix64(k) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_3d(x: f32, y: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smoothstep(x - ix as f32);
    let fy = smoothstep(y - iy as f32);
    let fz = smoothstep(z - iz as f32);

    let c000 = hash3(ix, iy, iz, seed);
    let c100 = hash3(ix + 1, iy, iz, seed);
    let c010 = hash3(ix, iy + 1, iz, seed);
    let c110 = hash3(ix + 1, iy + 1, iz, seed);
    let c001 = hash3(ix, iy, iz + 1, seed);
    let c101 = hash3(ix + 1, iy, iz + 1, seed);
    let c011 = hash3(ix, iy + 1, iz + 1, seed);
    let c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

fn fbm_3d(x: f32, y: f32, z: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += amp * value_noise_3d(x * freq, y * freq, z * freq, seed.wrapping_add(o as u64 * 17));
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    sum / norm.max(1e-5)
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn make_proc_image(w: usize, h: usize, data: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

/// Generates a seamless 3D-projected equirectangular photosphere texture for the host star.
fn generate_star_texture(base_rgb: [f32; 3], seed: u64) -> Image {
    const W: usize = 128;
    const H: usize = 64;
    let mut data = vec![255u8; W * H * 4];
    let dark = [base_rgb[0] * 0.65, base_rgb[1] * 0.55, base_rgb[2] * 0.45];
    let hot = [
        (base_rgb[0] * 1.18 + 0.12).min(1.0),
        (base_rgb[1] * 1.15 + 0.10).min(1.0),
        (base_rgb[2] * 1.10 + 0.08).min(1.0),
    ];

    for py in 0..H {
        let lat = ((py as f32 + 0.5) / H as f32 - 0.5) * std::f32::consts::PI;
        let cos_lat = lat.cos();
        let ny = lat.sin();
        for px in 0..W {
            let lon = ((px as f32 + 0.5) / W as f32) * std::f32::consts::TAU;
            let nx = cos_lat * lon.cos();
            let nz = cos_lat * lon.sin();

            let gran = fbm_3d(nx * 7.5, ny * 7.5, nz * 7.5, seed, 3);
            let spot = fbm_3d(nx * 2.4, ny * 2.4, nz * 2.4, seed ^ 0x55AA, 2);
            let t = (gran * 0.78 + spot * 0.35 - 0.10).clamp(0.0, 1.0);
            let col = lerp_rgb(dark, hot, t);

            let idx = (py * W + px) * 4;
            data[idx] = (col[0] * 255.0) as u8;
            data[idx + 1] = (col[1] * 255.0) as u8;
            data[idx + 2] = (col[2] * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    make_proc_image(W, H, data)
}

/// Generates a seamless 3D-projected equirectangular surface texture tailored to each planet's
/// physical class, solvent regime, and biosphere origin.
fn generate_planet_texture(
    class: PlanetClass,
    solvents: SolventFlags,
    origin: OriginType,
    seed: u64,
) -> Image {
    const W: usize = 128;
    const H: usize = 64;
    let mut data = vec![255u8; W * H * 4];
    let variant = ((splitmix64(seed) >> 56) as f32) / 255.0;

    for py in 0..H {
        let lat = ((py as f32 + 0.5) / H as f32 - 0.5) * std::f32::consts::PI;
        let cos_lat = lat.cos();
        let ny = lat.sin();
        let abs_lat = ny.abs();

        for px in 0..W {
            let lon = ((px as f32 + 0.5) / W as f32) * std::f32::consts::TAU;
            let nx = cos_lat * lon.cos();
            let nz = cos_lat * lon.sin();

            let n1 = fbm_3d(nx * 2.8, ny * 2.8, nz * 2.8, seed, 4);
            let n2 = fbm_3d(nx * 6.5, ny * 6.5, nz * 6.5, seed ^ 0xCAFE, 3);

            let mut col = if solvents.has_water() || matches!(class, PlanetClass::OceanWorld) {
                // Ocean + continents + polar caps + clouds
                let sea = if matches!(class, PlanetClass::OceanWorld) { 0.62 } else { 0.48 };
                let mut base = if n1 < sea {
                    let depth = (n1 / sea).clamp(0.0, 1.0);
                    lerp_rgb([0.04, 0.14, 0.36], [0.10, 0.42, 0.68], depth)
                } else {
                    let elev = ((n1 - sea) / (1.0 - sea)).clamp(0.0, 1.0);
                    let land_low = match origin {
                        OriginType::Abiogenesis => [0.14, 0.46, 0.24],
                        OriginType::Panspermia => [0.42, 0.24, 0.46],
                        OriginType::None => [0.50, 0.44, 0.34],
                    };
                    let land_hi = [0.64, 0.58, 0.48];
                    lerp_rgb(land_low, land_hi, elev)
                };
                if abs_lat > 0.78 - n2 * 0.10 {
                    base = lerp_rgb(base, [0.88, 0.94, 0.98], 0.85);
                }
                // Swirling cloud wisps
                let clouds = fbm_3d(nx * 4.2 + n2, ny * 5.2, nz * 4.2, seed ^ 0xBEEF, 3);
                if clouds > 0.56 {
                    let c_alpha = ((clouds - 0.56) * 2.6).clamp(0.0, 0.82);
                    base = lerp_rgb(base, [0.94, 0.96, 0.99], c_alpha);
                }
                base
            } else if solvents.has_methane() {
                // Titan-like golden-amber hydrocarbon haze + dark polar methane seas
                let band = ((ny * 7.0 + n1 * 2.8).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                let mut base = lerp_rgb([0.62, 0.36, 0.12], [0.90, 0.68, 0.30], band * 0.65 + n2 * 0.35);
                if abs_lat > 0.72 && n1 < 0.45 {
                    base = lerp_rgb(base, [0.16, 0.12, 0.08], 0.75);
                }
                base
            } else {
                match class {
                    PlanetClass::GasGiant => {
                        let turb = (n1 - 0.5) * 2.4 + (n2 - 0.5) * 0.9;
                        let band = ((ny * (9.0 + variant * 6.0) + turb).sin() * 0.5 + 0.5)
                            .clamp(0.0, 1.0);
                        let (c_a, c_b) = if variant < 0.5 {
                            ([0.52, 0.34, 0.22], [0.90, 0.82, 0.66])
                        } else {
                            ([0.36, 0.44, 0.56], [0.82, 0.76, 0.64])
                        };
                        let mut base = lerp_rgb(c_a, c_b, band);
                        // Optional anticyclonic storm oval
                        let d_storm = ((lon - 2.2).powi(2) * 0.45 + (lat + 0.25).powi(2) * 3.5).sqrt();
                        if d_storm < 0.28 {
                            let s_t = (1.0 - d_storm / 0.28).powf(1.5);
                            base = lerp_rgb(base, [0.82, 0.32, 0.20], s_t * 0.75);
                        }
                        base
                    }
                    PlanetClass::SubNeptune => {
                        let band = ((ny * 8.0 + n1 * 2.2).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                        lerp_rgb([0.14, 0.28, 0.58], [0.46, 0.70, 0.92], band * 0.7 + n2 * 0.3)
                    }
                    PlanetClass::IceWorld => {
                        // Glacial ice crust with Europa-like reddish tectonic fractures
                        let mut base = lerp_rgb([0.62, 0.74, 0.86], [0.88, 0.93, 0.98], n1);
                        let ridge = (n2 - 0.5).abs();
                        if ridge < 0.045 {
                            let frac = 1.0 - ridge / 0.045;
                            let crack_col = if solvents.has_subsurface() {
                                [0.58, 0.34, 0.26]
                            } else {
                                [0.46, 0.56, 0.68]
                            };
                            base = lerp_rgb(base, crack_col, frac * 0.72);
                        }
                        base
                    }
                    PlanetClass::Rocky | PlanetClass::SuperEarth => {
                        let (lo, hi) = if variant < 0.33 {
                            ([0.34, 0.28, 0.26], [0.68, 0.60, 0.54]) // Lunar / basaltic
                        } else if variant < 0.66 {
                            ([0.46, 0.22, 0.14], [0.80, 0.48, 0.32]) // Martian rust
                        } else {
                            ([0.36, 0.34, 0.30], [0.72, 0.66, 0.52]) // Ochre highlands
                        };
                        lerp_rgb(lo, hi, (n1 * 0.7 + n2 * 0.3).clamp(0.0, 1.0))
                    }
                    PlanetClass::OceanWorld => [0.15, 0.45, 0.75],
                }
            };

            // Subtle living glow tint for non-water biospheres
            if !solvents.has_water() {
                match origin {
                    OriginType::Abiogenesis => col = lerp_rgb(col, [0.20, 0.83, 0.60], 0.14),
                    OriginType::Panspermia => col = lerp_rgb(col, [0.96, 0.45, 0.71], 0.14),
                    OriginType::None => {}
                }
            }

            let idx = (py * W + px) * 4;
            data[idx] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }

    make_proc_image(W, H, data)
}

/// Generates a seamless 3D-projected equirectangular surface texture for a major moon/exomoon.
fn generate_moon_texture(
    class: MoonClass,
    solvents: SolventFlags,
    origin: OriginType,
    seed: u64,
) -> Image {
    const W: usize = 64;
    const H: usize = 32;
    let mut data = vec![255u8; W * H * 4];

    for py in 0..H {
        let lat = ((py as f32 + 0.5) / H as f32 - 0.5) * std::f32::consts::PI;
        let cos_lat = lat.cos();
        let ny = lat.sin();
        for px in 0..W {
            let lon = ((px as f32 + 0.5) / W as f32) * std::f32::consts::TAU;
            let nx = cos_lat * lon.cos();
            let nz = cos_lat * lon.sin();

            let n1 = fbm_3d(nx * 3.2, ny * 3.2, nz * 3.2, seed, 3);
            let n2 = fbm_3d(nx * 7.0, ny * 7.0, nz * 7.0, seed ^ 0x4242, 2);

            let mut col = match class {
                MoonClass::Ice => {
                    let mut base = lerp_rgb([0.64, 0.76, 0.88], [0.90, 0.95, 0.99], n1);
                    if (n2 - 0.5).abs() < 0.055 {
                        let c = if solvents.has_subsurface() {
                            [0.62, 0.34, 0.24]
                        } else {
                            [0.45, 0.54, 0.65]
                        };
                        base = lerp_rgb(base, c, 0.72);
                    }
                    base
                }
                MoonClass::HazyMethane => {
                    let band = ((ny * 6.0 + n1 * 2.4).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                    lerp_rgb([0.64, 0.38, 0.12], [0.92, 0.72, 0.32], band * 0.7 + n2 * 0.3)
                }
                MoonClass::Volcanic => {
                    let mut base = lerp_rgb([0.78, 0.64, 0.16], [0.94, 0.84, 0.34], n1);
                    if n2 < 0.34 {
                        base = lerp_rgb(base, [0.36, 0.16, 0.08], 0.80);
                    }
                    base
                }
                MoonClass::Ocean => {
                    if n1 < 0.56 {
                        lerp_rgb([0.05, 0.18, 0.44], [0.12, 0.46, 0.74], n1 / 0.56)
                    } else {
                        let land = match origin {
                            OriginType::Abiogenesis => [0.16, 0.52, 0.28],
                            OriginType::Panspermia => [0.46, 0.24, 0.48],
                            OriginType::None => [0.56, 0.50, 0.38],
                        };
                        lerp_rgb(land, [0.70, 0.64, 0.52], (n1 - 0.56) / 0.44)
                    }
                }
                MoonClass::Rocky => lerp_rgb([0.36, 0.34, 0.34], [0.72, 0.70, 0.68], n1 * 0.7 + n2 * 0.3),
            };

            if !matches!(class, MoonClass::Ocean) {
                match origin {
                    OriginType::Abiogenesis => col = lerp_rgb(col, [0.20, 0.83, 0.60], 0.18),
                    OriginType::Panspermia => col = lerp_rgb(col, [0.96, 0.45, 0.71], 0.18),
                    OriginType::None => {}
                }
            }

            let idx = (py * W + px) * 4;
            data[idx] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }

    make_proc_image(W, H, data)
}

#[cfg(test)]
pub fn generate_star_texture_for_test(base_rgb: [f32; 3], seed: u64) -> Image {
    generate_star_texture(base_rgb, seed)
}

#[cfg(test)]
pub fn generate_planet_texture_for_test(
    class: PlanetClass,
    solvents: SolventFlags,
    origin: OriginType,
    seed: u64,
) -> Image {
    generate_planet_texture(class, solvents, origin, seed)
}

fn format_body_label(
    base: &str,
    solvents: SolventFlags,
    origin: OriginType,
    is_spacefaring: bool,
) -> String {
    if is_spacefaring {
        format!("{base} [CIV]")
    } else {
        match origin {
            OriginType::Abiogenesis => format!("{base} [ABIO]"),
            OriginType::Panspermia => format!("{base} [PANSP]"),
            OriginType::None => {
                if solvents.has_water() {
                    format!("{base} [H2O]")
                } else if solvents.has_methane() {
                    format!("{base} [CH4]")
                } else if solvents.has_subsurface() {
                    format!("{base} [BRN]")
                } else {
                    base.to_string()
                }
            }
        }
    }
}

fn rebuild_system_meshes(
    mut commands: Commands,
    mut runner: ResMut<SimRunner>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    if !runner.dirty_system_mesh {
        return;
    }
    runner.dirty_system_mesh = false;

    // Batch-despawn previous single-system entities (Bevy 0.20)
    commands.despawn_all::<With<SystemEntity>>();

    let Some(sys) = runner.expanded_system.clone() else {
        return;
    };

    let init_vis = if matches!(runner.viewport_mode, ViewportMode::System3D) {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };

    let unit_sphere = meshes.add(Sphere::new(1.0).mesh().uv(40, 24));
    let halo_sphere = meshes.add(Sphere::new(1.0).mesh().uv(24, 16));
    let ring_mesh = meshes.add(Torus::new(1.48, 0.22));
    let band_mesh = meshes.add(Cuboid::new(1.0, 0.04, 1.25));

    // Representative lineup radii & horizontal spacing
    let star_rep_r = (1.6 + sys.star.radius_solar.clamp(0.08, 12.0).ln_1p() * 0.65).clamp(1.2, 2.8);
    let star_rep_pos = Vec3::new(-4.5, 0.0, 0.0);

    let sc = sys.star.rgb_color;
    let star_tex = images.add(generate_star_texture(sc, sys.star.star_id.0));
    let star_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(star_tex),
        emissive: LinearRgba::rgb(sc[0] * 3.6, sc[1] * 3.6, sc[2] * 3.6),
        unlit: true,
        ..default()
    });

    // Translucent additive star corona shells
    let corona_inner_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(sc[0], sc[1], sc[2], 0.22),
        emissive: LinearRgba::rgb(sc[0] * 1.4, sc[1] * 1.4, sc[2] * 1.4),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        ..default()
    });
    let corona_outer_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(sc[0], sc[1], sc[2], 0.09),
        emissive: LinearRgba::rgb(sc[0] * 0.7, sc[1] * 0.7, sc[2] * 0.7),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        ..default()
    });

    // Spawn host star + corona
    commands
        .spawn((
            SystemEntity,
            SystemBody {
                target: FocusTarget::Star,
                parent_planet: None,
                rep_pos: star_rep_pos,
                rep_radius: star_rep_r,
                true_pos_km: DVec3::ZERO,
                true_radius_km: sys.star.radius_km.max(50.0),
                semi_major_axis_km: 0.0,
                orbit_angle: 0.0,
                orbit_speed_rad: 0.0,
                spin_speed: 0.05,
                solvent_flags: SolventFlags::NONE,
                biosphere_origin: OriginType::None,
                is_spacefaring: false,
                label_text: format!("Star ({})", sys.star.spectral_label),
            },
            Mesh3d(unit_sphere.clone()),
            MeshMaterial3d(star_mat),
            Transform::from_translation(star_rep_pos).with_scale(Vec3::splat(star_rep_r)),
            init_vis,
        ))
        .with_children(|star_child| {
            star_child.spawn((
                Mesh3d(halo_sphere.clone()),
                MeshMaterial3d(corona_inner_mat),
                Transform::from_scale(Vec3::splat(1.16)),
            ));
            star_child.spawn((
                Mesh3d(halo_sphere.clone()),
                MeshMaterial3d(corona_outer_mat),
                Transform::from_scale(Vec3::splat(1.38)),
            ));
        });

    // Track Representative X-spans of each Goldilocks solvent regime for translucent 3D ribbons
    let mut water_span: Option<(f32, f32)> = None;
    let mut methane_span: Option<(f32, f32)> = None;
    let mut brine_span: Option<(f32, f32)> = None;

    let mut cursor_x = star_rep_pos.x + star_rep_r + 1.65;

    for (idx, p) in sys.planets.iter().enumerate() {
        let rep_r = (0.22 + 0.34 * (p.radius_earth + 0.5).ln_1p()).clamp(0.24, 1.30);
        let rep_pos = Vec3::new(cursor_x + rep_r, 0.0, 0.0);
        cursor_x = rep_pos.x + rep_r + 1.15;

        let lo_x = rep_pos.x - rep_r - 0.35;
        let hi_x = rep_pos.x + rep_r + 0.35;
        let mut combined_solvents = p.solvent_flags;
        for m in &p.moons {
            combined_solvents = combined_solvents.union(m.solvent_flags);
        }
        if combined_solvents.has_water() {
            water_span = Some(match water_span {
                Some((a, b)) => (a.min(lo_x), b.max(hi_x)),
                None => (lo_x, hi_x),
            });
        }
        if combined_solvents.has_methane() {
            methane_span = Some(match methane_span {
                Some((a, b)) => (a.min(lo_x), b.max(hi_x)),
                None => (lo_x, hi_x),
            });
        }
        if combined_solvents.has_subsurface() {
            brine_span = Some(match brine_span {
                Some((a, b)) => (a.min(lo_x), b.max(hi_x)),
                None => (lo_x, hi_x),
            });
        }

        let angle = ((idx as f64) * 2.17
            + ((sys.star.star_id.local_index() % 360) as f64).to_radians())
            % std::f64::consts::TAU;
        // Kepler's 3rd law angular speed scaling: omega ~ a^(-3/2)
        let orbit_speed_rad = (0.28 / p.semi_major_axis_au.max(0.05).powf(1.5).max(0.18))
            .clamp(0.025, 1.35);
        let true_pos_km = DVec3::new(
            p.semi_major_axis_km * angle.cos(),
            0.0,
            p.semi_major_axis_km * angle.sin(),
        );

        let planet_seed = splitmix64(
            sys.star.star_id.0 ^ (idx as u64 + 1).wrapping_mul(0xA076_1D64_78BD_642F),
        );
        let p_tex = images.add(generate_planet_texture(
            p.class,
            p.solvent_flags,
            p.biosphere_origin,
            planet_seed,
        ));

        let emissive = match p.biosphere_origin {
            OriginType::Abiogenesis => LinearRgba::rgb(0.03, 0.14, 0.09),
            OriginType::Panspermia => LinearRgba::rgb(0.16, 0.04, 0.12),
            OriginType::None => LinearRgba::BLACK,
        };

        let p_mat = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(p_tex),
            emissive,
            perceptual_roughness: match p.class {
                PlanetClass::OceanWorld => 0.30,
                PlanetClass::IceWorld => 0.36,
                PlanetClass::GasGiant | PlanetClass::SubNeptune => 0.62,
                _ => 0.80,
            },
            metallic: 0.04,
            ..default()
        });

        let spin_speed = 0.10 + ((planet_seed & 0xFF) as f32 / 255.0) * 0.18;
        let planet_label = format_body_label(
            &p.designation,
            p.solvent_flags,
            p.biosphere_origin,
            p.is_spacefaring_home,
        );

        let planet_ent = commands
            .spawn((
                SystemEntity,
                SystemBody {
                    target: FocusTarget::Planet(idx),
                    parent_planet: None,
                    rep_pos,
                    rep_radius: rep_r,
                    true_pos_km,
                    true_radius_km: p.radius_km.max(500.0),
                    semi_major_axis_km: p.semi_major_axis_km,
                    orbit_angle: angle,
                    orbit_speed_rad,
                    spin_speed,
                    solvent_flags: p.solvent_flags,
                    biosphere_origin: p.biosphere_origin,
                    is_spacefaring: p.is_spacefaring_home,
                    label_text: planet_label,
                },
                Mesh3d(unit_sphere.clone()),
                MeshMaterial3d(p_mat),
                Transform::from_translation(rep_pos).with_scale(Vec3::splat(rep_r)),
                init_vis,
            ))
            .id();

        // Translucent atmospheric halo for worlds retaining meaningful atmospheres
        let atmo_col = if p.solvent_flags.has_water() {
            Some(Color::srgba(0.24, 0.72, 1.0, 0.18))
        } else if p.solvent_flags.has_methane() {
            Some(Color::srgba(0.95, 0.64, 0.22, 0.20))
        } else if matches!(p.class, PlanetClass::SubNeptune) {
            Some(Color::srgba(0.38, 0.64, 0.98, 0.14))
        } else if p.atmosphere_retention >= 0.55 && !matches!(p.class, PlanetClass::GasGiant) {
            Some(Color::srgba(0.55, 0.75, 0.96, 0.11))
        } else {
            None
        };

        if let Some(ac) = atmo_col {
            let atmo_mat = materials.add(StandardMaterial {
                base_color: ac,
                alpha_mode: AlphaMode::Add,
                unlit: true,
                ..default()
            });
            commands.entity(planet_ent).with_children(|child| {
                child.spawn((
                    Mesh3d(halo_sphere.clone()),
                    MeshMaterial3d(atmo_mat),
                    Transform::from_scale(Vec3::splat(1.07)),
                ));
            });
        }

        // Planetary rings on large Gas Giants
        if matches!(p.class, PlanetClass::GasGiant) && p.mass_earth > 105.0 {
            let ring_mat = materials.add(StandardMaterial {
                base_color: Color::srgba(0.84, 0.75, 0.58, 0.55),
                alpha_mode: AlphaMode::Blend,
                unlit: true,
                ..default()
            });
            commands.entity(planet_ent).with_children(|child| {
                child.spawn((
                    Mesh3d(ring_mesh.clone()),
                    MeshMaterial3d(ring_mat),
                    Transform::from_rotation(Quat::from_rotation_x(0.24))
                        .with_scale(Vec3::new(1.0, 0.05, 1.0)),
                ));
            });
        }

        // Spawn major moons stacked vertically above parent planet in Representative view,
        // and at real physical orbital radius around parent planet in TrueScale view!
        for (m_idx, m) in p.moons.iter().enumerate() {
            let moon_rep_r = (0.095 + ((m.radius_km / 3_600.0) as f32) * 0.095).clamp(0.095, 0.19);
            let moon_rep_pos = Vec3::new(
                rep_pos.x,
                rep_r + 0.48 + (m_idx as f32) * 0.42,
                0.0,
            );
            let moon_angle = ((m_idx as f64) * 1.93 + angle * 1.7) % std::f64::consts::TAU;
            let moon_orbit_speed = 0.75 / (m_idx as f64 + 1.0);
            let moon_true_pos_km = true_pos_km
                + DVec3::new(
                    m.orbit_radius_km * moon_angle.cos(),
                    0.0,
                    m.orbit_radius_km * moon_angle.sin(),
                );

            let moon_seed = splitmix64(
                planet_seed ^ (m_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let m_tex = images.add(generate_moon_texture(
                m.class,
                m.solvent_flags,
                m.biosphere_origin,
                moon_seed,
            ));
            let m_emissive = match m.biosphere_origin {
                OriginType::Abiogenesis => LinearRgba::rgb(0.04, 0.18, 0.11),
                OriginType::Panspermia => LinearRgba::rgb(0.18, 0.05, 0.13),
                OriginType::None => LinearRgba::BLACK,
            };
            let m_mat = materials.add(StandardMaterial {
                base_color: Color::WHITE,
                base_color_texture: Some(m_tex),
                emissive: m_emissive,
                perceptual_roughness: 0.65,
                metallic: 0.02,
                ..default()
            });
            let moon_base = format!("{}-{}", p.designation, m.designation);
            let moon_label = format_body_label(
                &moon_base,
                m.solvent_flags,
                m.biosphere_origin,
                m.is_spacefaring_home,
            );

            commands.spawn((
                SystemEntity,
                SystemBody {
                    target: FocusTarget::Moon(idx, m_idx),
                    parent_planet: Some(idx),
                    rep_pos: moon_rep_pos,
                    rep_radius: moon_rep_r,
                    true_pos_km: moon_true_pos_km,
                    true_radius_km: m.radius_km.max(400.0),
                    semi_major_axis_km: m.orbit_radius_km,
                    orbit_angle: moon_angle,
                    orbit_speed_rad: moon_orbit_speed,
                    spin_speed: 0.22,
                    solvent_flags: m.solvent_flags,
                    biosphere_origin: m.biosphere_origin,
                    is_spacefaring: m.is_spacefaring_home,
                    label_text: moon_label,
                },
                Mesh3d(halo_sphere.clone()),
                MeshMaterial3d(m_mat),
                Transform::from_translation(moon_rep_pos).with_scale(Vec3::splat(moon_rep_r)),
                init_vis,
            ));
        }
    }

    // Spawn translucent 3D Goldilocks zone ribbons beneath Representative lineup
    let band_vis = if matches!(runner.viewport_mode, ViewportMode::System3D)
        && matches!(runner.view_mode, ViewMode::Representative)
    {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for (span, y_off, col) in [
        (water_span, -2.15f32, Color::srgba(0.14, 0.80, 0.96, 0.22)),
        (methane_span, -2.35f32, Color::srgba(0.95, 0.62, 0.16, 0.22)),
        (brine_span, -2.55f32, Color::srgba(0.64, 0.40, 0.96, 0.22)),
    ] {
        if let Some((x0, x1)) = span {
            let cx = (x0 + x1) * 0.5;
            let hw = ((x1 - x0) * 0.5).max(0.5);
            let mat = materials.add(StandardMaterial {
                base_color: col,
                alpha_mode: AlphaMode::Blend,
                unlit: true,
                ..default()
            });
            commands.spawn((
                SystemEntity,
                RepresentativeBand {
                    rep_center: Vec3::new(cx, y_off, 0.0),
                    half_width: hw,
                },
                Mesh3d(band_mesh.clone()),
                MeshMaterial3d(mat),
                Transform::from_xyz(cx, y_off, 0.0).with_scale(Vec3::new(hw * 2.0, 1.0, 1.0)),
                band_vis,
            ));
        }
    }
}

/// Rebuilds the interactive 3D galactic star cloud, glowing central bulge, and translucent
/// 3D panspermia wavefront spheres when `ViewportMode::Galaxy3D` is active.
fn rebuild_galaxy_3d_scene(
    mut commands: Commands,
    mut runner: ResMut<SimRunner>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if runner.viewport_mode != ViewportMode::Galaxy3D || !runner.dirty_galaxy_3d {
        return;
    }
    runner.dirty_galaxy_3d = false;
    commands.despawn_all::<With<GalaxyEntity>>();

    let star_mesh = meshes.add(Sphere::new(1.0).mesh().uv(8, 6));
    let dome_mesh = meshes.add(Sphere::new(1.0).mesh().uv(20, 14));

    // Glowing galactic core & outer halo bulge
    let core_inner_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(1.0, 0.84, 0.54, 0.24),
        emissive: LinearRgba::rgb(2.2, 1.5, 0.7),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        ..default()
    });
    let core_outer_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.45, 0.54, 0.92, 0.10),
        emissive: LinearRgba::rgb(0.42, 0.52, 0.95),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        ..default()
    });
    commands.spawn((
        GalaxyEntity,
        Mesh3d(dome_mesh.clone()),
        MeshMaterial3d(core_inner_mat),
        Transform::from_scale(Vec3::new(5.5, 2.2, 5.5)),
        Visibility::Visible,
    ));
    commands.spawn((
        GalaxyEntity,
        Mesh3d(dome_mesh.clone()),
        MeshMaterial3d(core_outer_mat),
        Transform::from_scale(Vec3::new(13.5, 3.6, 13.5)),
        Visibility::Visible,
    ));

    // Shared emissive materials for star cloud nodes
    let mat_lifeless = materials.add(StandardMaterial {
        base_color: Color::srgb(0.72, 0.84, 1.0),
        emissive: LinearRgba::rgb(0.75, 0.88, 1.15),
        unlit: true,
        ..default()
    });
    let mat_abio = materials.add(StandardMaterial {
        base_color: Color::srgb(0.20, 0.86, 0.62),
        emissive: LinearRgba::rgb(0.35, 1.80, 1.15),
        unlit: true,
        ..default()
    });
    let mat_pansp = materials.add(StandardMaterial {
        base_color: Color::srgb(0.96, 0.45, 0.72),
        emissive: LinearRgba::rgb(1.90, 0.65, 1.35),
        unlit: true,
        ..default()
    });
    let mat_civ = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.80, 0.24),
        emissive: LinearRgba::rgb(2.40, 1.70, 0.35),
        unlit: true,
        ..default()
    });
    let mat_selected = materials.add(StandardMaterial {
        base_color: Color::srgb(0.32, 0.94, 1.0),
        emissive: LinearRgba::rgb(0.70, 2.80, 3.20),
        unlit: true,
        ..default()
    });

    let selected_idx = runner.selected_star_index;
    let mut spawned_selected = false;

    let markers = &runner.map_markers;
    let stride = (markers.len() / 900).max(1);
    for m in markers.iter().step_by(stride) {
        let pos_3d = ly_to_galaxy_3d(m.position_ly);
        let is_sel = selected_idx == Some(m.star_index);
        if is_sel {
            spawned_selected = true;
        }
        let (mat, radius) = if is_sel {
            (mat_selected.clone(), 0.72f32)
        } else if m.is_spacefaring_at_tick {
            (mat_civ.clone(), 0.54f32)
        } else {
            match m.origin_at_tick {
                OriginType::Abiogenesis => (mat_abio.clone(), 0.42f32),
                OriginType::Panspermia => (mat_pansp.clone(), 0.42f32),
                OriginType::None => (mat_lifeless.clone(), 0.24f32),
            }
        };
        commands.spawn((
            GalaxyEntity,
            GalaxyStarNode {
                star_index: m.star_index,
                pos_3d,
            },
            Mesh3d(star_mesh.clone()),
            MeshMaterial3d(mat),
            Transform::from_translation(pos_3d).with_scale(Vec3::splat(radius)),
            Visibility::Visible,
        ));
    }

    // Ensure currently selected star is always rendered in 3D space even if strided out
    if let Some(sel_idx) = selected_idx {
        if !spawned_selected {
            if let Some(rec) = runner.sim.stars().get(sel_idx as usize) {
                let pos_ly = derive_star_position_by_id(
                    runner.sim.seed(),
                    rec.star_id,
                    &runner.sim.config().galaxy,
                );
                let pos_3d = ly_to_galaxy_3d(pos_ly);
                commands.spawn((
                    GalaxyEntity,
                    GalaxyStarNode {
                        star_index: sel_idx,
                        pos_3d,
                    },
                    Mesh3d(star_mesh.clone()),
                    MeshMaterial3d(mat_selected),
                    Transform::from_translation(pos_3d).with_scale(Vec3::splat(0.74)),
                    Visibility::Visible,
                ));
            }
        }
    }

    // Translucent 3D panspermia wavefront domes
    if runner.show_panspermia_overlay {
        let wf_mat = materials.add(StandardMaterial {
            base_color: Color::srgba(0.98, 0.62, 0.30, 0.065),
            emissive: LinearRgba::rgb(0.45, 0.22, 0.14),
            alpha_mode: AlphaMode::Add,
            unlit: true,
            ..default()
        });
        let wavefronts = runner.sim.active_donor_wavefronts(runner.view_tick);
        let wf_stride = (wavefronts.len() / 36).max(1);
        for wf in wavefronts.iter().step_by(wf_stride) {
            let pos_3d = ly_to_galaxy_3d(wf.position_ly);
            let r_u = (wf.reach_ly / GALAXY_LY_PER_UNIT).clamp(0.85, 34.0);
            commands.spawn((
                GalaxyEntity,
                Mesh3d(dome_mesh.clone()),
                MeshMaterial3d(wf_mat.clone()),
                Transform::from_translation(pos_3d).with_scale(Vec3::splat(r_u)),
                Visibility::Visible,
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_orbit_camera_and_picking(
    mouse_btn: Res<ButtonInput<MouseButton>>,
    mut motion_reader: MessageReader<MouseMotion>,
    mut wheel_reader: MessageReader<MouseWheel>,
    window_q: Query<&Window, With<PrimaryWindow>>,
    ui_hovered: Query<&Hovered, Or<(With<UiAction>, With<UiBlocksOrbit>)>>,
    cam_q: Query<(&Camera, &GlobalTransform), With<SystemCamera>>,
    bodies: Query<(&SystemBody, &Transform)>,
    galaxy_stars: Query<&GalaxyStarNode>,
    mut runner: ResMut<SimRunner>,
    mut cam_state: ResMut<SystemCameraState>,
) {
    let Ok(win) = window_q.single() else {
        return;
    };
    let Some(cursor) = win.cursor_position() else {
        motion_reader.clear();
        wheel_reader.clear();
        cam_state.pressed_in_viewport = false;
        return;
    };

    let (x0, y0, x1, y1) = cam_state.viewport_logical;
    let in_viewport = cursor.x >= x0 && cursor.x <= x1 && cursor.y >= y0 && cursor.y <= y1;
    let over_ui = ui_hovered.iter().any(|h| h.get());

    if mouse_btn.just_pressed(MouseButton::Left) {
        cam_state.pressed_in_viewport = in_viewport && !over_ui;
        cam_state.drag_accum_px = 0.0;
    }

    if !in_viewport || over_ui {
        motion_reader.clear();
        wheel_reader.clear();
        if !mouse_btn.pressed(MouseButton::Left) {
            cam_state.pressed_in_viewport = false;
        }
        return;
    }

    if mouse_btn.pressed(MouseButton::Left) && cam_state.pressed_in_viewport {
        let mut delta = Vec2::ZERO;
        for ev in motion_reader.read() {
            delta += ev.delta;
        }
        cam_state.drag_accum_px += delta.length();
        cam_state.yaw -= delta.x * 0.0065;
        cam_state.pitch = (cam_state.pitch + delta.y * 0.0065).clamp(-1.35, 1.35);
    } else {
        motion_reader.clear();
    }

    // Direct 3D viewport click-picking on short LMB click (drag < 5 px)
    if mouse_btn.just_released(MouseButton::Left) {
        if cam_state.pressed_in_viewport && cam_state.drag_accum_px < 5.0 {
            if let Ok((cam, cam_gtf)) = cam_q.single() {
                if let Ok(ray) = cam.viewport_to_world(cam_gtf, cursor) {
                    match runner.viewport_mode {
                        ViewportMode::System3D => {
                            let mut best_hit: Option<(f32, FocusTarget)> = None;
                            for (body, tf) in &bodies {
                                let center = tf.translation;
                                let oc = center - ray.origin;
                                let proj = oc.dot(*ray.direction);
                                if proj <= 0.0 {
                                    continue;
                                }
                                let closest_pt = ray.origin + (*ray.direction) * proj;
                                let dist_sq = (center - closest_pt).length_squared();
                                let base_r = tf.scale.x * 1.25;
                                // Forgiving angular pick tolerance in TrueScale for distant bodies
                                let pick_r = match runner.view_mode {
                                    ViewMode::Representative => base_r.max(0.45),
                                    ViewMode::TrueScale => base_r.max(proj * 0.028),
                                };
                                if dist_sq <= pick_r * pick_r {
                                    if best_hit.is_none_or(|(best_t, _)| proj < best_t) {
                                        best_hit = Some((proj, body.target));
                                    }
                                }
                            }
                            if let Some((_, target)) = best_hit {
                                runner.set_focus_target(target);
                            }
                        }
                        ViewportMode::Galaxy3D => {
                            let mut best_hit: Option<(f32, u32)> = None;
                            for node in &galaxy_stars {
                                let oc = node.pos_3d - ray.origin;
                                let proj = oc.dot(*ray.direction);
                                if proj <= 0.0 {
                                    continue;
                                }
                                let closest_pt = ray.origin + (*ray.direction) * proj;
                                let dist_sq = (node.pos_3d - closest_pt).length_squared();
                                let pick_r = (proj * 0.024).max(0.75);
                                if dist_sq <= pick_r * pick_r {
                                    if best_hit.is_none_or(|(best_t, _)| proj < best_t) {
                                        best_hit = Some((proj, node.star_index));
                                    }
                                }
                            }
                            if let Some((_, hit_idx)) = best_hit {
                                if runner.selected_star_index == Some(hit_idx) {
                                    runner.set_viewport_mode(ViewportMode::System3D);
                                } else {
                                    runner.select_star(hit_idx);
                                    runner.dirty_galaxy_3d = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        cam_state.pressed_in_viewport = false;
    }

    for ev in wheel_reader.read() {
        let zoom_factor = (1.0 - ev.y * 0.12).clamp(0.65, 1.45);
        let (min_d, max_d) = match runner.viewport_mode {
            ViewportMode::System3D => (0.15, 250_000.0),
            ViewportMode::Galaxy3D => (6.0, 260.0),
        };
        cam_state.distance = (cam_state.distance * zoom_factor).clamp(min_d, max_d);
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn apply_dual_scale_and_floating_origin(
    time: Res<Time>,
    runner: Res<SimRunner>,
    mut cam_state: ResMut<SystemCameraState>,
    mut bodies: Query<
        (&mut SystemBody, &mut Transform, &mut Visibility),
        (
            Without<SystemCamera>,
            Without<SystemSunLight>,
            Without<BackgroundStarfield>,
            Without<RepresentativeBand>,
            Without<GalaxyEntity>,
        ),
    >,
    mut bands: Query<
        (&RepresentativeBand, &mut Transform, &mut Visibility),
        (
            Without<SystemBody>,
            Without<SystemCamera>,
            Without<SystemSunLight>,
            Without<BackgroundStarfield>,
            Without<GalaxyEntity>,
        ),
    >,
    mut galaxy_ents: Query<
        &mut Visibility,
        (
            With<GalaxyEntity>,
            Without<SystemBody>,
            Without<RepresentativeBand>,
            Without<SystemCamera>,
            Without<SystemSunLight>,
            Without<BackgroundStarfield>,
        ),
    >,
    mut cam_q: Query<
        &mut Transform,
        (
            With<SystemCamera>,
            Without<SystemSunLight>,
            Without<BackgroundStarfield>,
            Without<SystemBody>,
            Without<RepresentativeBand>,
            Without<GalaxyEntity>,
        ),
    >,
    mut sun_q: Query<
        (&mut Transform, &mut DirectionalLight),
        (
            With<SystemSunLight>,
            Without<BackgroundStarfield>,
            Without<SystemCamera>,
            Without<SystemBody>,
            Without<RepresentativeBand>,
            Without<GalaxyEntity>,
        ),
    >,
    mut starfield_q: Query<
        &mut Transform,
        (
            With<BackgroundStarfield>,
            Without<SystemCamera>,
            Without<SystemSunLight>,
            Without<SystemBody>,
            Without<RepresentativeBand>,
            Without<GalaxyEntity>,
        ),
    >,
) {
    let Ok(mut cam_tf) = cam_q.single_mut() else {
        return;
    };

    let dt = time.delta_secs();
    let viewport_switched = cam_state.last_viewport_mode != runner.viewport_mode;

    match runner.viewport_mode {
        ViewportMode::Galaxy3D => {
            if viewport_switched {
                cam_state.last_viewport_mode = ViewportMode::Galaxy3D;
                cam_state.yaw = 0.35;
                cam_state.pitch = 0.62;
                cam_state.distance = 92.0;
            }
            for (_, _, mut vis) in &mut bodies {
                *vis = Visibility::Hidden;
            }
            for (_, _, mut vis) in &mut bands {
                *vis = Visibility::Hidden;
            }
            for mut vis in &mut galaxy_ents {
                *vis = Visibility::Visible;
            }
        }
        ViewportMode::System3D => {
            for mut vis in &mut galaxy_ents {
                *vis = Visibility::Hidden;
            }

            // Advance Keplerian orbital motion before reading focus_true_km so the True-Scale
            // floating origin smoothly tracks the moving focused planet/moon with zero jitter.
            if runner.orbit_motion && dt > 0.0 {
                let mut planet_positions = [DVec3::ZERO; 16];
                for (mut body, _, _) in &mut bodies {
                    if let FocusTarget::Planet(pi) = body.target {
                        body.orbit_angle = (body.orbit_angle + body.orbit_speed_rad * dt as f64)
                            % std::f64::consts::TAU;
                        let ang = body.orbit_angle;
                        body.true_pos_km = DVec3::new(
                            body.semi_major_axis_km * ang.cos(),
                            0.0,
                            body.semi_major_axis_km * ang.sin(),
                        );
                        if pi < planet_positions.len() {
                            planet_positions[pi] = body.true_pos_km;
                        }
                    }
                }
                for (mut body, _, _) in &mut bodies {
                    if let Some(pi) = body.parent_planet {
                        body.orbit_angle = (body.orbit_angle + body.orbit_speed_rad * dt as f64)
                            % std::f64::consts::TAU;
                        let ang = body.orbit_angle;
                        let parent_km = planet_positions.get(pi).copied().unwrap_or(DVec3::ZERO);
                        body.true_pos_km = parent_km
                            + DVec3::new(
                                body.semi_major_axis_km * ang.cos(),
                                0.0,
                                body.semi_major_axis_km * ang.sin(),
                            );
                    }
                }
            }

            // Locate focused body metadata AFTER any orbital motion update
            let mut focus_rep_pos = Vec3::ZERO;
            let mut focus_rep_radius = 2.0f32;
            let mut focus_true_km = DVec3::ZERO;
            let mut focus_true_radius_km = 695_700.0f64;
            let mut found_focus = false;

            for (body, _, _) in &bodies {
                if body.target == runner.focus_target {
                    focus_rep_pos = body.rep_pos;
                    focus_rep_radius = body.rep_radius;
                    focus_true_km = body.true_pos_km;
                    focus_true_radius_km = body.true_radius_km;
                    found_focus = true;
                    break;
                }
            }

            let context_changed = viewport_switched
                || cam_state.last_mode != runner.view_mode
                || cam_state.last_focus != runner.focus_target
                || cam_state.last_star != runner.selected_star_index;

            if context_changed && found_focus {
                cam_state.last_viewport_mode = ViewportMode::System3D;
                cam_state.last_mode = runner.view_mode;
                cam_state.last_focus = runner.focus_target;
                cam_state.last_star = runner.selected_star_index;

                match runner.view_mode {
                    ViewMode::Representative => {
                        cam_state.yaw = 0.0;
                        cam_state.pitch = 0.22;
                        cam_state.distance = match runner.focus_target {
                            FocusTarget::Star => 18.5,
                            FocusTarget::Planet(_) => (focus_rep_radius * 5.2).max(3.8),
                            FocusTarget::Moon(_, _) => (focus_rep_radius * 9.5).max(1.8),
                        };
                    }
                    ViewMode::TrueScale => {
                        let true_r_units = (focus_true_radius_km / KM_PER_TRUE_UNIT).max(0.02) as f32;
                        cam_state.yaw = 0.35;
                        cam_state.pitch = 0.24;
                        cam_state.distance = (true_r_units * 4.5).max(0.28);
                    }
                }
            } else if viewport_switched {
                cam_state.last_viewport_mode = ViewportMode::System3D;
            }

            match runner.view_mode {
                ViewMode::Representative => {
                    let lineup_center = if matches!(runner.focus_target, FocusTarget::Star) {
                        Vec3::new(3.5, 0.0, 0.0)
                    } else {
                        focus_rep_pos
                    };

                    for (body, mut tf, mut vis) in &mut bodies {
                        *vis = Visibility::Visible;
                        tf.translation = body.rep_pos - lineup_center;
                        tf.scale = Vec3::splat(body.rep_radius);
                        tf.rotate_y(body.spin_speed * dt);
                    }

                    for (band, mut tf, mut vis) in &mut bands {
                        *vis = Visibility::Visible;
                        tf.translation = band.rep_center - lineup_center;
                        tf.scale = Vec3::new(band.half_width * 2.0, 1.0, 1.0);
                    }

                    if let Ok((mut sun_tf, mut light)) = sun_q.single_mut() {
                        sun_tf.translation = Vec3::new(-12.0, 8.0, 10.0);
                        sun_tf.look_at(Vec3::ZERO, Vec3::Y);
                        light.color = Color::WHITE;
                        light.illuminance = 17_000.0;
                    }
                }
                ViewMode::TrueScale => {
                    // Floating Origin: subtract focused body's f64 km coordinates BEFORE casting to f32!
                    for (body, mut tf, mut vis) in &mut bodies {
                        *vis = Visibility::Visible;
                        let rel_km = body.true_pos_km - focus_true_km;
                        let rel_units = (rel_km / KM_PER_TRUE_UNIT).as_vec3();
                        let radius_units = ((body.true_radius_km / KM_PER_TRUE_UNIT).max(0.015)) as f32;
                        tf.translation = rel_units;
                        tf.scale = Vec3::splat(radius_units);
                        tf.rotate_y(body.spin_speed * dt);
                    }

                    for (_, _, mut vis) in &mut bands {
                        *vis = Visibility::Hidden;
                    }

                    if let Ok((mut sun_tf, mut light)) = sun_q.single_mut() {
                        if let Some(sys) = &runner.expanded_system {
                            let c = sys.star.rgb_color;
                            light.color = Color::srgb(c[0], c[1], c[2]);
                        }
                        let star_rel = (-focus_true_km / KM_PER_TRUE_UNIT).as_vec3();
                        if star_rel.length_squared() > 1e-4 {
                            sun_tf.translation = star_rel.normalize() * 10.0 + Vec3::new(0.0, 1.2, 0.0);
                            sun_tf.look_at(Vec3::ZERO, Vec3::Y);
                        } else {
                            sun_tf.translation = Vec3::new(0.0, 8.0, 10.0);
                            sun_tf.look_at(Vec3::ZERO, Vec3::Y);
                        }
                        light.illuminance = 20_000.0;
                    }
                }
            }
        }
    }

    // Position orbit camera around local origin (0, 0, 0)
    let cp = cam_state.pitch.cos();
    let offset = Vec3::new(
        cam_state.distance * cp * cam_state.yaw.sin(),
        cam_state.distance * cam_state.pitch.sin(),
        cam_state.distance * cp * cam_state.yaw.cos(),
    );
    cam_tf.translation = offset;
    cam_tf.look_at(Vec3::ZERO, Vec3::Y);

    // Keep deep-space starfield centered on the camera & always behind all foreground bodies
    if let Ok(mut sf_tf) = starfield_q.single_mut() {
        sf_tf.translation = cam_tf.translation;
        let sky_r = (cam_state.distance * 12.0).max(500.0);
        sf_tf.scale = Vec3::splat(sky_r);
    }
}

fn draw_system_gizmos(
    runner: Res<SimRunner>,
    bodies: Query<(&SystemBody, &Transform)>,
    mut gizmos: Gizmos,
) {
    if runner.viewport_mode == ViewportMode::Galaxy3D {
        draw_galaxy_3d_gizmos(&runner, &mut gizmos);
        return;
    }

    if runner.expanded_system.is_none() {
        return;
    }

    match runner.view_mode {
        ViewMode::Representative => {
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            for (_, tf) in &bodies {
                min_x = min_x.min(tf.translation.x);
                max_x = max_x.max(tf.translation.x);
            }
            if min_x < max_x {
                gizmos.line(
                    Vec3::new(min_x, -2.75, 0.0),
                    Vec3::new(max_x + 1.0, -2.75, 0.0),
                    Color::srgba(0.24, 0.34, 0.50, 0.55),
                );
            }

            for (body, tf) in &bodies {
                if matches!(body.target, FocusTarget::Star) {
                    continue;
                }
                let p = tf.translation;
                let r = tf.scale.x;

                // Moons get a vertical tether down toward their host planet + biosphere halo
                if body.parent_planet.is_some() {
                    gizmos.line(
                        Vec3::new(p.x, p.y - r - 0.02, 0.0),
                        Vec3::new(p.x, p.y - 0.38, 0.0),
                        Color::srgba(0.45, 0.58, 0.78, 0.45),
                    );
                    draw_biosphere_halo(&mut gizmos, body, p, r);
                    continue;
                }

                // Crisp solvent indicator ticks beneath each habitable planet
                let mut bar_y = -r - 0.45;
                if body.solvent_flags.has_water() {
                    gizmos.line(
                        Vec3::new(p.x - r - 0.22, bar_y, 0.0),
                        Vec3::new(p.x + r + 0.22, bar_y, 0.0),
                        Color::srgb(0.18, 0.86, 0.98),
                    );
                    bar_y -= 0.18;
                }
                if body.solvent_flags.has_methane() {
                    gizmos.line(
                        Vec3::new(p.x - r - 0.22, bar_y, 0.0),
                        Vec3::new(p.x + r + 0.22, bar_y, 0.0),
                        Color::srgb(0.95, 0.62, 0.16),
                    );
                    bar_y -= 0.18;
                }
                if body.solvent_flags.has_subsurface() {
                    gizmos.line(
                        Vec3::new(p.x - r - 0.22, bar_y, 0.0),
                        Vec3::new(p.x + r + 0.22, bar_y, 0.0),
                        Color::srgb(0.68, 0.45, 0.98),
                    );
                }

                draw_biosphere_halo(&mut gizmos, body, p, r);
            }
        }
        ViewMode::TrueScale => {
            let mut focus_true_km = DVec3::ZERO;
            let mut star_rel = Vec3::ZERO;
            let mut focus_radius = 1.0f32;

            for (body, tf) in &bodies {
                if body.target == runner.focus_target {
                    focus_true_km = body.true_pos_km;
                    focus_radius = tf.scale.x;
                }
                if matches!(body.target, FocusTarget::Star) {
                    star_rel = tf.translation;
                }
            }

            // Determine which planet's moon system (if any) is currently focused
            let focused_planet_idx = match runner.focus_target {
                FocusTarget::Planet(pi) | FocusTarget::Moon(pi, _) => Some(pi),
                FocusTarget::Star => None,
            };
            let focused_planet_pos_km = focused_planet_idx.and_then(|pi| {
                bodies
                    .iter()
                    .find(|(b, _)| b.target == FocusTarget::Planet(pi))
                    .map(|(b, _)| b.true_pos_km)
            });

            // Draw jitter-free floating-origin orbital paths computed in f64 before subtracting focus
            for (body, tf) in &bodies {
                if matches!(body.target, FocusTarget::Star) || body.semi_major_axis_km <= 0.0 {
                    continue;
                }

                // Moon orbits around the currently focused planet
                if let Some(parent_pi) = body.parent_planet {
                    if focused_planet_idx == Some(parent_pi) {
                        if let Some(parent_km) = focused_planet_pos_km {
                            let m_col = if body.solvent_flags.has_water() {
                                Color::srgba(0.20, 0.86, 0.98, 0.45)
                            } else if body.solvent_flags.has_methane() {
                                Color::srgba(0.95, 0.62, 0.16, 0.42)
                            } else if body.solvent_flags.has_subsurface() {
                                Color::srgba(0.68, 0.45, 0.98, 0.42)
                            } else {
                                Color::srgba(0.55, 0.66, 0.82, 0.30)
                            };
                            let r_km = body.semi_major_axis_km;
                            let segs = 64usize;
                            let mut prev: Option<Vec3> = None;
                            for i in 0..=segs {
                                let ang = (i as f64 / segs as f64) * std::f64::consts::TAU;
                                let w_km = parent_km + DVec3::new(r_km * ang.cos(), 0.0, r_km * ang.sin());
                                let rel = ((w_km - focus_true_km) / KM_PER_TRUE_UNIT).as_vec3();
                                if let Some(p0) = prev {
                                    gizmos.line(p0, rel, m_col);
                                }
                                prev = Some(rel);
                            }
                        }
                        draw_biosphere_halo(&mut gizmos, body, tf.translation, tf.scale.x);
                    }
                    continue;
                }

                let orbit_col = if body.solvent_flags.has_water() {
                    Color::srgba(0.18, 0.84, 0.98, 0.36)
                } else if body.solvent_flags.has_methane() {
                    Color::srgba(0.95, 0.62, 0.16, 0.34)
                } else if body.solvent_flags.has_subsurface() {
                    Color::srgba(0.68, 0.45, 0.98, 0.34)
                } else {
                    Color::srgba(0.32, 0.44, 0.66, 0.22)
                };

                let a_km = body.semi_major_axis_km;
                let segments = 96usize;
                let mut prev: Option<Vec3> = None;
                for i in 0..=segments {
                    let ang = (i as f64 / segments as f64) * std::f64::consts::TAU;
                    let world_km = DVec3::new(a_km * ang.cos(), 0.0, a_km * ang.sin());
                    let rel = ((world_km - focus_true_km) / KM_PER_TRUE_UNIT).as_vec3();
                    if let Some(p0) = prev {
                        gizmos.line(p0, rel, orbit_col);
                    }
                    prev = Some(rel);
                }

                // High-resolution local orbital arc around the focused planet so zoomed-in curvature is silky smooth
                if body.target == runner.focus_target {
                    let arc_span = 0.08f64;
                    let arc_steps = 40usize;
                    let mut p_prev: Option<Vec3> = None;
                    for i in 0..=arc_steps {
                        let t = (i as f64 / arc_steps as f64) * 2.0 - 1.0;
                        let ang = body.orbit_angle + t * arc_span;
                        let world_km = DVec3::new(a_km * ang.cos(), 0.0, a_km * ang.sin());
                        let rel = ((world_km - focus_true_km) / KM_PER_TRUE_UNIT).as_vec3();
                        if let Some(p0) = p_prev {
                            gizmos.line(p0, rel, Color::srgba(0.38, 0.88, 1.0, 0.55));
                        }
                        p_prev = Some(rel);
                    }
                }

                draw_biosphere_halo(&mut gizmos, body, tf.translation, tf.scale.x);
            }

            // Subtle beacon ray pointing toward the host star when inspecting an outer planet
            if !matches!(runner.focus_target, FocusTarget::Star) && star_rel.length() > 1.0 {
                let dir = star_rel.normalize();
                gizmos.line(
                    dir * (focus_radius * 1.8),
                    dir * (focus_radius * 9.0),
                    Color::srgba(1.0, 0.88, 0.45, 0.55),
                );
            }
        }
    }
}

fn draw_galaxy_3d_gizmos(runner: &SimRunner, gizmos: &mut Gizmos) {
    let flat_rot = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    // Galactic radial reference rings (15k, 30k, 50k ly) and subtle XZ axes
    for (r, alpha) in [(15.0f32, 0.16f32), (30.0, 0.14), (50.0, 0.22)] {
        gizmos.circle(
            Isometry3d::new(Vec3::ZERO, flat_rot),
            r,
            Color::srgba(0.32, 0.48, 0.78, alpha),
        );
    }
    gizmos.line(
        Vec3::new(-50.0, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 0.0),
        Color::srgba(0.26, 0.38, 0.62, 0.14),
    );
    gizmos.line(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(0.0, 0.0, 50.0),
        Color::srgba(0.26, 0.38, 0.62, 0.14),
    );

    let view_tick = runner.view_tick;
    let seed = runner.sim.seed();
    let galaxy_cfg = &runner.sim.config().galaxy;
    let stars = runner.sim.stars();

    // 3D panspermia seeding arcs
    if runner.show_panspermia_overlay {
        let links = runner.sim.panspermia_links_up_to(view_tick);
        let stride = (links.len() / 400).max(1);
        for link in links.iter().step_by(stride) {
            let (Some(d_rec), Some(t_rec)) = (
                stars.get(link.donor_index as usize),
                stars.get(link.target_index as usize),
            ) else {
                continue;
            };
            let p0 = ly_to_galaxy_3d(derive_star_position_by_id(seed, d_rec.star_id, galaxy_cfg));
            let p1 = ly_to_galaxy_3d(derive_star_position_by_id(seed, t_rec.star_id, galaxy_cfg));
            let dist = p0.distance(p1);
            let mid = (p0 + p1) * 0.5 + Vec3::Y * (0.6 + dist * 0.09).min(6.0);
            let age = view_tick.saturating_sub(link.tick);
            let col = if age <= 15 {
                Color::srgba(0.96, 0.40, 0.76, 0.55)
            } else {
                Color::srgba(0.86, 0.34, 0.68, 0.22)
            };
            gizmos.line(p0, mid, col);
            gizmos.line(mid, p1, col);
        }
    }

    // Recent core-collapse supernova flashes (3-axis 3D starbursts)
    let recent_sn = runner.sim.recent_supernovae_at(view_tick, 5);
    let sn_stride = (recent_sn.len() / 40).max(1);
    for sn in recent_sn.iter().step_by(sn_stride) {
        if let Some(rec) = stars.get(sn.star_index as usize) {
            let p = ly_to_galaxy_3d(derive_star_position_by_id(seed, rec.star_id, galaxy_cfg));
            let age = view_tick.saturating_sub(sn.tick) as f32;
            let fade = (1.0 - age / 6.0).clamp(0.30, 1.0);
            let arm = if age <= 1.0 { 1.65 } else { 1.15 };
            let core_col = Color::srgba(1.0, 0.94, 0.78, 0.95 * fade);
            let halo_col = Color::srgba(1.0, 0.56, 0.20, 0.75 * fade);
            gizmos.line(p - Vec3::X * arm, p + Vec3::X * arm, core_col);
            gizmos.line(p - Vec3::Y * arm, p + Vec3::Y * arm, core_col);
            gizmos.line(p - Vec3::Z * arm, p + Vec3::Z * arm, core_col);
            gizmos.circle(Isometry3d::new(p, flat_rot), arm * 0.65, halo_col);
        }
    }

    // Highlight selected star + bright cyan 3D ancestor lineage chain & emerald root halo
    if let Some(sel_idx) = runner.selected_star_index {
        if let Some(sel_rec) = stars.get(sel_idx as usize) {
            let sel_pos = ly_to_galaxy_3d(derive_star_position_by_id(
                seed,
                sel_rec.star_id,
                galaxy_cfg,
            ));
            gizmos.circle(
                Isometry3d::new(sel_pos, flat_rot),
                1.45,
                Color::srgb(0.22, 0.92, 1.0),
            );
            gizmos.line(
                sel_pos - Vec3::Y * 2.0,
                sel_pos + Vec3::Y * 2.0,
                Color::srgba(0.22, 0.92, 1.0, 0.75),
            );
        }

        if runner.show_panspermia_overlay {
            let chain = runner.sim.lineage_chain(sel_idx as usize, view_tick);
            let mut root_idx: Option<u32> = None;
            for link in &chain {
                root_idx = Some(link.donor_index);
                if let (Some(d_rec), Some(t_rec)) = (
                    stars.get(link.donor_index as usize),
                    stars.get(link.target_index as usize),
                ) {
                    let p0 = ly_to_galaxy_3d(derive_star_position_by_id(
                        seed,
                        d_rec.star_id,
                        galaxy_cfg,
                    ));
                    let p1 = ly_to_galaxy_3d(derive_star_position_by_id(
                        seed,
                        t_rec.star_id,
                        galaxy_cfg,
                    ));
                    let mid = (p0 + p1) * 0.5 + Vec3::Y * (1.1 + p0.distance(p1) * 0.12).min(8.0);
                    gizmos.line(p0, mid, Color::srgb(0.28, 0.95, 1.0));
                    gizmos.line(mid, p1, Color::srgb(0.28, 0.95, 1.0));
                    gizmos.circle(
                        Isometry3d::new(p0, flat_rot),
                        0.95,
                        Color::srgb(0.98, 0.78, 0.20),
                    );
                }
            }
            if let Some(root) = root_idx {
                if let Some(r_rec) = stars.get(root as usize) {
                    let rp = ly_to_galaxy_3d(derive_star_position_by_id(
                        seed,
                        r_rec.star_id,
                        galaxy_cfg,
                    ));
                    gizmos.circle(
                        Isometry3d::new(rp, flat_rot),
                        1.55,
                        Color::srgb(0.20, 0.88, 0.62),
                    );
                }
            }
        }
    }
}

/// Projects 3D celestial bodies (or the selected star in Galaxy3D) into full-window logical screen
/// coordinates for floating 2D UI labels rendered over the center viewport.
pub(crate) fn project_3d_labels(
    runner: Res<SimRunner>,
    cam_state: Res<SystemCameraState>,
    cam_q: Query<(&Camera, &Transform), With<SystemCamera>>,
    bodies: Query<(&SystemBody, &Transform)>,
    mut projected: ResMut<ProjectedBodyLabels>,
) {
    projected.items.clear();
    if !runner.show_3d_labels {
        return;
    }
    let Ok((cam, cam_tf)) = cam_q.single() else {
        return;
    };
    // Build fresh GlobalTransform directly from this frame's updated Transform (zero frame lag!)
    let cam_gtf = GlobalTransform::from(*cam_tf);
    let (x0, y0, x1, y1) = cam_state.viewport_logical;
    let safe_x0 = x0 + 18.0;
    let safe_x1 = (x1 - 74.0).max(safe_x0 + 10.0);
    let safe_y0 = y0 + 78.0;
    let safe_y1 = (y1 - 28.0).max(safe_y0 + 10.0);

    match runner.viewport_mode {
        ViewportMode::System3D => {
            let focused_planet_idx = match runner.focus_target {
                FocusTarget::Planet(pi) | FocusTarget::Moon(pi, _) => Some(pi),
                FocusTarget::Star => None,
            };

            for (body, tf) in &bodies {
                if projected.items.len() >= MAX_3D_LABELS {
                    break;
                }
                // In TrueScale keep moons uncluttered unless orbiting the focused planet or living
                if runner.view_mode == ViewMode::TrueScale {
                    if let Some(pi) = body.parent_planet {
                        if focused_planet_idx != Some(pi)
                            && matches!(body.biosphere_origin, OriginType::None)
                        {
                            continue;
                        }
                    }
                }

                let lift = match runner.view_mode {
                    ViewMode::Representative => tf.scale.x * 1.15 + 0.14,
                    ViewMode::TrueScale => (tf.scale.x * 1.20).max(0.04),
                };
                let world_pos = tf.translation + Vec3::Y * lift;
                if let Ok(screen_pos) = cam.world_to_viewport(&cam_gtf, world_pos) {
                    if screen_pos.x >= safe_x0
                        && screen_pos.x <= safe_x1
                        && screen_pos.y >= safe_y0
                        && screen_pos.y <= safe_y1
                    {
                        let color = if body.target == runner.focus_target {
                            Color::srgb(0.32, 0.94, 1.0)
                        } else if body.is_spacefaring {
                            Color::srgb(1.0, 0.82, 0.30)
                        } else {
                            match body.biosphere_origin {
                                OriginType::Abiogenesis => Color::srgb(0.34, 0.92, 0.68),
                                OriginType::Panspermia => Color::srgb(0.98, 0.56, 0.80),
                                OriginType::None => {
                                    if body.solvent_flags.has_water() {
                                        Color::srgb(0.45, 0.88, 0.98)
                                    } else if body.solvent_flags.has_methane() {
                                        Color::srgb(0.96, 0.72, 0.34)
                                    } else if body.solvent_flags.has_subsurface() {
                                        Color::srgb(0.76, 0.60, 0.98)
                                    } else {
                                        Color::srgb(0.80, 0.86, 0.95)
                                    }
                                }
                            }
                        };
                        projected.items.push(ProjectedLabel {
                            screen_pos: Vec2::new(screen_pos.x - 18.0, screen_pos.y - 14.0),
                            text: body.label_text.clone(),
                            color,
                        });
                    }
                }
            }
        }
        ViewportMode::Galaxy3D => {
            if let (Some(sel_idx), Some(sys)) = (runner.selected_star_index, &runner.expanded_system)
            {
                if let Some(rec) = runner.sim.stars().get(sel_idx as usize) {
                    let pos_3d = ly_to_galaxy_3d(derive_star_position_by_id(
                        runner.sim.seed(),
                        rec.star_id,
                        &runner.sim.config().galaxy,
                    ));
                    if let Ok(screen_pos) =
                        cam.world_to_viewport(&cam_gtf, pos_3d + Vec3::Y * 1.45)
                    {
                        if screen_pos.x >= safe_x0
                            && screen_pos.x <= safe_x1
                            && screen_pos.y >= safe_y0
                            && screen_pos.y <= safe_y1
                        {
                            projected.items.push(ProjectedLabel {
                                screen_pos: Vec2::new(screen_pos.x - 24.0, screen_pos.y - 16.0),
                                text: format!("★ {} ({})", sys.star.designation, sys.star.spectral_label),
                                color: Color::srgb(0.34, 0.95, 1.0),
                            });
                        }
                    }
                }
            }
        }
    }
}

fn draw_biosphere_halo(gizmos: &mut Gizmos, body: &SystemBody, center: Vec3, radius: f32) {
    let halo_col = if body.is_spacefaring {
        Some(Color::srgb(0.98, 0.75, 0.15))
    } else {
        match body.biosphere_origin {
            OriginType::Abiogenesis => Some(Color::srgb(0.20, 0.83, 0.60)),
            OriginType::Panspermia => Some(Color::srgb(0.96, 0.45, 0.71)),
            OriginType::None => None,
        }
    };

    if let Some(col) = halo_col {
        gizmos.circle(
            Isometry3d::new(center, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            radius * 1.48,
            col,
        );
    }
}
