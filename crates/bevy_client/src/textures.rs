//! Procedural RGBA textures for:
//! 1. Static galactic density background map + filtered living-star marker overlay
//! 2. Abiogenesis vs. Panspermia vs. Spacefaring time-series chart with scrub cursor

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use sim_core::{
    GRID_X, GRID_Y, GRID_Z, GalaxyConfig, OriginType, SectorCoord,
    derive_star_position_by_id, rng::sector_density_and_region,
};

use crate::state::{ChartMode, SimRunner};

pub const MAP_TEX_SIZE: usize = 280;
pub const CHART_TEX_W: usize = 560;
pub const CHART_TEX_H: usize = 112;
/// The chart's plot padding in texture pixels (left, right); shared with the axis labels under it.
pub const CHART_PAD_L: usize = 8;
pub const CHART_PAD_R: usize = 8;
pub const CHART_PAD_T: usize = 10;
pub const CHART_PAD_B: usize = 10;

/// Extracts the three plotted series `[s0, s1, s2]` for an `EpochSummary` in the given `ChartMode`.
#[inline]
pub fn chart_series(h: &sim_core::EpochSummary, mode: ChartMode) -> [u64; 3] {
    match mode {
        ChartMode::ActiveLife => [
            h.active_abiogenesis_stars,
            h.active_panspermia_stars,
            h.active_spacefaring_stars,
        ],
        ChartMode::CumulativeLife => [
            h.cumulative_abiogenesis_stars,
            h.cumulative_panspermia_stars,
            h.cumulative_spacefaring_stars,
        ],
        ChartMode::Solvents => h.solvent_biosphere_counts,
        ChartMode::Astro => [
            (h.mean_metallicity * 1000.0).round().max(0.0) as u64, // milli-Z_sun
            h.stars_born_this_tick,                                // SFR (stars/tick)
            h.supernovae_this_tick.saturating_mul(10),             // SNe x10 for visibility
        ],
    }
}

/// Series colors `[s0, s1, s2]` for each `ChartMode`.
pub fn chart_colors(mode: ChartMode) -> [[u8; 3]; 3] {
    match mode {
        ChartMode::ActiveLife | ChartMode::CumulativeLife => {
            [[52, 211, 153], [244, 114, 182], [251, 191, 36]]
        }
        ChartMode::Solvents => [[46, 214, 250], [245, 166, 35], [174, 118, 252]],
        ChartMode::Astro => [[46, 214, 250], [251, 191, 36], [248, 113, 113]],
    }
}

/// The chart's y-axis ceiling for a specific `ChartMode` (at least 1).
pub fn chart_max_for_mode(history: &[sim_core::EpochSummary], mode: ChartMode) -> f32 {
    history
        .iter()
        .map(|h| {
            let [a, b, c] = chart_series(h, mode);
            a.max(b).max(c)
        })
        .max()
        .unwrap_or(1)
        .max(1) as f32
}

/// The chart's y-axis ceiling across both the live run and any pinned A/B baseline.
pub fn chart_max_for_runner(runner: &SimRunner) -> f32 {
    let live = chart_max_for_mode(runner.sim.history(), runner.chart_mode);
    if let Some(base) = &runner.pinned_baseline {
        live.max(chart_max_for_mode(&base.history, runner.chart_mode))
    } else {
        live
    }
}

/// The chart's y-axis ceiling for active life curves (at least 1).
#[allow(dead_code)]
pub fn chart_max(history: &[sim_core::EpochSummary]) -> f32 {
    chart_max_for_mode(history, ChartMode::ActiveLife)
}

/// The tick values on the y axis: 0 and round multiples (1, 2 or 5 times a power of ten) about a fifth of the
/// ceiling apart, so a chart that peaks at 40 reads 0 10 20 30 40 and one that peaks at 9,000 reads 0 2k 4k 6k 8k.
pub fn nice_ticks(max_val: f32) -> Vec<u64> {
    let raw = (max_val / 5.0).max(1.0);
    let mag = 10f32.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag).max(1.0) as u64;
    (0..).map(|i| i * step).take_while(|v| *v as f32 <= max_val).collect()
}

/// A y-axis label: whole numbers, with thousands and millions abbreviated.
pub fn tick_label(v: u64) -> String {
    match v {
        v if v >= 1_000_000 && v % 100_000 == 0 => format!("{}M", trim(v as f32 / 1e6)),
        v if v >= 1_000 && v % 100 == 0 => format!("{}k", trim(v as f32 / 1e3)),
        v => v.to_string(),
    }
}

fn trim(x: f32) -> String {
    let s = format!("{x:.1}");
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

/// The billion-year marks on the chart's x axis: every whole Gyr from 0, thinned to every 2nd, 5th or 10th once the
/// run is long enough that they would crowd. Empty when the run is too short to span a whole Gyr.
pub fn gyr_marks(max_gyr: f32) -> Vec<u32> {
    let step = match max_gyr {
        g if g <= 12.0 => 1,
        g if g <= 25.0 => 2,
        g if g <= 60.0 => 5,
        _ => 10,
    };
    (0..=(max_gyr.floor() as u32)).step_by(step).collect()
}

/// Resource owning the dynamic Bevy `Image` handles for the galactic map and time-series chart.
#[derive(Resource)]
pub struct VisualTextures {
    pub galaxy_bg_rgba: Vec<u8>,
    pub galaxy_map_handle: Handle<Image>,
    pub chart_handle: Handle<Image>,
}

pub struct VisualTexturesPlugin;

impl Plugin for VisualTexturesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, init_visual_textures)
            .add_systems(Update, (update_galaxy_map_texture, update_chart_texture));
    }
}

fn make_rgba_image(width: usize, height: usize, data: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

/// Pre-bakes a smooth top-down (X, Y) density map of the galaxy (bulge + disk + spiral arms + reticle).
fn bake_galaxy_background(galaxy: &GalaxyConfig) -> Vec<u8> {
    // Accumulate sector density along Z column for each (x, y) sector cell
    let mut col_density = vec![0.0f32; GRID_X * GRID_Y];
    let mut max_d = 1e-6f32;
    for sy in 0..GRID_Y {
        for sx in 0..GRID_X {
            let mut sum = 0.0f32;
            for sz in 0..GRID_Z {
                let (w, _) = sector_density_and_region(
                    SectorCoord::new(sx as u8, sy as u8, sz as u8).to_id(),
                    galaxy,
                );
                sum += w;
            }
            col_density[sy * GRID_X + sx] = sum;
            if sum > max_d {
                max_d = sum;
            }
        }
    }

    let mut rgba = vec![0u8; MAP_TEX_SIZE * MAP_TEX_SIZE * 4];
    let half = (MAP_TEX_SIZE as f32) * 0.5;

    for py in 0..MAP_TEX_SIZE {
        for px in 0..MAP_TEX_SIZE {
            // Bilinear sample across the 64x64 sector density grid
            let u = (px as f32 + 0.5) / (MAP_TEX_SIZE as f32);
            let v = 1.0 - (py as f32 + 0.5) / (MAP_TEX_SIZE as f32); // +Y up
            let fx = (u * (GRID_X as f32) - 0.5).clamp(0.0, (GRID_X - 1) as f32);
            let fy = (v * (GRID_Y as f32) - 0.5).clamp(0.0, (GRID_Y - 1) as f32);

            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(GRID_X - 1);
            let y1 = (y0 + 1).min(GRID_Y - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;

            let d00 = col_density[y0 * GRID_X + x0];
            let d10 = col_density[y0 * GRID_X + x1];
            let d01 = col_density[y1 * GRID_X + x0];
            let d11 = col_density[y1 * GRID_X + x1];
            let d = (d00 * (1.0 - tx) + d10 * tx) * (1.0 - ty)
                + (d01 * (1.0 - tx) + d11 * tx) * ty;

            // Gamma-boosted density for rich spiral-arm visibility
            let norm = (d / max_d).clamp(0.0, 1.0).powf(0.42);

            // Distance from center for subtle reticle rings and bulge warmth
            let dx = (px as f32 + 0.5) - half;
            let dy = (py as f32 + 0.5) - half;
            let r_norm = (dx * dx + dy * dy).sqrt() / half;

            // Deep cosmic navy -> indigo spiral arms -> warm amber-white core
            let core_warm = (1.0 - (r_norm / 0.25).clamp(0.0, 1.0)).powf(2.0);
            let mut r = 7.0 + norm * (38.0 + core_warm * 115.0);
            let mut g = 11.0 + norm * (56.0 + core_warm * 82.0);
            let mut b = 22.0 + norm * (108.0 + core_warm * 30.0);

            // Subtle polar grid rings at 25%, 50%, 75%, 95% disk radius
            let ring_dist = (r_norm - 0.30)
                .abs()
                .min((r_norm - 0.60).abs())
                .min((r_norm - 0.90).abs());
            if ring_dist < 0.0055 {
                r += 14.0;
                g += 22.0;
                b += 34.0;
            }
            // Faint crosshair axes
            if (dx.abs() < 0.6 || dy.abs() < 0.6) && r_norm < 0.95 {
                r += 8.0;
                g += 14.0;
                b += 22.0;
            }

            let idx = (py * MAP_TEX_SIZE + px) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }

    rgba
}

pub fn init_visual_textures(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    runner: Res<SimRunner>,
) {
    let galaxy_bg_rgba = bake_galaxy_background(&runner.sim.config().galaxy);
    let galaxy_map_handle = images.add(make_rgba_image(
        MAP_TEX_SIZE,
        MAP_TEX_SIZE,
        galaxy_bg_rgba.clone(),
    ));

    let chart_buf = vec![12u8; CHART_TEX_W * CHART_TEX_H * 4];
    let chart_handle = images.add(make_rgba_image(CHART_TEX_W, CHART_TEX_H, chart_buf));

    commands.insert_resource(VisualTextures {
        galaxy_bg_rgba,
        galaxy_map_handle,
        chart_handle,
    });
}

#[inline]
fn world_xy_to_map_px(x_ly: f32, y_ly: f32, disk_radius_ly: f32) -> (i32, i32) {
    let u = ((x_ly / disk_radius_ly) * 0.5 + 0.5).clamp(0.0, 0.999);
    let v = (0.5 - (y_ly / disk_radius_ly) * 0.5).clamp(0.0, 0.999);
    (
        (u * MAP_TEX_SIZE as f32) as i32,
        (v * MAP_TEX_SIZE as f32) as i32,
    )
}

#[inline]
fn blend_pixel(buf: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = ((y as usize) * w + (x as usize)) * 4;
    let inv = 1.0 - alpha;
    buf[idx] = (buf[idx] as f32 * inv + col[0] as f32 * alpha).clamp(0.0, 255.0) as u8;
    buf[idx + 1] = (buf[idx + 1] as f32 * inv + col[1] as f32 * alpha).clamp(0.0, 255.0) as u8;
    buf[idx + 2] = (buf[idx + 2] as f32 * inv + col[2] as f32 * alpha).clamp(0.0, 255.0) as u8;
    buf[idx + 3] = 255;
}

fn draw_filled_disc(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    radius: i32,
    col: [u8; 3],
    alpha: f32,
) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                blend_pixel(buf, w, h, cx + dx, cy + dy, col, alpha);
            }
        }
    }
}

fn draw_ring_alpha(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    radius: f32,
    thickness: f32,
    col: [u8; 3],
    alpha: f32,
) {
    let r_bound = (radius + thickness).ceil() as i32;
    for dy in -r_bound..=r_bound {
        for dx in -r_bound..=r_bound {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if (d - radius).abs() <= thickness * 0.5 {
                blend_pixel(buf, w, h, cx + dx, cy + dy, col, alpha);
            }
        }
    }
}

fn draw_ring(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    radius: f32,
    thickness: f32,
    col: [u8; 3],
) {
    draw_ring_alpha(buf, w, h, cx, cy, radius, thickness, col, 0.95);
}

fn draw_line(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: [u8; 3],
    alpha: f32,
) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        blend_pixel(buf, w, h, x, y, col, alpha);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn draw_dashed_line(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: [u8; 3],
    alpha: f32,
    step_counter: &mut usize,
) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        if (*step_counter % 7) < 4 {
            blend_pixel(buf, w, h, x, y, col, alpha);
        }
        *step_counter = step_counter.wrapping_add(1);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn update_galaxy_map_texture(
    mut runner: ResMut<SimRunner>,
    textures: Option<Res<VisualTextures>>,
    mut images: ResMut<Assets<Image>>,
) {
    if !runner.dirty_map {
        return;
    }
    let Some(textures) = textures else {
        return;
    };
    let Some(mut img) = images.get_mut(&textures.galaxy_map_handle) else {
        return;
    };

    let Some(buf) = img.data.as_mut() else {
        return;
    };
    buf.copy_from_slice(&textures.galaxy_bg_rgba);

    let disk_r = runner.sim.config().galaxy.disk_radius_ly.max(1.0);
    let view_tick = runner.view_tick;
    let seed = runner.sim.seed();
    let galaxy_cfg = &runner.sim.config().galaxy;
    let stars = runner.sim.stars();

    // Optional Panspermia wavefronts & seeding lineage network (scrubbable at view_tick!)
    if runner.show_panspermia_overlay {
        let px_per_ly = (MAP_TEX_SIZE as f32) / (2.0 * disk_r);

        // 1. Expanding sub-light donor wavefront rings
        let wavefronts = runner.sim.active_donor_wavefronts(view_tick);
        let wf_stride = (wavefronts.len() / 80).max(1);
        for wf in wavefronts.iter().step_by(wf_stride) {
            let (wx, wy) = world_xy_to_map_px(wf.position_ly[0], wf.position_ly[1], disk_r);
            let r_px = (wf.reach_ly * px_per_ly).clamp(2.5, (MAP_TEX_SIZE as f32) * 0.45);
            draw_ring_alpha(
                buf,
                MAP_TEX_SIZE,
                MAP_TEX_SIZE,
                wx,
                wy,
                r_px,
                1.1,
                [251, 191, 36],
                0.22,
            );
        }

        // 2. Scrubbable panspermia seeding links (donor -> target)
        let links = runner.sim.panspermia_links_up_to(view_tick);
        let link_stride = (links.len() / 1_000).max(1);
        for link in links.iter().step_by(link_stride) {
            let Some(d_rec) = stars.get(link.donor_index as usize) else {
                continue;
            };
            let Some(t_rec) = stars.get(link.target_index as usize) else {
                continue;
            };
            let d_pos = derive_star_position_by_id(seed, d_rec.star_id, galaxy_cfg);
            let t_pos = derive_star_position_by_id(seed, t_rec.star_id, galaxy_cfg);
            let (x0, y0) = world_xy_to_map_px(d_pos[0], d_pos[1], disk_r);
            let (x1, y1) = world_xy_to_map_px(t_pos[0], t_pos[1], disk_r);
            let age = view_tick.saturating_sub(link.tick);
            let alpha = if age <= 15 { 0.42 } else { 0.16 };
            draw_line(
                buf,
                MAP_TEX_SIZE,
                MAP_TEX_SIZE,
                x0,
                y0,
                x1,
                y1,
                [236, 92, 178],
                alpha,
            );
        }
    }

    // Draw filtered living star markers (layer order: NoLife -> Life -> Spacefaring)
    for m in &runner.map_markers {
        let (px, py) = world_xy_to_map_px(m.position_ly[0], m.position_ly[1], disk_r);
        if m.is_spacefaring_at_tick {
            draw_filled_disc(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, px, py, 2, [251, 191, 36], 0.95);
        } else {
            match m.origin_at_tick {
                OriginType::Abiogenesis => {
                    draw_filled_disc(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, px, py, 1, [52, 211, 153], 0.92);
                }
                OriginType::Panspermia => {
                    draw_filled_disc(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, px, py, 1, [244, 114, 182], 0.92);
                }
                OriginType::None => {
                    blend_pixel(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, px, py, [175, 205, 240], 0.55);
                }
            }
        }
    }

    // Draw recent core-collapse supernova flashes (last 5 ticks) as crisp white-orange starbursts
    let recent_sn = runner.sim.recent_supernovae_at(view_tick, 5);
    let sn_stride = (recent_sn.len() / 60).max(1);
    for sn in recent_sn.iter().step_by(sn_stride) {
        if let Some(rec) = stars.get(sn.star_index as usize) {
            let pos = derive_star_position_by_id(seed, rec.star_id, galaxy_cfg);
            let (fx, fy) = world_xy_to_map_px(pos[0], pos[1], disk_r);
            let age = view_tick.saturating_sub(sn.tick) as f32;
            let fade = (1.0 - age / 6.0).clamp(0.25, 1.0);
            draw_filled_disc(
                buf,
                MAP_TEX_SIZE,
                MAP_TEX_SIZE,
                fx,
                fy,
                2,
                [255, 160, 72],
                0.55 * fade,
            );
            let arm = if age <= 1.0 { 4 } else { 3 };
            for d in -arm..=arm {
                blend_pixel(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, fx + d, fy, [255, 244, 214], 0.85 * fade);
                blend_pixel(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, fx, fy + d, [255, 244, 214], 0.85 * fade);
            }
        }
    }

    // Highlight currently selected star + trace its panspermia ancestor chain / seeded children
    if let Some(sel_idx) = runner.selected_star_index {
        if runner.show_panspermia_overlay {
            // Ancestor chain backward to original abiogenesis spark
            let chain = runner.sim.lineage_chain(sel_idx as usize, view_tick);
            for link in &chain {
                if let (Some(d_rec), Some(t_rec)) = (
                    stars.get(link.donor_index as usize),
                    stars.get(link.target_index as usize),
                ) {
                    let d_pos = derive_star_position_by_id(seed, d_rec.star_id, galaxy_cfg);
                    let t_pos = derive_star_position_by_id(seed, t_rec.star_id, galaxy_cfg);
                    let (x0, y0) = world_xy_to_map_px(d_pos[0], d_pos[1], disk_r);
                    let (x1, y1) = world_xy_to_map_px(t_pos[0], t_pos[1], disk_r);
                    draw_line(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, x0, y0, x1, y1, [56, 232, 255], 0.92);
                    draw_filled_disc(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, x0, y0, 2, [251, 191, 36], 0.95);
                }
            }
            if let Some(root_link) = chain.last() {
                if let Some(root_rec) = stars.get(root_link.donor_index as usize) {
                    let r_pos = derive_star_position_by_id(seed, root_rec.star_id, galaxy_cfg);
                    let (rx, ry) = world_xy_to_map_px(r_pos[0], r_pos[1], disk_r);
                    draw_ring(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, rx, ry, 5.0, 1.5, [52, 211, 153]);
                }
            }

            // Outgoing seeded worlds if the selected star is itself a donor
            let links = runner.sim.panspermia_links_up_to(view_tick);
            if let Some(sel_rec) = stars.get(sel_idx as usize) {
                let s_pos = derive_star_position_by_id(seed, sel_rec.star_id, galaxy_cfg);
                let (sx, sy) = world_xy_to_map_px(s_pos[0], s_pos[1], disk_r);
                for link in links.iter().filter(|l| l.donor_index == sel_idx).take(60) {
                    if let Some(t_rec) = stars.get(link.target_index as usize) {
                        let t_pos = derive_star_position_by_id(seed, t_rec.star_id, galaxy_cfg);
                        let (tx, ty) = world_xy_to_map_px(t_pos[0], t_pos[1], disk_r);
                        draw_line(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, sx, sy, tx, ty, [251, 191, 36], 0.78);
                    }
                }
            }
        }

        if let Some(rec) = stars.get(sel_idx as usize) {
            let pos = derive_star_position_by_id(seed, rec.star_id, galaxy_cfg);
            let (sx, sy) = world_xy_to_map_px(pos[0], pos[1], disk_r);
            draw_ring(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, sx, sy, 7.0, 1.8, [56, 232, 255]);
            draw_filled_disc(buf, MAP_TEX_SIZE, MAP_TEX_SIZE, sx, sy, 2, [255, 255, 255], 1.0);
        }
    }

    runner.dirty_map = false;
}

fn update_chart_texture(
    mut runner: ResMut<SimRunner>,
    textures: Option<Res<VisualTextures>>,
    mut images: ResMut<Assets<Image>>,
) {
    if !runner.dirty_chart {
        return;
    }
    let Some(textures) = textures else {
        return;
    };
    let Some(mut img) = images.get_mut(&textures.chart_handle) else {
        return;
    };
    let Some(buf) = img.data.as_mut() else {
        return;
    };

    // Dark chart background (#0B101D)
    for px in buf.chunks_exact_mut(4) {
        px[0] = 11;
        px[1] = 16;
        px[2] = 29;
        px[3] = 255;
    }

    let pad_l = CHART_PAD_L;
    let pad_r = CHART_PAD_R;
    let pad_t = CHART_PAD_T;
    let pad_b = CHART_PAD_B;
    let plot_w = CHART_TEX_W - pad_l - pad_r;
    let plot_h = CHART_TEX_H - pad_t - pad_b;

    // The baseline; the gridlines at the y-axis ticks are drawn once the run's ceiling is known.
    for x in pad_l..(CHART_TEX_W - pad_r) {
        blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, x as i32, (pad_t + plot_h) as i32, [34, 46, 70], 0.85);
    }

    let history = runner.sim.history();
    let mode = runner.chart_mode;
    if history.len() >= 2 {
        let max_val = chart_max_for_runner(&runner);
        let [col0, col1, col2] = chart_colors(mode);

        let n = history.len();
        let x_for = |i: usize| -> i32 {
            let t = (i as f32) / ((n - 1) as f32);
            (pad_l as f32 + t * (plot_w as f32)).round() as i32
        };

        // Billion-year marks: a faint line up the plot and a bright tick on the baseline at every whole Gyr
        // (history[i] is tick i, so a Gyr is `1000 / tick_myr` ticks along).
        let ticks_per_gyr = 1000.0 / runner.sim.config().tick_myr.max(1e-3);
        let max_gyr = (n - 1) as f32 / ticks_per_gyr;
        for g in gyr_marks(max_gyr) {
            let i = ((g as f32) * ticks_per_gyr).round() as usize;
            if i >= n {
                continue;
            }
            let gx = x_for(i);
            for y in pad_t..(CHART_TEX_H - pad_b) {
                blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, gx, y as i32, [34, 46, 70], 0.55);
            }
            for y in (CHART_TEX_H - pad_b - 5)..(CHART_TEX_H - pad_b + 3).min(CHART_TEX_H) {
                blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, gx, y as i32, [148, 163, 184], 0.95);
            }
        }
        let y_for = |val: u64| -> i32 {
            let norm = (val as f32 / max_val).clamp(0.0, 1.0);
            (pad_t as f32 + (1.0 - norm) * (plot_h as f32)).round() as i32
        };

        // Gridlines at the y-axis ticks (the labels beside them are updated in `update_gyr_labels`).
        for v in nice_ticks(max_val).into_iter().skip(1) {
            let gy = y_for(v);
            for x in pad_l..(CHART_TEX_W - pad_r) {
                blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, x as i32, gy, [34, 46, 70], 0.85);
            }
        }

        // Soft shaded fills under the first two primary series
        for px in pad_l..(CHART_TEX_W - pad_r) {
            let t = ((px - pad_l) as f32) / (plot_w.max(1) as f32);
            let idx = ((t * (n - 1) as f32).round() as usize).min(n - 1);
            let [v0, v1, _] = chart_series(&history[idx], mode);
            let base_y = (pad_t + plot_h) as i32;

            let y0 = y_for(v0);
            for y in y0..base_y {
                blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, px as i32, y, col0, 0.13);
            }
            let y1 = y_for(v1);
            for y in y1..base_y {
                blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, px as i32, y, col1, 0.13);
            }
        }

        // Optional pinned A/B baseline rendered as crisp dashed ghost curves behind live curves
        if let Some(base) = &runner.pinned_baseline {
            if base.history.len() >= 2 {
                let bn = base.history.len();
                let mut dash0 = 0usize;
                let mut dash1 = 0usize;
                let mut dash2 = 0usize;
                for i in 1..bn.min(n) {
                    let x0 = x_for(i - 1);
                    let x1 = x_for(i);
                    let [ba0, bb0, bc0] = chart_series(&base.history[i - 1], mode);
                    let [ba1, bb1, bc1] = chart_series(&base.history[i], mode);
                    draw_dashed_line(buf, CHART_TEX_W, CHART_TEX_H, x0, y_for(bc0), x1, y_for(bc1), col2, 0.45, &mut dash2);
                    draw_dashed_line(buf, CHART_TEX_W, CHART_TEX_H, x0, y_for(ba0), x1, y_for(ba1), col0, 0.58, &mut dash0);
                    draw_dashed_line(buf, CHART_TEX_W, CHART_TEX_H, x0, y_for(bb0), x1, y_for(bb1), col1, 0.58, &mut dash1);
                }
            }
        }

        // Crisp polylines for all three series
        for i in 1..n {
            let x0 = x_for(i - 1);
            let x1 = x_for(i);
            let [a0, b0, c0] = chart_series(&history[i - 1], mode);
            let [a1, b1, c1] = chart_series(&history[i], mode);

            // Series 2
            let yc0 = y_for(c0);
            let yc1 = y_for(c1);
            draw_line(buf, CHART_TEX_W, CHART_TEX_H, x0, yc0, x1, yc1, col2, 0.95);

            // Series 0
            let ya0 = y_for(a0);
            let ya1 = y_for(a1);
            draw_line(buf, CHART_TEX_W, CHART_TEX_H, x0, ya0, x1, ya1, col0, 1.0);
            draw_line(buf, CHART_TEX_W, CHART_TEX_H, x0, ya0 - 1, x1, ya1 - 1, col0, 0.7);

            // Series 1
            let yb0 = y_for(b0);
            let yb1 = y_for(b1);
            draw_line(buf, CHART_TEX_W, CHART_TEX_H, x0, yb0, x1, yb1, col1, 1.0);
            draw_line(buf, CHART_TEX_W, CHART_TEX_H, x0, yb0 - 1, x1, yb1 - 1, col1, 0.7);
        }

        // Vertical glowing cyan scrub cursor line at runner.view_tick
        let scrub_i = (runner.view_tick as usize).min(n - 1);
        let sx = x_for(scrub_i);
        for y in pad_t..(CHART_TEX_H - pad_b) {
            blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, sx, y as i32, [56, 232, 255], 0.95);
            blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, sx - 1, y as i32, [56, 232, 255], 0.30);
            blend_pixel(buf, CHART_TEX_W, CHART_TEX_H, sx + 1, y as i32, [56, 232, 255], 0.30);
        }
    }

    runner.dirty_chart = false;
}

#[cfg(test)]
mod axis_tests {
    use super::*;

    #[test]
    fn y_ticks_are_round_and_adapt_to_the_ceiling() {
        assert_eq!(nice_ticks(40.0), vec![0, 10, 20, 30, 40]);
        assert_eq!(nice_ticks(9000.0), vec![0, 2000, 4000, 6000, 8000]);
        assert_eq!(nice_ticks(1.0), vec![0, 1]);
        assert_eq!(nice_ticks(137.0), vec![0, 50, 100]);
        for max in [1.0f32, 3.0, 17.0, 250.0, 4_321.0, 88_000.0, 3_000_000.0] {
            let t = nice_ticks(max);
            assert!(t.len() >= 2 && t.len() <= 10, "{max}: {t:?}");
            assert!(*t.last().unwrap() as f32 <= max);
        }
    }

    #[test]
    fn labels_abbreviate_thousands_and_millions() {
        assert_eq!(tick_label(0), "0");
        assert_eq!(tick_label(750), "750");
        assert_eq!(tick_label(2000), "2k");
        assert_eq!(tick_label(2500), "2.5k");
        assert_eq!(tick_label(1_500_000), "1.5M");
    }

    #[test]
    fn gyr_marks_thin_out_on_long_runs() {
        assert_eq!(gyr_marks(4.2), vec![0, 1, 2, 3, 4]);
        assert_eq!(gyr_marks(20.0).len(), 11);
        assert!(gyr_marks(100.0).len() <= 11);
        assert_eq!(gyr_marks(0.4), vec![0]);
    }
}
