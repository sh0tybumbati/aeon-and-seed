//! Native Bevy 0.20 UI for Aeon & Seed:
//! - Top simulation control, preset bar, and live Drake/Panspermia Tuning toggle
//! - Left panel: clickable galactic map, intuitive star-system filters (presets + solo-first
//!   spectral pills + segmented biosphere/solvent/planets/metallicity/region controls),
//!   plain-English active filter summary, and color-coded glossary list
//! - Center viewport overlay: Representative / True-Scale mode toggle, quick-focus bar,
//!   distance readout, and toggleable Live Parameter Tuning drawer
//! - Right panel: DetailedSystem star/composition/HZ/planet telemetry inspector
//! - Bottom dock: draggable timeline scrubber + epoch telemetry + Abiogenesis-vs.-Panspermia chart

use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use sim_core::{
    GlossarySort, LifecycleStage, MoonClass, OriginType, PlanetClass, SolventFlags, SpectralClass,
};

use crate::state::{
    BiosphereMode, ChartMode, FilterPreset, FocusTarget, GLOSSARY_PAGE_SIZE, LabTab,
    MetallicityFilter, PlanetCountFilter, PlaybackSpeed, RegionChoice, SimPreset, SimRunner,
    ViewMode, ViewportMode,
};
use crate::system_view::{MAX_3D_LABELS, ProjectedBodyLabels, project_3d_labels};
use crate::textures::{
    CHART_PAD_B, CHART_PAD_L, CHART_PAD_R, CHART_PAD_T, CHART_TEX_H, CHART_TEX_W, VisualTextures,
    chart_colors, chart_max_for_runner, gyr_marks, init_visual_textures, nice_ticks, tick_label,
};

pub const TOP_BAR_HEIGHT: f32 = 46.0;
pub const LEFT_PANEL_WIDTH: f32 = 342.0;
pub const RIGHT_PANEL_WIDTH: f32 = 332.0;
pub const BOTTOM_DOCK_HEIGHT: f32 = 152.0;

const MAX_PLANET_SLOTS: usize = 12;

// Dark-space observatory palette
const COL_PANEL_BG: Color = Color::srgba(0.045, 0.062, 0.105, 0.96);
const COL_CARD_BG: Color = Color::srgba(0.072, 0.098, 0.160, 0.96);
const COL_BORDER: Color = Color::srgba(0.16, 0.23, 0.36, 0.95);
const COL_BTN: Color = Color::srgba(0.10, 0.145, 0.235, 1.0);
const COL_BTN_HOVER: Color = Color::srgba(0.18, 0.27, 0.42, 1.0);
const COL_BTN_ACTIVE: Color = Color::srgba(0.11, 0.40, 0.54, 1.0);
const COL_BTN_EMERALD: Color = Color::srgba(0.09, 0.42, 0.32, 1.0);
const COL_BTN_MAGENTA: Color = Color::srgba(0.46, 0.14, 0.34, 1.0);
const COL_BTN_AMBER: Color = Color::srgba(0.48, 0.31, 0.08, 1.0);
const COL_BTN_VIOLET: Color = Color::srgba(0.32, 0.18, 0.48, 1.0);
const COL_BTN_RED: Color = Color::srgba(0.48, 0.15, 0.15, 1.0);
const COL_TEXT: Color = Color::srgb(0.90, 0.94, 0.99);
const COL_TEXT_DIM: Color = Color::srgb(0.58, 0.67, 0.80);
const COL_CYAN: Color = Color::srgb(0.22, 0.89, 0.98);
const COL_EMERALD: Color = Color::srgb(0.20, 0.83, 0.60);
const COL_MAGENTA: Color = Color::srgb(0.96, 0.45, 0.71);
const COL_GOLD: Color = Color::srgb(0.98, 0.75, 0.15);
const COL_RED: Color = Color::srgb(0.98, 0.46, 0.36);

#[derive(Component, Clone, Copy)]
pub enum UiAction {
    // Simulation controls
    SetPreset(SimPreset),
    NewSeed,
    TogglePlay,
    ToggleFast,
    StepTicks(u16),
    SnapLive,
    ToggleTuningDrawer,
    ExportCsv,
    SaveSnapshot,
    LoadSnapshot,
    SetChartMode(ChartMode),
    TogglePinBaseline,

    // Intuitive star-system filters
    ApplyFilterPreset(FilterPreset),
    AllSpectral,
    ClickSpectral(SpectralClass),
    SetBiosphere(BiosphereMode),
    ToggleSolvent(SolventFlags),
    ToggleSolventMatchAll,
    SetPlanetFilter(PlanetCountFilter),
    SetMetallicityFilter(MetallicityFilter),
    SetRegion(RegionChoice),
    SetGlossarySort(GlossarySort),
    ResetFilters,
    GlossaryPrev,
    GlossaryNext,
    SelectGlossaryRow(usize),

    // System & Galaxy 3D viewport controls
    SetViewportMode(ViewportMode),
    SetViewMode(ViewMode),
    ToggleOrbitMotion,
    Toggle3dLabels,
    FocusBody(FocusTarget),
    TogglePanspermiaOverlay,
    JumpToDonor,

    // Lab drawer tabs & Live 7-Factor Drake Equation / Panspermia tuning
    SetLabTab(LabTab),
    ScaleSfrPeak(f32),
    AdjustFp(f32),
    AdjustNeScale(f32),
    StepFl(i8),
    AdjustFi(f32),
    AdjustFc(f32),
    StepLongevity(i8),
    TogglePanspermiaEnabled,
    AdjustPanspermiaReach(f32),
    ScalePanspermiaSpeed(f32),
    ToggleOverwritePrimitive,

    // Lab Tab 2: Solvents & Galactic Hazards tuning
    AdjustWaterMin(f32),
    AdjustWaterMax(f32),
    AdjustMethaneMin(f32),
    AdjustMethaneMax(f32),
    AdjustSubsurfHeat(f32),
    AdjustFlareStrip(f32),
    ScaleSnSteril(f32),
    AdjustBulgeHazard(f32),
    ToggleRecolonization,

    RerunFromTickZero,
}

/// One billion-year label under the chart's x axis; `0` is the `index`th mark. Placed and filled by `update_gyr_labels`.
#[derive(Component)]
struct GyrLabel(usize);

/// One y-axis label inside the chart's left edge, the `0`th tick value; placed by `update_gyr_labels`.
#[derive(Component)]
struct YLabel(usize);

/// Floating 2D projected label positioned over a 3D celestial body inside the center viewport.
#[derive(Component)]
struct Body3dLabel(usize);

/// The most y ticks shown (the ceiling over a quarter-step gives 5 to 9).
const Y_LABELS: usize = 10;

/// The most marks the axis shows (a 60 Gyr run at 5 Gyr steps is 13).
const GYR_LABELS: usize = 16;

/// Unified identifier for every dynamically updated text label in the observatory UI.
#[derive(Component, Clone, Copy)]
enum UiTextSlot {
    TopStatus,
    PlayBtn,
    FastBtn,
    MapCount,
    SolventModeBtn,
    ActiveFilterSummary,
    GlossaryHeader,
    GlossaryRow(usize),
    ScrubberTelemetry,
    PinAbBtn,
    ChartLegend(usize),
    ChartScale,
    DistanceReadout,
    InspectorStarHeader,
    InspectorDonorBtn,
    InspectorStarDetails,
    InspectorPlanet(usize),
    // Live 7-Factor Drake & Panspermia tuning value labels (Tab 1)
    TuneDrakeSummary,
    TuneSfrVal,
    TuneFpVal,
    TuneNeVal,
    TuneFlVal,
    TuneFiVal,
    TuneFcVal,
    TuneLongevityVal,
    TunePanspToggle,
    TuneReachVal,
    TuneSpeedVal,
    TuneOverwriteToggle,
    // Solvent & Galactic Hazard tuning value labels (Tab 2)
    TuneWaterMinVal,
    TuneWaterMaxVal,
    TuneMethaneMinVal,
    TuneMethaneMaxVal,
    TuneSubsurfHeatVal,
    TuneFlareStripVal,
    TuneSnSterilVal,
    TuneBulgeHazardVal,
    TuneRecolonizeToggle,
}

/// Unified identifier for dynamically shown/hidden or resized panel nodes (avoids Bevy query conflicts).
#[derive(Component, Clone, Copy)]
enum UiPanelNode {
    ScrubberFill,
    TuningDrawer,
    LabDrakeSection,
    LabSolventSection,
    SystemFocusRow,
    DonorJumpBtn,
}

#[derive(Component)]
struct GlossaryRowSlot(usize);
#[derive(Component)]
struct ScrubberTrack;
#[derive(Component)]
struct GalacticMapInteractive;
#[derive(Component)]
struct FocusPlanetBtn(usize);
#[derive(Component)]
struct InspectorPlanetSlot(usize);
#[derive(Component)]
pub struct UiBlocksOrbit;

#[derive(Resource, Default)]
struct ScrubDragState {
    dragging: bool,
}

pub struct ObservatoryUiPlugin;

impl Plugin for ObservatoryUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ScrubDragState>()
            .add_systems(Startup, setup_ui.after(init_visual_textures))
            .add_systems(
                Update,
                (
                    handle_ui_buttons,
                    handle_scrubber_drag,
                    handle_galaxy_map_click,
                    sync_ui_widgets,
                )
                    .chain(),
            )
            .add_systems(Update, update_gyr_labels)
            .add_systems(Update, sync_3d_body_labels.after(project_3d_labels));
    }
}

#[inline]
fn font(px: f32) -> TextFont {
    TextFont {
        font_size: FontSize::Px(px),
        ..default()
    }
}

fn spectral_tint(cls: SpectralClass) -> Color {
    match cls {
        SpectralClass::O => Color::srgb(0.58, 0.74, 1.0),
        SpectralClass::B => Color::srgb(0.70, 0.82, 1.0),
        SpectralClass::A => Color::srgb(0.90, 0.94, 1.0),
        SpectralClass::F => Color::srgb(1.0, 0.96, 0.84),
        SpectralClass::G => Color::srgb(1.0, 0.88, 0.56),
        SpectralClass::K => Color::srgb(1.0, 0.72, 0.42),
        SpectralClass::M => Color::srgb(1.0, 0.48, 0.36),
    }
}

fn planet_bucket_label(bucket: u8) -> &'static str {
    match bucket {
        0 => "0pl",
        1 => "1pl",
        2 => "2-3pl",
        3 => "4-5pl",
        4 => "6-7pl",
        5 => "8-9pl",
        6 => "10-12pl",
        _ => "13+pl",
    }
}

fn btn_node(pad_x: f32, pad_y: f32) -> Node {
    Node {
        padding: UiRect::axes(Val::Px(pad_x), Val::Px(pad_y)),
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        border: UiRect::all(Val::Px(1.0)),
        border_radius: BorderRadius::all(Val::Px(4.0)),
        ..default()
    }
}

fn spawn_btn(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    font_size: f32,
    action: UiAction,
    pad_x: f32,
    pad_y: f32,
    text_slot: Option<UiTextSlot>,
) {
    spawn_btn_tinted(parent, label, font_size, COL_TEXT, action, pad_x, pad_y, text_slot);
}

#[allow(clippy::too_many_arguments)]
fn spawn_btn_tinted(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    font_size: f32,
    text_color: Color,
    action: UiAction,
    pad_x: f32,
    pad_y: f32,
    text_slot: Option<UiTextSlot>,
) {
    parent
        .spawn((
            action,
            Hovered::default(),
            btn_node(pad_x, pad_y),
            BackgroundColor(COL_BTN),
            BorderColor::all(COL_BORDER),
        ))
        .with_children(|b| {
            let mut cmd = b.spawn((Text::new(label), font(font_size), TextColor(text_color)));
            if let Some(slot) = text_slot {
                cmd.insert(slot);
            }
        });
}

fn spawn_filter_row(
    parent: &mut ChildSpawnerCommands,
    title: &str,
    content: impl FnOnce(&mut ChildSpawnerCommands),
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: Val::Px(3.0),
            row_gap: Val::Px(2.0),
            flex_wrap: FlexWrap::Wrap,
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Text::new(title),
                font(10.0),
                TextColor(COL_TEXT_DIM),
                Node {
                    width: Val::Px(46.0),
                    ..default()
                },
            ));
            content(row);
        });
}

fn spawn_tuning_stepper(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    val_slot: UiTextSlot,
    dec_action: UiAction,
    inc_action: UiAction,
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((Text::new(label), font(11.0), TextColor(COL_TEXT_DIM)));
            row.spawn(Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(5.0),
                ..default()
            })
            .with_children(|ctrl| {
                spawn_btn(ctrl, "-", 11.5, dec_action, 6.0, 2.0, None);
                ctrl.spawn((
                    val_slot,
                    Text::new("--"),
                    font(11.0),
                    TextColor(COL_CYAN),
                    Node {
                        min_width: Val::Px(74.0),
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                ));
                spawn_btn(ctrl, "+", 11.5, inc_action, 6.0, 2.0, None);
            });
        });
}

fn setup_ui(mut commands: Commands, textures: Res<VisualTextures>) {
    // Dedicated full-screen UI camera (renders above the viewport-clipped 3D system camera)
    commands.spawn((
        Camera2d,
        IsDefaultUiCamera,
        Camera {
            order: 1,
            clear_color: ClearColorConfig::None,
            ..default()
        },
    ));

    // Root full-screen vertical flex container (center slot stays transparent for Camera3d)
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            justify_content: JustifyContent::SpaceBetween,
            ..default()
        })
        .with_children(|root| {
            // ==================== 1. TOP CONTROL BAR ====================
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(TOP_BAR_HEIGHT),
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    column_gap: Val::Px(8.0),
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(COL_PANEL_BG),
                BorderColor::all(COL_BORDER),
            ))
            .with_children(|top| {
                // Brand + Presets + Live Tuning drawer toggle + Export/Save/Load
                top.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.5),
                    ..default()
                })
                .with_children(|left| {
                    left.spawn((Text::new("AEON & SEED"), font(15.0), TextColor(COL_CYAN)));
                    spawn_btn(left, "Balanced", 10.5, UiAction::SetPreset(SimPreset::Balanced), 5.5, 3.5, None);
                    spawn_btn(left, "Abio-Dom", 10.5, UiAction::SetPreset(SimPreset::AbiogenesisDominant), 5.5, 3.5, None);
                    spawn_btn(left, "Pansp-Dom", 10.5, UiAction::SetPreset(SimPreset::PanspermiaDominant), 5.5, 3.5, None);
                    spawn_btn(left, "Seed", 10.5, UiAction::NewSeed, 5.5, 3.5, None);
                    spawn_btn(left, "Tune", 10.5, UiAction::ToggleTuningDrawer, 6.5, 3.5, None);
                    spawn_btn(left, "CSV", 10.5, UiAction::ExportCsv, 5.5, 3.5, None);
                    spawn_btn(left, "Save", 10.5, UiAction::SaveSnapshot, 5.5, 3.5, None);
                    spawn_btn(left, "Load", 10.5, UiAction::LoadSnapshot, 5.5, 3.5, None);
                });

                // Epoch stepping controls
                top.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(5.0),
                    ..default()
                })
                .with_children(|mid| {
                    spawn_btn(mid, "Play", 11.5, UiAction::TogglePlay, 8.5, 3.5, Some(UiTextSlot::PlayBtn));
                    spawn_btn(mid, "1x", 11.5, UiAction::ToggleFast, 7.5, 3.5, Some(UiTextSlot::FastBtn));
                    spawn_btn(mid, "+1", 11.5, UiAction::StepTicks(1), 6.5, 3.5, None);
                    spawn_btn(mid, "+10", 11.5, UiAction::StepTicks(10), 6.5, 3.5, None);
                    spawn_btn(mid, "+50", 11.5, UiAction::StepTicks(50), 6.5, 3.5, None);
                });

                // Live telemetry summary
                top.spawn((
                    UiTextSlot::TopStatus,
                    Text::new("Tick 0 | 0.00 Gyr"),
                    font(11.5),
                    TextColor(COL_TEXT),
                ));
            });

            // ==================== 2. MIDDLE ROW (LEFT | CENTER 3D | RIGHT) ====================
            root.spawn(Node {
                width: Val::Percent(100.0),
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            })
            .with_children(|mid| {
                // ---------- LEFT PANEL: GALACTIC MAP + INTUITIVE FILTERS + GLOSSARY ----------
                mid.spawn((
                    Node {
                        width: Val::Px(LEFT_PANEL_WIDTH),
                        height: Val::Percent(100.0),
                        padding: UiRect::all(Val::Px(8.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(5.0),
                        border: UiRect::right(Val::Px(1.0)),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    BackgroundColor(COL_PANEL_BG),
                    BorderColor::all(COL_BORDER),
                ))
                .with_children(|left| {
                    // Galactic map header + Waves overlay toggle
                    left.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|hdr| {
                        hdr.spawn(Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(6.0),
                            ..default()
                        })
                        .with_children(|l| {
                            l.spawn((Text::new("GALACTIC MAP"), font(11.0), TextColor(COL_CYAN)));
                            spawn_btn_tinted(
                                l,
                                "Waves",
                                9.5,
                                COL_MAGENTA,
                                UiAction::TogglePanspermiaOverlay,
                                5.0,
                                1.5,
                                None,
                            );
                        });
                        hdr.spawn((
                            UiTextSlot::MapCount,
                            Text::new("0 matches"),
                            font(10.0),
                            TextColor(COL_TEXT_DIM),
                        ));
                    });

                    // Centered clickable square galactic map
                    left.spawn(Node {
                        width: Val::Percent(100.0),
                        justify_content: JustifyContent::Center,
                        ..default()
                    })
                    .with_children(|wrap| {
                        wrap.spawn((
                            GalacticMapInteractive,
                            RelativeCursorPosition::default(),
                            ImageNode::new(textures.galaxy_map_handle.clone()),
                            Node {
                                width: Val::Px(176.0),
                                height: Val::Px(176.0),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(4.0)),
                                ..default()
                            },
                            BorderColor::all(COL_BORDER),
                        ));
                    });

                    // 1-Click Quick Discovery Presets
                    left.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            padding: UiRect::all(Val::Px(5.0)),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(4.0),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(5.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.06, 0.085, 0.14, 0.92)),
                        BorderColor::all(COL_BORDER),
                    ))
                    .with_children(|fbox| {
                        // Quick Find row
                        fbox.spawn(Node {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Row,
                            flex_wrap: FlexWrap::Wrap,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(3.0),
                            row_gap: Val::Px(3.0),
                            ..default()
                        })
                        .with_children(|qrow| {
                            qrow.spawn((Text::new("Quick:"), font(10.0), TextColor(COL_CYAN)));
                            spawn_btn(qrow, "All", 9.8, UiAction::ApplyFilterPreset(FilterPreset::AllLiving), 5.0, 2.0, None);
                            spawn_btn_tinted(qrow, "Earth-Like", 9.8, COL_CYAN, UiAction::ApplyFilterPreset(FilterPreset::EarthLike), 5.0, 2.0, None);
                            spawn_btn_tinted(qrow, "Abio", 9.8, COL_EMERALD, UiAction::ApplyFilterPreset(FilterPreset::Abiogenesis), 5.0, 2.0, None);
                            spawn_btn_tinted(qrow, "Pansp", 9.8, COL_MAGENTA, UiAction::ApplyFilterPreset(FilterPreset::Panspermia), 5.0, 2.0, None);
                            spawn_btn_tinted(qrow, "Spacefaring", 9.8, COL_GOLD, UiAction::ApplyFilterPreset(FilterPreset::Spacefaring), 5.0, 2.0, None);
                        });

                        // Row 1: Star Spectral Class (solo-first smart click!)
                        spawn_filter_row(fbox, "Star:", |row| {
                            spawn_btn(row, "All", 9.8, UiAction::AllSpectral, 4.5, 2.0, None);
                            for cls in SpectralClass::ALL {
                                let label = cls.letter().to_string();
                                spawn_btn_tinted(
                                    row,
                                    &label,
                                    10.0,
                                    spectral_tint(cls),
                                    UiAction::ClickSpectral(cls),
                                    5.2,
                                    2.0,
                                    None,
                                );
                            }
                        });

                        // Row 2: Biosphere (segmented — every option visible!)
                        spawn_filter_row(fbox, "Life:", |row| {
                            spawn_btn(row, "Any", 9.6, UiAction::SetBiosphere(BiosphereMode::Any), 4.0, 2.0, None);
                            spawn_btn(row, "None", 9.6, UiAction::SetBiosphere(BiosphereMode::Lifeless), 4.0, 2.0, None);
                            spawn_btn(row, "Life", 9.6, UiAction::SetBiosphere(BiosphereMode::AnyLife), 4.0, 2.0, None);
                            spawn_btn_tinted(row, "Abio", 9.6, COL_EMERALD, UiAction::SetBiosphere(BiosphereMode::Abiogenesis), 4.0, 2.0, None);
                            spawn_btn_tinted(row, "Pansp", 9.6, COL_MAGENTA, UiAction::SetBiosphere(BiosphereMode::Panspermia), 4.0, 2.0, None);
                            spawn_btn_tinted(row, "SF", 9.6, COL_GOLD, UiAction::SetBiosphere(BiosphereMode::Spacefaring), 4.0, 2.0, None);
                            spawn_btn_tinted(row, "Steril", 9.6, COL_RED, UiAction::SetBiosphere(BiosphereMode::Sterilized), 4.0, 2.0, None);
                        });

                        // Row 3: Solvents + Any/All match mode
                        spawn_filter_row(fbox, "Solvent:", |row| {
                            spawn_btn(row, "Water", 9.8, UiAction::ToggleSolvent(SolventFlags::WATER), 5.5, 2.0, None);
                            spawn_btn(row, "Methane", 9.8, UiAction::ToggleSolvent(SolventFlags::METHANE), 5.5, 2.0, None);
                            spawn_btn(row, "Brine", 9.8, UiAction::ToggleSolvent(SolventFlags::SUBSURFACE), 5.5, 2.0, None);
                            spawn_btn(row, "Any", 9.5, UiAction::ToggleSolventMatchAll, 4.5, 2.0, Some(UiTextSlot::SolventModeBtn));
                        });

                        // Row 4: Planets count
                        spawn_filter_row(fbox, "Planets:", |row| {
                            spawn_btn(row, "Any", 9.8, UiAction::SetPlanetFilter(PlanetCountFilter::Any), 5.5, 2.0, None);
                            spawn_btn(row, "1+", 9.8, UiAction::SetPlanetFilter(PlanetCountFilter::HasPlanets), 6.0, 2.0, None);
                            spawn_btn(row, "4+", 9.8, UiAction::SetPlanetFilter(PlanetCountFilter::Multi), 6.0, 2.0, None);
                            spawn_btn(row, "6+", 9.8, UiAction::SetPlanetFilter(PlanetCountFilter::Rich), 6.0, 2.0, None);
                        });

                        // Row 5: Metallicity Z
                        spawn_filter_row(fbox, "Metal Z:", |row| {
                            spawn_btn(row, "Any", 9.8, UiAction::SetMetallicityFilter(MetallicityFilter::Any), 5.5, 2.0, None);
                            spawn_btn(row, "Low", 9.8, UiAction::SetMetallicityFilter(MetallicityFilter::Low), 5.5, 2.0, None);
                            spawn_btn(row, "Mid+", 9.8, UiAction::SetMetallicityFilter(MetallicityFilter::Mid), 5.5, 2.0, None);
                            spawn_btn(row, "Rich", 9.8, UiAction::SetMetallicityFilter(MetallicityFilter::Rich), 5.5, 2.0, None);
                        });

                        // Row 6: Galactic Region
                        spawn_filter_row(fbox, "Region:", |row| {
                            spawn_btn(row, "All", 9.8, UiAction::SetRegion(RegionChoice::All), 5.0, 2.0, None);
                            spawn_btn(row, "Bulge", 9.8, UiAction::SetRegion(RegionChoice::Bulge), 5.0, 2.0, None);
                            spawn_btn(row, "Arms", 9.8, UiAction::SetRegion(RegionChoice::Arms), 5.0, 2.0, None);
                            spawn_btn(row, "Inter", 9.8, UiAction::SetRegion(RegionChoice::InterArm), 5.0, 2.0, None);
                            spawn_btn(row, "Halo", 9.8, UiAction::SetRegion(RegionChoice::Halo), 5.0, 2.0, None);
                        });

                        // Row 7: Glossary Sort Order
                        spawn_filter_row(fbox, "Sort:", |row| {
                            spawn_btn(row, "Def", 9.5, UiAction::SetGlossarySort(GlossarySort::Default), 4.5, 2.0, None);
                            spawn_btn_tinted(row, "1st Life", 9.5, COL_EMERALD, UiAction::SetGlossarySort(GlossarySort::EarliestLife), 4.5, 2.0, None);
                            spawn_btn(row, "Planets", 9.5, UiAction::SetGlossarySort(GlossarySort::MostPlanets), 4.5, 2.0, None);
                            spawn_btn(row, "Oldest", 9.5, UiAction::SetGlossarySort(GlossarySort::Oldest), 4.5, 2.0, None);
                            spawn_btn(row, "Rich Z", 9.5, UiAction::SetGlossarySort(GlossarySort::RichestZ), 4.5, 2.0, None);
                        });
                    });

                    // Plain-English active filter summary + Reset
                    left.spawn(Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..default()
                    })
                    .with_children(|srow| {
                        srow.spawn((
                            UiTextSlot::ActiveFilterSummary,
                            Text::new("Showing: All living star systems"),
                            font(9.8),
                            TextColor(COL_CYAN),
                            Node {
                                flex_shrink: 1.0,
                                ..default()
                            },
                        ));
                        spawn_btn(srow, "Reset", 9.5, UiAction::ResetFilters, 5.5, 1.5, None);
                    });

                    // Glossary header + pagination
                    left.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|hdr| {
                        hdr.spawn((
                            UiTextSlot::GlossaryHeader,
                            Text::new("STAR SYSTEMS"),
                            font(10.5),
                            TextColor(COL_TEXT_DIM),
                        ));
                        hdr.spawn(Node {
                            flex_direction: FlexDirection::Row,
                            column_gap: Val::Px(4.0),
                            ..default()
                        })
                        .with_children(|pg| {
                            spawn_btn(pg, "< Prev", 10.0, UiAction::GlossaryPrev, 6.0, 1.5, None);
                            spawn_btn(pg, "Next >", 10.0, UiAction::GlossaryNext, 6.0, 1.5, None);
                        });
                    });

                    // Paginated living-star rows (reusable slots with origin accent border)
                    left.spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(3.0),
                        flex_grow: 1.0,
                        overflow: Overflow::clip(),
                        ..default()
                    })
                    .with_children(|list| {
                        for slot in 0..GLOSSARY_PAGE_SIZE {
                            list.spawn((
                                UiAction::SelectGlossaryRow(slot),
                                Hovered::default(),
                                GlossaryRowSlot(slot),
                                Node {
                                    width: Val::Percent(100.0),
                                    padding: UiRect::axes(Val::Px(6.0), Val::Px(3.5)),
                                    border: UiRect {
                                        left: Val::Px(3.0),
                                        right: Val::Px(1.0),
                                        top: Val::Px(1.0),
                                        bottom: Val::Px(1.0),
                                    },
                                    border_radius: BorderRadius::all(Val::Px(3.0)),
                                    ..default()
                                },
                                BackgroundColor(COL_CARD_BG),
                                BorderColor::all(COL_BORDER),
                            ))
                            .with_children(|row| {
                                row.spawn((
                                    UiTextSlot::GlossaryRow(slot),
                                    Text::new(""),
                                    font(10.2),
                                    TextColor(COL_TEXT),
                                ));
                            });
                        }
                    });
                });

                // ---------- CENTER TRANSPARENT 3D VIEWPORT OVERLAY ----------
                mid.spawn(Node {
                    flex_grow: 1.0,
                    height: Val::Percent(100.0),
                    padding: UiRect::all(Val::Px(10.0)),
                    flex_direction: FlexDirection::Column,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|center| {
                    // Top floating column (Toolbar + optional Live Tuning Drawer)
                    center
                        .spawn(Node {
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::Center,
                            row_gap: Val::Px(8.0),
                            ..default()
                        })
                        .with_children(|top_stack| {
                            // ViewMode toggle + Quick-Focus bar + Distance telemetry
                            top_stack
                                .spawn((
                                    Node {
                                        padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                                        flex_direction: FlexDirection::Column,
                                        align_items: AlignItems::Center,
                                        row_gap: Val::Px(5.0),
                                        border: UiRect::all(Val::Px(1.0)),
                                        border_radius: BorderRadius::all(Val::Px(6.0)),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgba(0.04, 0.06, 0.11, 0.86)),
                                    BorderColor::all(COL_BORDER),
                                ))
                                .with_children(|bar| {
                                    bar.spawn(Node {
                                        flex_direction: FlexDirection::Row,
                                        flex_wrap: FlexWrap::Wrap,
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        column_gap: Val::Px(5.0),
                                        row_gap: Val::Px(3.0),
                                        ..default()
                                    })
                                    .with_children(|row| {
                                        spawn_btn_tinted(
                                            row,
                                            "System 3D",
                                            10.8,
                                            COL_CYAN,
                                            UiAction::SetViewportMode(ViewportMode::System3D),
                                            7.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn_tinted(
                                            row,
                                            "Galaxy 3D",
                                            10.8,
                                            COL_MAGENTA,
                                            UiAction::SetViewportMode(ViewportMode::Galaxy3D),
                                            7.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn(
                                            row,
                                            "Rep Lineup",
                                            10.8,
                                            UiAction::SetViewMode(ViewMode::Representative),
                                            7.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn(
                                            row,
                                            "True-Scale",
                                            10.8,
                                            UiAction::SetViewMode(ViewMode::TrueScale),
                                            7.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn(
                                            row,
                                            "Orbits",
                                            10.5,
                                            UiAction::ToggleOrbitMotion,
                                            6.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn(
                                            row,
                                            "Labels",
                                            10.5,
                                            UiAction::Toggle3dLabels,
                                            6.0,
                                            3.0,
                                            None,
                                        );
                                    });

                                    // Quick focus bar: Star + Planets b..m (hidden in Galaxy 3D)
                                    bar.spawn((
                                        UiPanelNode::SystemFocusRow,
                                        Node {
                                            flex_direction: FlexDirection::Row,
                                            flex_wrap: FlexWrap::Wrap,
                                            justify_content: JustifyContent::Center,
                                            column_gap: Val::Px(4.0),
                                            row_gap: Val::Px(3.0),
                                            ..default()
                                        },
                                    ))
                                    .with_children(|focus_row| {
                                        spawn_btn(
                                            focus_row,
                                            "Star",
                                            10.5,
                                            UiAction::FocusBody(FocusTarget::Star),
                                            6.0,
                                            2.5,
                                            None,
                                        );
                                        for idx in 0..MAX_PLANET_SLOTS {
                                            let letter = (b'b' + idx as u8) as char;
                                            focus_row
                                                .spawn((
                                                    UiAction::FocusBody(FocusTarget::Planet(idx)),
                                                    Hovered::default(),
                                                    FocusPlanetBtn(idx),
                                                    Node {
                                                        display: Display::None,
                                                        padding: UiRect::axes(Val::Px(6.0), Val::Px(2.5)),
                                                        justify_content: JustifyContent::Center,
                                                        align_items: AlignItems::Center,
                                                        border: UiRect::all(Val::Px(1.0)),
                                                        border_radius: BorderRadius::all(Val::Px(4.0)),
                                                        ..default()
                                                    },
                                                    BackgroundColor(COL_BTN),
                                                    BorderColor::all(COL_BORDER),
                                                ))
                                                .with_children(|b| {
                                                    b.spawn((
                                                        Text::new(letter.to_string()),
                                                        font(10.5),
                                                        TextColor(COL_TEXT),
                                                    ));
                                                });
                                        }
                                    });

                                    bar.spawn((
                                        UiTextSlot::DistanceReadout,
                                        Text::new("Select a star from the Glossary or Galactic Map"),
                                        font(11.0),
                                        TextColor(COL_CYAN),
                                    ));
                                });

                            // Live 2-Tab Astrobiology Lab (toggled via Top Bar "Tune")
                            top_stack
                                .spawn((
                                    UiPanelNode::TuningDrawer,
                                    UiBlocksOrbit,
                                    Hovered::default(),
                                    Node {
                                        display: Display::None,
                                        width: Val::Px(384.0),
                                        padding: UiRect::all(Val::Px(10.0)),
                                        flex_direction: FlexDirection::Column,
                                        row_gap: Val::Px(4.5),
                                        border: UiRect::all(Val::Px(1.0)),
                                        border_radius: BorderRadius::all(Val::Px(6.0)),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgba(0.05, 0.075, 0.135, 0.96)),
                                    BorderColor::all(COL_CYAN),
                                ))
                                .with_children(|tune| {
                                    tune.spawn(Node {
                                        width: Val::Percent(100.0),
                                        flex_direction: FlexDirection::Row,
                                        justify_content: JustifyContent::SpaceBetween,
                                        align_items: AlignItems::Center,
                                        ..default()
                                    })
                                    .with_children(|hdr| {
                                        hdr.spawn((
                                            Text::new("ASTROBIOLOGY & ASTROPHYSICS LAB"),
                                            font(11.2),
                                            TextColor(COL_CYAN),
                                        ));
                                        spawn_btn(hdr, "X", 10.5, UiAction::ToggleTuningDrawer, 5.0, 1.5, None);
                                    });

                                    // Lab Tabs: Drake & Panspermia | Solvent & Hazard
                                    tune.spawn(Node {
                                        width: Val::Percent(100.0),
                                        flex_direction: FlexDirection::Row,
                                        column_gap: Val::Px(6.0),
                                        ..default()
                                    })
                                    .with_children(|tabs| {
                                        spawn_btn(
                                            tabs,
                                            "Drake & Panspermia",
                                            10.2,
                                            UiAction::SetLabTab(LabTab::DrakePanspermia),
                                            8.0,
                                            3.0,
                                            None,
                                        );
                                        spawn_btn(
                                            tabs,
                                            "Solvent & Hazard",
                                            10.2,
                                            UiAction::SetLabTab(LabTab::SolventsHazards),
                                            8.0,
                                            3.0,
                                            None,
                                        );
                                    });

                                    // Tab 1: 7-Factor Drake Equation & Panspermia
                                    tune.spawn((
                                        UiPanelNode::LabDrakeSection,
                                        Node {
                                            width: Val::Percent(100.0),
                                            flex_direction: FlexDirection::Column,
                                            row_gap: Val::Px(4.0),
                                            ..default()
                                        },
                                    ))
                                    .with_children(|sec| {
                                        // Live analytical N_Drake vs simulated active N readout
                                        sec.spawn((
                                            Node {
                                                width: Val::Percent(100.0),
                                                padding: UiRect::axes(Val::Px(7.0), Val::Px(5.0)),
                                                border: UiRect::all(Val::Px(1.0)),
                                                border_radius: BorderRadius::all(Val::Px(4.0)),
                                                ..default()
                                            },
                                            BackgroundColor(COL_CARD_BG),
                                            BorderColor::all(COL_BORDER),
                                        ))
                                        .with_children(|box_n| {
                                            box_n.spawn((
                                                UiTextSlot::TuneDrakeSummary,
                                                Text::new("N = R* · f_p · n_e · f_l · f_i · f_c · L"),
                                                font(10.0),
                                                TextColor(COL_GOLD),
                                            ));
                                        });

                                        spawn_tuning_stepper(
                                            sec,
                                            "R* Peak SFR (stars/tick):",
                                            UiTextSlot::TuneSfrVal,
                                            UiAction::ScaleSfrPeak(0.5),
                                            UiAction::ScaleSfrPeak(2.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "f_p Planetary Fraction:",
                                            UiTextSlot::TuneFpVal,
                                            UiAction::AdjustFp(-0.05),
                                            UiAction::AdjustFp(0.05),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "n_e Habitable Scale:",
                                            UiTextSlot::TuneNeVal,
                                            UiAction::AdjustNeScale(-0.20),
                                            UiAction::AdjustNeScale(0.20),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "f_l Abiogenesis Prob:",
                                            UiTextSlot::TuneFlVal,
                                            UiAction::StepFl(-1),
                                            UiAction::StepFl(1),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "f_i Intelligence Prob:",
                                            UiTextSlot::TuneFiVal,
                                            UiAction::AdjustFi(-0.05),
                                            UiAction::AdjustFi(0.05),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "f_c Spacefaring Prob:",
                                            UiTextSlot::TuneFcVal,
                                            UiAction::AdjustFc(-0.05),
                                            UiAction::AdjustFc(0.05),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "L Civ Longevity (Myr):",
                                            UiTextSlot::TuneLongevityVal,
                                            UiAction::StepLongevity(-1),
                                            UiAction::StepLongevity(1),
                                        );

                                        sec.spawn(Node {
                                            width: Val::Percent(100.0),
                                            flex_direction: FlexDirection::Row,
                                            justify_content: JustifyContent::SpaceBetween,
                                            align_items: AlignItems::Center,
                                            margin: UiRect::top(Val::Px(2.0)),
                                            ..default()
                                        })
                                        .with_children(|row| {
                                            row.spawn((Text::new("Deliberate Panspermia:"), font(10.8), TextColor(COL_TEXT_DIM)));
                                            spawn_btn(row, "ON", 10.5, UiAction::TogglePanspermiaEnabled, 10.0, 2.0, Some(UiTextSlot::TunePanspToggle));
                                        });

                                        spawn_tuning_stepper(
                                            sec,
                                            "Seeding Reach (ly):",
                                            UiTextSlot::TuneReachVal,
                                            UiAction::AdjustPanspermiaReach(-1000.0),
                                            UiAction::AdjustPanspermiaReach(1000.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Probe Speed (c):",
                                            UiTextSlot::TuneSpeedVal,
                                            UiAction::ScalePanspermiaSpeed(0.5),
                                            UiAction::ScalePanspermiaSpeed(2.0),
                                        );

                                        sec.spawn(Node {
                                            width: Val::Percent(100.0),
                                            flex_direction: FlexDirection::Row,
                                            justify_content: JustifyContent::SpaceBetween,
                                            align_items: AlignItems::Center,
                                            ..default()
                                        })
                                        .with_children(|row| {
                                            row.spawn((Text::new("Overwrite Primitive Life:"), font(10.8), TextColor(COL_TEXT_DIM)));
                                            spawn_btn(row, "OFF", 10.5, UiAction::ToggleOverwritePrimitive, 10.0, 2.0, Some(UiTextSlot::TuneOverwriteToggle));
                                        });
                                    });

                                    // Tab 2: Multi-Solvent Windows & Galactic Hazards
                                    tune.spawn((
                                        UiPanelNode::LabSolventSection,
                                        Node {
                                            display: Display::None,
                                            width: Val::Percent(100.0),
                                            flex_direction: FlexDirection::Column,
                                            row_gap: Val::Px(4.5),
                                            ..default()
                                        },
                                    ))
                                    .with_children(|sec| {
                                        sec.spawn((
                                            Text::new("Adjust solvent windows & GHZ sterilization, then Re-run."),
                                            font(9.8),
                                            TextColor(COL_TEXT_DIM),
                                        ));
                                        spawn_tuning_stepper(
                                            sec,
                                            "Water HZ Min Temp (K):",
                                            UiTextSlot::TuneWaterMinVal,
                                            UiAction::AdjustWaterMin(-10.0),
                                            UiAction::AdjustWaterMin(10.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Water HZ Max Temp (K):",
                                            UiTextSlot::TuneWaterMaxVal,
                                            UiAction::AdjustWaterMax(-10.0),
                                            UiAction::AdjustWaterMax(10.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Methane HZ Min Temp (K):",
                                            UiTextSlot::TuneMethaneMinVal,
                                            UiAction::AdjustMethaneMin(-5.0),
                                            UiAction::AdjustMethaneMin(5.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Methane HZ Max Temp (K):",
                                            UiTextSlot::TuneMethaneMaxVal,
                                            UiAction::AdjustMethaneMax(-5.0),
                                            UiAction::AdjustMethaneMax(5.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Subsurf Min Heating:",
                                            UiTextSlot::TuneSubsurfHeatVal,
                                            UiAction::AdjustSubsurfHeat(-0.05),
                                            UiAction::AdjustSubsurfHeat(0.05),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "M-Dwarf Flare Stripping:",
                                            UiTextSlot::TuneFlareStripVal,
                                            UiAction::AdjustFlareStrip(-0.05),
                                            UiAction::AdjustFlareStrip(0.05),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "SN Sterilization Rate:",
                                            UiTextSlot::TuneSnSterilVal,
                                            UiAction::ScaleSnSteril(0.5),
                                            UiAction::ScaleSnSteril(2.0),
                                        );
                                        spawn_tuning_stepper(
                                            sec,
                                            "Bulge Hazard Multiplier:",
                                            UiTextSlot::TuneBulgeHazardVal,
                                            UiAction::AdjustBulgeHazard(-0.20),
                                            UiAction::AdjustBulgeHazard(0.20),
                                        );
                                        sec.spawn(Node {
                                            width: Val::Percent(100.0),
                                            flex_direction: FlexDirection::Row,
                                            justify_content: JustifyContent::SpaceBetween,
                                            align_items: AlignItems::Center,
                                            ..default()
                                        })
                                        .with_children(|row| {
                                            row.spawn((Text::new("Allow Recolonization:"), font(10.8), TextColor(COL_TEXT_DIM)));
                                            spawn_btn(row, "ON", 10.5, UiAction::ToggleRecolonization, 10.0, 2.0, Some(UiTextSlot::TuneRecolonizeToggle));
                                        });
                                    });

                                    // Shared Re-run from tick 0 button for clean A/B testing
                                    tune.spawn(Node {
                                        width: Val::Percent(100.0),
                                        margin: UiRect::top(Val::Px(3.0)),
                                        justify_content: JustifyContent::Center,
                                        ..default()
                                    })
                                    .with_children(|row| {
                                        spawn_btn_tinted(
                                            row,
                                            "Re-run from Tick 0 (Same Seed)",
                                            10.8,
                                            COL_CYAN,
                                            UiAction::RerunFromTickZero,
                                            10.0,
                                            4.0,
                                            None,
                                        );
                                    });
                                });
                        });

                    // Bottom subtle viewport controls hint
                    center.spawn((
                        Text::new("Drag: Orbit | Scroll: Zoom | G: Galaxy 3D | Tab: Scale | O: Orbits | L: Labels | Space: Play | [ ]: Scrub"),
                        font(9.8),
                        TextColor(Color::srgba(0.62, 0.72, 0.86, 0.85)),
                    ));
                });

                // ---------- RIGHT PANEL: DETAILED SYSTEM TELEMETRY INSPECTOR ----------
                mid.spawn((
                    Node {
                        width: Val::Px(RIGHT_PANEL_WIDTH),
                        height: Val::Percent(100.0),
                        padding: UiRect::all(Val::Px(10.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        border: UiRect::left(Val::Px(1.0)),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    BackgroundColor(COL_PANEL_BG),
                    BorderColor::all(COL_BORDER),
                ))
                .with_children(|right| {
                    right.spawn((
                        UiTextSlot::InspectorStarHeader,
                        Text::new("NO STAR SELECTED"),
                        font(13.5),
                        TextColor(COL_CYAN),
                    ));
                    // One-click jump to panspermia donor (visible only when selected star was seeded)
                    right
                        .spawn((
                            UiAction::JumpToDonor,
                            UiPanelNode::DonorJumpBtn,
                            Hovered::default(),
                            Node {
                                display: Display::None,
                                width: Val::Percent(100.0),
                                padding: UiRect::axes(Val::Px(7.0), Val::Px(3.5)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(4.0)),
                                ..default()
                            },
                            BackgroundColor(COL_BTN_MAGENTA),
                            BorderColor::all(COL_MAGENTA),
                        ))
                        .with_children(|b| {
                            b.spawn((
                                UiTextSlot::InspectorDonorBtn,
                                Text::new(""),
                                font(10.2),
                                TextColor(COL_TEXT),
                            ));
                        });
                    right.spawn((
                        UiTextSlot::InspectorStarDetails,
                        Text::new("Click a star on the galactic map or glossary to materialize its planetary system."),
                        font(11.0),
                        TextColor(COL_TEXT),
                    ));

                    right.spawn((
                        Text::new("PLANETARY ROSTER (click to focus)"),
                        font(10.5),
                        TextColor(COL_TEXT_DIM),
                    ));

                    right
                        .spawn(Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(4.0),
                            flex_grow: 1.0,
                            overflow: Overflow::clip(),
                            ..default()
                        })
                        .with_children(|plist| {
                            for idx in 0..MAX_PLANET_SLOTS {
                                plist
                                    .spawn((
                                        UiAction::FocusBody(FocusTarget::Planet(idx)),
                                        Hovered::default(),
                                        InspectorPlanetSlot(idx),
                                        Node {
                                            display: Display::None,
                                            width: Val::Percent(100.0),
                                            padding: UiRect::axes(Val::Px(7.0), Val::Px(4.0)),
                                            border: UiRect::all(Val::Px(1.0)),
                                            border_radius: BorderRadius::all(Val::Px(4.0)),
                                            ..default()
                                        },
                                        BackgroundColor(COL_CARD_BG),
                                        BorderColor::all(COL_BORDER),
                                    ))
                                    .with_children(|card| {
                                        card.spawn((
                                            UiTextSlot::InspectorPlanet(idx),
                                            Text::new(""),
                                            font(10.5),
                                            TextColor(COL_TEXT),
                                        ));
                                    });
                            }
                        });
                });
            });

            // ==================== 3. BOTTOM DOCK: SCRUBBER + TIME-SERIES CHART ====================
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(BOTTOM_DOCK_HEIGHT),
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(14.0),
                    align_items: AlignItems::Center,
                    border: UiRect::top(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(COL_PANEL_BG),
                BorderColor::all(COL_BORDER),
            ))
            .with_children(|bot| {
                // Left half: Timeline scrubber + epoch telemetry
                bot.spawn(Node {
                    width: Val::Percent(47.0),
                    height: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    justify_content: JustifyContent::SpaceBetween,
                    row_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|scrub_col| {
                    scrub_col
                        .spawn(Node {
                            flex_direction: FlexDirection::Row,
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            ..default()
                        })
                        .with_children(|hdr| {
                            hdr.spawn((
                                Text::new("TIMELINE SCRUBBER (drag or click any past epoch)"),
                                font(11.5),
                                TextColor(COL_CYAN),
                            ));
                            spawn_btn(hdr, "Follow Live", 11.0, UiAction::SnapLive, 7.0, 3.0, None);
                        });

                    // Interactive scrubber track
                    scrub_col
                        .spawn((
                            ScrubberTrack,
                            RelativeCursorPosition::default(),
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(24.0),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(5.0)),
                                overflow: Overflow::clip(),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.08, 0.11, 0.18)),
                            BorderColor::all(COL_BORDER),
                        ))
                        .with_children(|track| {
                            track.spawn((
                                UiPanelNode::ScrubberFill,
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.18, 0.72, 0.88, 0.55)),
                            ));
                        });

                    scrub_col.spawn((
                        UiTextSlot::ScrubberTelemetry,
                        Text::new("Epoch telemetry loading..."),
                        font(11.0),
                        TextColor(COL_TEXT),
                    ));
                });

                // Right half: Abiogenesis vs. Panspermia Time-Series Chart
                bot.spawn(Node {
                    width: Val::Percent(53.0),
                    height: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|chart_col| {
                    chart_col
                        .spawn(Node {
                            flex_direction: FlexDirection::Row,
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(6.0),
                            ..default()
                        })
                        .with_children(|hdr| {
                            // 4-mode chart switcher tabs + A/B ghost-curve pin button
                            hdr.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                column_gap: Val::Px(3.0),
                                align_items: AlignItems::Center,
                                ..default()
                            })
                            .with_children(|tabs| {
                                spawn_btn(tabs, "Active", 9.5, UiAction::SetChartMode(ChartMode::ActiveLife), 5.0, 1.5, None);
                                spawn_btn(tabs, "Cumul", 9.5, UiAction::SetChartMode(ChartMode::CumulativeLife), 5.0, 1.5, None);
                                spawn_btn(tabs, "Solv", 9.5, UiAction::SetChartMode(ChartMode::Solvents), 5.0, 1.5, None);
                                spawn_btn(tabs, "Z/SFR", 9.5, UiAction::SetChartMode(ChartMode::Astro), 5.0, 1.5, None);
                                spawn_btn_tinted(
                                    tabs,
                                    "Pin A/B",
                                    9.5,
                                    COL_GOLD,
                                    UiAction::TogglePinBaseline,
                                    5.5,
                                    1.5,
                                    Some(UiTextSlot::PinAbBtn),
                                );
                            });

                            hdr.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                column_gap: Val::Px(8.0),
                                ..default()
                            })
                            .with_children(|legend| {
                                legend.spawn((UiTextSlot::ChartLegend(0), Text::new("ABIO"), font(10.0), TextColor(COL_EMERALD)));
                                legend.spawn((UiTextSlot::ChartLegend(1), Text::new("PANSP"), font(10.0), TextColor(COL_MAGENTA)));
                                legend.spawn((UiTextSlot::ChartLegend(2), Text::new("SF"), font(10.0), TextColor(COL_GOLD)));
                            });

                            hdr.spawn((
                                UiTextSlot::ChartScale,
                                Text::new("Peak: 0"),
                                font(10.0),
                                TextColor(COL_TEXT_DIM),
                            ));
                        });

                    chart_col
                        .spawn((
                        ImageNode::new(textures.chart_handle.clone()).with_mode(NodeImageMode::Stretch),
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(CHART_TEX_H as f32),
                            max_width: Val::Px(CHART_TEX_W as f32 * 1.4),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(4.0)),
                            ..default()
                        },
                        BorderColor::all(COL_BORDER),
                    ))
                    .with_children(|plot| {
                        for i in 0..Y_LABELS {
                            plot.spawn((
                                YLabel(i),
                                Text::new(""),
                                font(9.0),
                                TextColor(COL_TEXT_DIM),
                                Node { position_type: PositionType::Absolute, left: Val::Px(3.0), ..default() },
                                Visibility::Hidden,
                            ));
                        }
                    });

                    // The x axis: a Gyr label under each tick the chart texture draws.
                    chart_col
                        .spawn(Node {
                            width: Val::Percent(100.0),
                            max_width: Val::Px(CHART_TEX_W as f32 * 1.4),
                            height: Val::Px(12.0),
                            ..default()
                        })
                        .with_children(|axis| {
                            for i in 0..GYR_LABELS {
                                axis.spawn((
                                    GyrLabel(i),
                                    Text::new(""),
                                    font(9.5),
                                    TextColor(COL_TEXT_DIM),
                                    TextLayout::justify(Justify::Center),
                                    Node {
                                        position_type: PositionType::Absolute,
                                        width: Val::Px(44.0),
                                        margin: UiRect::left(Val::Px(-22.0)),
                                        ..default()
                                    },
                                    Visibility::Hidden,
                                ));
                            }
                        });
                });
            });

            // ==================== 4. FLOATING 3D PROJECTED BODY LABELS ====================
            for i in 0..MAX_3D_LABELS {
                root.spawn((
                    Body3dLabel(i),
                    Text::new(""),
                    font(9.8),
                    TextColor(COL_TEXT),
                    BackgroundColor(Color::srgba(0.03, 0.05, 0.10, 0.74)),
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(0.0),
                        top: Val::Px(0.0),
                        padding: UiRect::axes(Val::Px(4.0), Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(3.0)),
                        ..default()
                    },
                    Visibility::Hidden,
                ));
            }
        });
}

/// Positions the floating 2D projected labels over 3D planets, moons, stars, or Galaxy 3D selections.
fn sync_3d_body_labels(
    projected: Res<ProjectedBodyLabels>,
    mut q_labels: Query<(&Body3dLabel, &mut Node, &mut Text, &mut TextColor, &mut Visibility)>,
) {
    for (slot, mut node, mut text, mut color, mut vis) in &mut q_labels {
        if let Some(item) = projected.items.get(slot.0) {
            node.left = Val::Px(item.screen_pos.x);
            node.top = Val::Px(item.screen_pos.y);
            if text.0 != item.text {
                text.0.clone_from(&item.text);
            }
            color.0 = item.color;
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

/// Places the billion-year labels under the chart's ticks: the same marks `gyr_marks` gives the texture, at the same
/// x (`history[i]` is tick `i`, so a Gyr is `1000 / tick_myr` ticks along the plot). The last label carries "Gyr".
fn update_gyr_labels(
    runner: Res<SimRunner>,
    mut labels: Query<(&GyrLabel, &mut Node, &mut Text, &mut Visibility), Without<YLabel>>,
    mut ylabels: Query<(&YLabel, &mut Node, &mut Text, &mut Visibility), Without<GyrLabel>>,
) {
    // The y axis: a number at each gridline, just above it, on the same ticks the texture draws.
    let history = runner.sim.history();
    let max_val = if history.len() >= 2 {
        chart_max_for_runner(&runner)
    } else {
        1.0
    };
    let ticks = if history.len() >= 2 { nice_ticks(max_val) } else { Vec::new() };
    let plot_h = (CHART_TEX_H - CHART_PAD_T - CHART_PAD_B) as f32;
    for (label, mut node, mut text, mut vis) in &mut ylabels {
        let Some(&v) = ticks.get(label.0) else {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        let y = CHART_PAD_T as f32 + (1.0 - v as f32 / max_val).clamp(0.0, 1.0) * plot_h;
        // Above the line, except the top tick (it would leave the chart) and 0 (it would sit on the x ticks).
        node.top = Val::Px(if v == 0 { y - 12.0 } else { (y - 11.0).max(0.0) });
        let want = tick_label(v);
        if text.0 != want {
            text.0 = want;
        }
        vis.set_if_neq(Visibility::Inherited);
    }

    let n = runner.sim.history().len();
    let ticks_per_gyr = 1000.0 / runner.sim.config().tick_myr.max(1e-3);
    let max_gyr = if n >= 2 { (n - 1) as f32 / ticks_per_gyr } else { 0.0 };
    let marks = if n >= 2 { gyr_marks(max_gyr) } else { Vec::new() };
    let plot_w = (CHART_TEX_W - CHART_PAD_L - CHART_PAD_R) as f32;
    for (label, mut node, mut text, mut vis) in &mut labels {
        let Some(&g) = marks.get(label.0) else {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        let t = (g as f32 * ticks_per_gyr) / (n - 1) as f32;
        node.left = Val::Percent((CHART_PAD_L as f32 + t * plot_w) / CHART_TEX_W as f32 * 100.0);
        let want = if label.0 + 1 == marks.len() { format!("{g} Gyr") } else { g.to_string() };
        if text.0 != want {
            text.0 = want;
        }
        vis.set_if_neq(Visibility::Inherited);
    }
}

fn handle_ui_buttons(
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut runner: ResMut<SimRunner>,
    buttons: Query<(&Hovered, &UiAction)>,
    changed_hover: Query<(), (With<UiAction>, Changed<Hovered>)>,
) {
    if !changed_hover.is_empty() {
        runner.dirty_ui = true;
    }

    // Keyboard shortcuts
    if keys.just_pressed(KeyCode::Space) {
        runner.speed = match runner.speed {
            PlaybackSpeed::Paused => PlaybackSpeed::Normal,
            PlaybackSpeed::Normal | PlaybackSpeed::Fast => PlaybackSpeed::Paused,
        };
        runner.dirty_ui = true;
    }
    if keys.just_pressed(KeyCode::Tab) {
        let next = match runner.view_mode {
            ViewMode::Representative => ViewMode::TrueScale,
            ViewMode::TrueScale => ViewMode::Representative,
        };
        runner.set_view_mode(next);
    }
    if keys.just_pressed(KeyCode::KeyG) {
        let next = match runner.viewport_mode {
            ViewportMode::System3D => ViewportMode::Galaxy3D,
            ViewportMode::Galaxy3D => ViewportMode::System3D,
        };
        runner.set_viewport_mode(next);
    }
    if keys.just_pressed(KeyCode::KeyO) {
        runner.orbit_motion = !runner.orbit_motion;
        runner.dirty_ui = true;
    }
    if keys.just_pressed(KeyCode::KeyL) {
        runner.show_3d_labels = !runner.show_3d_labels;
        runner.dirty_ui = true;
    }
    if keys.just_pressed(KeyCode::BracketLeft) {
        let target = runner.view_tick.saturating_sub(5);
        runner.set_view_tick(target);
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        let target = runner.view_tick.saturating_add(5);
        runner.set_view_tick(target);
    }

    if !mouse.just_pressed(MouseButton::Left) {
        return;
    }

    for (hovered, action) in &buttons {
        if hovered.get() {
            match *action {
                UiAction::SetPreset(preset) => {
                    let seed = runner.seed_value;
                    runner.reset(preset, seed);
                }
                UiAction::NewSeed => {
                    let preset = runner.preset;
                    let next_seed = runner.seed_value.wrapping_add(137);
                    runner.reset(preset, next_seed);
                }
                UiAction::TogglePlay => {
                    runner.speed = match runner.speed {
                        PlaybackSpeed::Paused => PlaybackSpeed::Normal,
                        PlaybackSpeed::Normal | PlaybackSpeed::Fast => PlaybackSpeed::Paused,
                    };
                    runner.dirty_ui = true;
                }
                UiAction::ToggleFast => {
                    runner.speed = match runner.speed {
                        PlaybackSpeed::Fast => PlaybackSpeed::Normal,
                        PlaybackSpeed::Paused | PlaybackSpeed::Normal => PlaybackSpeed::Fast,
                    };
                    runner.dirty_ui = true;
                }
                UiAction::StepTicks(n) => {
                    runner.step_batch(n);
                }
                UiAction::SnapLive => {
                    runner.snap_to_live();
                }
                UiAction::ToggleTuningDrawer => {
                    runner.tuning_open = !runner.tuning_open;
                    runner.dirty_ui = true;
                }
                UiAction::ExportCsv => {
                    runner.export_history_csv_to_disk();
                }
                UiAction::SaveSnapshot => {
                    runner.save_run_snapshot();
                }
                UiAction::LoadSnapshot => {
                    runner.load_run_snapshot();
                }
                UiAction::SetChartMode(mode) => {
                    runner.set_chart_mode(mode);
                }
                UiAction::TogglePinBaseline => {
                    runner.toggle_pin_baseline();
                }
                UiAction::ApplyFilterPreset(fp) => {
                    runner.apply_filter_preset(fp);
                }
                UiAction::AllSpectral => {
                    runner.set_all_spectral_classes();
                }
                UiAction::ClickSpectral(cls) => {
                    runner.click_spectral_class(cls);
                }
                UiAction::SetBiosphere(mode) => {
                    runner.set_biosphere_mode(mode);
                }
                UiAction::ToggleSolvent(flag) => {
                    let bits = runner.query.solvent_mask.bits() ^ flag.bits();
                    runner.query.solvent_mask = SolventFlags::from_bits(bits);
                    runner.query.offset = 0;
                    runner.dirty_glossary = true;
                }
                UiAction::ToggleSolventMatchAll => {
                    runner.query.require_all_solvents = !runner.query.require_all_solvents;
                    runner.query.offset = 0;
                    runner.dirty_glossary = true;
                }
                UiAction::SetPlanetFilter(pf) => {
                    runner.set_planet_count_filter(pf);
                }
                UiAction::SetMetallicityFilter(zf) => {
                    runner.set_metallicity_filter(zf);
                }
                UiAction::SetRegion(reg) => {
                    runner.set_region_choice(reg);
                }
                UiAction::SetGlossarySort(sort) => {
                    runner.set_glossary_sort(sort);
                }
                UiAction::ResetFilters => {
                    runner.apply_filter_preset(FilterPreset::AllLiving);
                }
                UiAction::GlossaryPrev => {
                    runner.query.offset = runner.query.offset.saturating_sub(GLOSSARY_PAGE_SIZE);
                    runner.dirty_glossary = true;
                }
                UiAction::GlossaryNext => {
                    let next = runner.query.offset + GLOSSARY_PAGE_SIZE;
                    if next < runner.glossary_result.total_matches {
                        runner.query.offset = next;
                        runner.dirty_glossary = true;
                    }
                }
                UiAction::SelectGlossaryRow(slot) => {
                    if let Some(entry) = runner.glossary_result.entries.get(slot) {
                        let idx = entry.star_index;
                        runner.select_star(idx);
                        runner.dirty_galaxy_3d = true;
                    }
                }
                UiAction::SetViewportMode(mode) => {
                    runner.set_viewport_mode(mode);
                }
                UiAction::SetViewMode(mode) => {
                    runner.set_viewport_mode(ViewportMode::System3D);
                    runner.set_view_mode(mode);
                }
                UiAction::ToggleOrbitMotion => {
                    runner.orbit_motion = !runner.orbit_motion;
                    runner.dirty_ui = true;
                }
                UiAction::Toggle3dLabels => {
                    runner.show_3d_labels = !runner.show_3d_labels;
                    runner.dirty_ui = true;
                }
                UiAction::FocusBody(target) => {
                    runner.set_focus_target(target);
                }
                UiAction::TogglePanspermiaOverlay => {
                    runner.show_panspermia_overlay = !runner.show_panspermia_overlay;
                    runner.dirty_map = true;
                    runner.dirty_galaxy_3d = true;
                    runner.dirty_ui = true;
                }
                UiAction::JumpToDonor => {
                    let donor_idx = runner
                        .expanded_system
                        .as_ref()
                        .and_then(|s| s.panspermia_donor.as_ref())
                        .map(|d| d.donor_index);
                    if let Some(idx) = donor_idx {
                        runner.select_star(idx);
                        runner.dirty_galaxy_3d = true;
                    }
                }
                UiAction::SetLabTab(tab) => {
                    if runner.lab_tab != tab {
                        runner.lab_tab = tab;
                        runner.dirty_ui = true;
                    }
                }
                // Live 7-Factor Drake & Panspermia tuning controls (Tab 1)
                UiAction::ScaleSfrPeak(mult) => {
                    let cfg = runner.sim.config_mut();
                    let next = ((cfg.sfr.peak_stars_per_tick as f32) * mult).round();
                    cfg.sfr.peak_stars_per_tick = next.clamp(50.0, 12_800.0) as u32;
                    runner.dirty_ui = true;
                }
                UiAction::AdjustFp(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.drake.f_p = ((cfg.drake.f_p + delta) * 100.0).round() * 0.01;
                    cfg.drake.f_p = cfg.drake.f_p.clamp(0.0, 1.0);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustNeScale(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.drake.n_e_scale = ((cfg.drake.n_e_scale + delta) * 100.0).round() * 0.01;
                    cfg.drake.n_e_scale = cfg.drake.n_e_scale.clamp(0.20, 2.50);
                    runner.dirty_ui = true;
                }
                UiAction::StepFl(dir) => {
                    let cfg = runner.sim.config_mut();
                    let cur = cfg.drake.f_l;
                    let step = if cur < 0.04 || (cur <= 0.05 && dir < 0) {
                        0.005
                    } else if cur < 0.20 || (cur <= 0.20 && dir < 0) {
                        0.02
                    } else {
                        0.05
                    };
                    let next = cur + (dir as f32) * step;
                    cfg.drake.f_l = (next * 1000.0).round() * 0.001;
                    cfg.drake.f_l = cfg.drake.f_l.clamp(0.0, 1.0);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustFi(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.drake.f_i = ((cfg.drake.f_i + delta) * 100.0).round() * 0.01;
                    cfg.drake.f_i = cfg.drake.f_i.clamp(0.0, 1.0);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustFc(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.drake.f_c = ((cfg.drake.f_c + delta) * 100.0).round() * 0.01;
                    cfg.drake.f_c = cfg.drake.f_c.clamp(0.0, 1.0);
                    runner.dirty_ui = true;
                }
                UiAction::StepLongevity(dir) => {
                    let cfg = runner.sim.config_mut();
                    let cur = cfg.drake.civilization_longevity_myr;
                    let step = if cur < 100.0 || (cur <= 100.0 && dir < 0) {
                        10.0
                    } else if cur < 500.0 || (cur <= 500.0 && dir < 0) {
                        50.0
                    } else {
                        100.0
                    };
                    cfg.drake.civilization_longevity_myr =
                        (cur + (dir as f32) * step).clamp(10.0, 5_000.0);
                    runner.dirty_ui = true;
                }
                UiAction::TogglePanspermiaEnabled => {
                    let cfg = runner.sim.config_mut();
                    cfg.panspermia.enabled = !cfg.panspermia.enabled;
                    runner.dirty_ui = true;
                }
                UiAction::AdjustPanspermiaReach(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.panspermia.max_reach_ly =
                        (cfg.panspermia.max_reach_ly + delta).clamp(500.0, 25_000.0);
                    runner.dirty_ui = true;
                }
                UiAction::ScalePanspermiaSpeed(mult) => {
                    let cfg = runner.sim.config_mut();
                    cfg.panspermia.speed_c = (cfg.panspermia.speed_c * mult).clamp(0.0001, 0.25);
                    runner.dirty_ui = true;
                }
                UiAction::ToggleOverwritePrimitive => {
                    let cfg = runner.sim.config_mut();
                    cfg.panspermia.allow_overwrite_primitive =
                        !cfg.panspermia.allow_overwrite_primitive;
                    runner.dirty_ui = true;
                }
                // Lab Tab 2: Solvent Windows & Galactic Hazards
                UiAction::AdjustWaterMin(delta) => {
                    let cfg = runner.sim.config_mut();
                    let max_allowed = (cfg.solvents.water_max_k - 20.0).max(200.0);
                    cfg.solvents.water_min_k =
                        (cfg.solvents.water_min_k + delta).clamp(200.0, max_allowed);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustWaterMax(delta) => {
                    let cfg = runner.sim.config_mut();
                    let min_allowed = (cfg.solvents.water_min_k + 20.0).min(480.0);
                    cfg.solvents.water_max_k =
                        (cfg.solvents.water_max_k + delta).clamp(min_allowed, 480.0);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustMethaneMin(delta) => {
                    let cfg = runner.sim.config_mut();
                    let max_allowed = (cfg.solvents.methane_max_k - 10.0).max(55.0);
                    cfg.solvents.methane_min_k =
                        (cfg.solvents.methane_min_k + delta).clamp(55.0, max_allowed);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustMethaneMax(delta) => {
                    let cfg = runner.sim.config_mut();
                    let min_allowed = (cfg.solvents.methane_min_k + 10.0).min(170.0);
                    cfg.solvents.methane_max_k =
                        (cfg.solvents.methane_max_k + delta).clamp(min_allowed, 170.0);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustSubsurfHeat(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.solvents.subsurface_min_heating =
                        ((cfg.solvents.subsurface_min_heating + delta) * 100.0).round() * 0.01;
                    cfg.solvents.subsurface_min_heating =
                        cfg.solvents.subsurface_min_heating.clamp(0.10, 0.90);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustFlareStrip(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.solvents.m_dwarf_flare_stripping =
                        ((cfg.solvents.m_dwarf_flare_stripping + delta) * 100.0).round() * 0.01;
                    cfg.solvents.m_dwarf_flare_stripping =
                        cfg.solvents.m_dwarf_flare_stripping.clamp(0.0, 0.95);
                    runner.dirty_ui = true;
                }
                UiAction::ScaleSnSteril(mult) => {
                    let cfg = runner.sim.config_mut();
                    cfg.hazards.supernova_sterilization_rate =
                        (cfg.hazards.supernova_sterilization_rate * mult).clamp(0.0005, 0.25);
                    runner.dirty_ui = true;
                }
                UiAction::AdjustBulgeHazard(delta) => {
                    let cfg = runner.sim.config_mut();
                    cfg.hazards.bulge_hazard_multiplier =
                        ((cfg.hazards.bulge_hazard_multiplier + delta) * 100.0).round() * 0.01;
                    cfg.hazards.bulge_hazard_multiplier =
                        cfg.hazards.bulge_hazard_multiplier.clamp(1.0, 5.0);
                    runner.dirty_ui = true;
                }
                UiAction::ToggleRecolonization => {
                    let cfg = runner.sim.config_mut();
                    cfg.hazards.allow_recolonization = !cfg.hazards.allow_recolonization;
                    runner.dirty_ui = true;
                }
                UiAction::RerunFromTickZero => {
                    runner.rerun_with_current_config();
                }
            }
            break;
        }
    }
}

fn handle_scrubber_drag(
    mouse: Res<ButtonInput<MouseButton>>,
    mut drag: ResMut<ScrubDragState>,
    mut runner: ResMut<SimRunner>,
    q_track: Query<&RelativeCursorPosition, With<ScrubberTrack>>,
) {
    let Ok(rel) = q_track.single() else {
        return;
    };

    if mouse.just_pressed(MouseButton::Left) && rel.cursor_over() {
        drag.dragging = true;
    }
    if !mouse.pressed(MouseButton::Left) {
        drag.dragging = false;
    }

    if drag.dragging {
        if let Some(norm) = rel.normalized {
            let u = (norm.x + 0.5).clamp(0.0, 1.0);
            let max_t = runner.sim.generated_max_tick();
            let target = (u * max_t as f32).round() as u16;
            runner.set_view_tick(target);
        }
    }
}

fn handle_galaxy_map_click(
    mouse: Res<ButtonInput<MouseButton>>,
    mut runner: ResMut<SimRunner>,
    q_map: Query<&RelativeCursorPosition, With<GalacticMapInteractive>>,
) {
    if !mouse.just_pressed(MouseButton::Left) {
        return;
    }
    let Ok(rel) = q_map.single() else {
        return;
    };
    if !rel.cursor_over() {
        return;
    }
    let Some(norm) = rel.normalized else {
        return;
    };
    if runner.map_markers.is_empty() {
        return;
    }

    let disk_r = runner.sim.config().galaxy.disk_radius_ly.max(1.0);
    let click_x = norm.x * 2.0 * disk_r;
    let click_y = -norm.y * 2.0 * disk_r;

    let mut best_idx: Option<u32> = None;
    let mut best_d2 = f32::MAX;
    for m in &runner.map_markers {
        let dx = m.position_ly[0] - click_x;
        let dy = m.position_ly[1] - click_y;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = Some(m.star_index);
        }
    }

    let max_pick = (disk_r * 0.16) * (disk_r * 0.16);
    if best_d2 <= max_pick {
        if let Some(star_idx) = best_idx {
            runner.select_star(star_idx);
            runner.dirty_galaxy_3d = true;
        }
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn sync_ui_widgets(
    mut runner: ResMut<SimRunner>,
    mut q_texts: Query<(&UiTextSlot, &mut Text, &mut TextColor)>,
    mut q_panel_nodes: Query<
        (&UiPanelNode, &mut Node),
        (
            Without<GlossaryRowSlot>,
            Without<FocusPlanetBtn>,
            Without<InspectorPlanetSlot>,
        ),
    >,
    mut q_glossary_rows: Query<
        (&GlossaryRowSlot, &Hovered, &mut Node, &mut BackgroundColor, &mut BorderColor),
        (
            Without<UiPanelNode>,
            Without<FocusPlanetBtn>,
            Without<InspectorPlanetSlot>,
        ),
    >,
    mut q_focus_planets: Query<
        (&FocusPlanetBtn, &mut Node),
        (
            Without<UiPanelNode>,
            Without<GlossaryRowSlot>,
            Without<InspectorPlanetSlot>,
        ),
    >,
    mut q_inspector_planets: Query<
        (&InspectorPlanetSlot, &Hovered, &mut Node, &mut BackgroundColor),
        (
            Without<UiPanelNode>,
            Without<GlossaryRowSlot>,
            Without<FocusPlanetBtn>,
        ),
    >,
    mut q_action_btns: Query<
        (&UiAction, &Hovered, &mut BackgroundColor),
        (Without<GlossaryRowSlot>, Without<InspectorPlanetSlot>),
    >,
) {
    if !runner.dirty_ui {
        return;
    }
    runner.dirty_ui = false;

    let view_tick = runner.view_tick;
    let max_tick = runner.sim.generated_max_tick();
    let view_gyr = runner.sim.tick_to_gyr(view_tick);
    let max_gyr = runner.sim.tick_to_gyr(max_tick);
    let active_summary = runner.active_filter_summary();
    let drake_snap = runner.sim.drake_snapshot(view_tick);
    let chart_peak = chart_max_for_runner(&runner) as u64;
    let has_baseline = runner.pinned_baseline.is_some();
    let cfg = runner.sim.config();

    // 0. Unified panel visibility & scrubber fill update
    let has_donor = runner
        .expanded_system
        .as_ref()
        .and_then(|s| s.panspermia_donor.as_ref())
        .is_some();
    let scrub_frac = if max_tick > 0 {
        (view_tick as f32 / max_tick as f32) * 100.0
    } else {
        100.0
    };
    for (panel, mut node) in &mut q_panel_nodes {
        match *panel {
            UiPanelNode::ScrubberFill => {
                node.width = Val::Percent(scrub_frac.clamp(0.5, 100.0));
            }
            UiPanelNode::TuningDrawer => {
                node.display = if runner.tuning_open { Display::Flex } else { Display::None };
            }
            UiPanelNode::LabDrakeSection => {
                node.display = if runner.lab_tab == LabTab::DrakePanspermia {
                    Display::Flex
                } else {
                    Display::None
                };
            }
            UiPanelNode::LabSolventSection => {
                node.display = if runner.lab_tab == LabTab::SolventsHazards {
                    Display::Flex
                } else {
                    Display::None
                };
            }
            UiPanelNode::SystemFocusRow => {
                node.display = if runner.viewport_mode == ViewportMode::System3D {
                    Display::Flex
                } else {
                    Display::None
                };
            }
            UiPanelNode::DonorJumpBtn => {
                node.display = if has_donor { Display::Flex } else { Display::None };
            }
        }
    }

    // 1. Update all dynamic text slots in a single pass
    for (slot, mut text, mut tcolor) in &mut q_texts {
        match *slot {
            UiTextSlot::TopStatus => {
                let mode_tag = if runner.follow_live { "LIVE" } else { "SCRUB" };
                let export_suffix = runner
                    .export_status
                    .as_ref()
                    .map(|s| format!(" | {s}"))
                    .unwrap_or_default();
                text.0 = format!(
                    "[{}] Seed {} | {:.2}/{:.2} Gyr (T {}/{}) | {}{}",
                    mode_tag,
                    runner.seed_value,
                    view_gyr,
                    max_gyr,
                    view_tick,
                    max_tick,
                    runner.preset.label(),
                    export_suffix
                );
            }
            UiTextSlot::PlayBtn => {
                text.0 = match runner.speed {
                    PlaybackSpeed::Paused => "Play".into(),
                    PlaybackSpeed::Normal | PlaybackSpeed::Fast => "Pause".into(),
                };
            }
            UiTextSlot::FastBtn => {
                text.0 = match runner.speed {
                    PlaybackSpeed::Fast => "Fast!".into(),
                    _ => "1x".into(),
                };
            }
            UiTextSlot::MapCount => {
                text.0 = format!(
                    "{} matches ({} shown)",
                    runner.map_total_matches,
                    runner.map_markers.len()
                );
            }
            UiTextSlot::SolventModeBtn => {
                text.0 = if runner.query.require_all_solvents {
                    "All".into()
                } else {
                    "Any".into()
                };
            }
            UiTextSlot::ActiveFilterSummary => {
                text.0 = active_summary.clone();
            }
            UiTextSlot::GlossaryHeader => {
                let total = runner.glossary_result.total_matches;
                let page = (runner.query.offset / GLOSSARY_PAGE_SIZE) + 1;
                let pages = total.div_ceil(GLOSSARY_PAGE_SIZE).max(1);
                text.0 = format!("STAR SYSTEMS ({total}) · Page {page}/{pages}");
            }
            UiTextSlot::GlossaryRow(idx) => {
                if let Some(entry) = runner.glossary_result.entries.get(idx) {
                    let orig_tag = match entry.origin_at_tick {
                        OriginType::None => "",
                        OriginType::Abiogenesis => " · ABIO",
                        OriginType::Panspermia => " · PANSP",
                    };
                    let sf_tag = if entry.is_spacefaring_at_tick { " *SF*" } else { "" };
                    let mut solv = Vec::new();
                    if entry.solvent_flags.has_water() {
                        solv.push("H2O");
                    }
                    if entry.solvent_flags.has_methane() {
                        solv.push("CH4");
                    }
                    if entry.solvent_flags.has_subsurface() {
                        solv.push("Brine");
                    }
                    let solv_str = if solv.is_empty() {
                        "-".to_string()
                    } else {
                        solv.join("/")
                    };
                    text.0 = format!(
                        "{} · {} · {} · {}{}{}",
                        sim_core::format_star_designation(entry.star_id),
                        entry.spectral_class.letter(),
                        planet_bucket_label(entry.planet_count_bucket),
                        solv_str,
                        orig_tag,
                        sf_tag
                    );
                } else {
                    text.0.clear();
                }
            }
            UiTextSlot::ScrubberTelemetry => {
                if let Some(s) = runner.sim.summary_at(view_tick) {
                    text.0 = format!(
                        "Living: {} (Born {}, Dead {}) | Mean Z: {:.2} Z_sun | SNe: {} | Hab: {}\nActive Life -> Abiogenesis: {} (cum {}) | Panspermia: {} (cum {}) | Spacefaring: {}",
                        s.living_stars,
                        s.total_stars_born,
                        s.dead_stars,
                        s.mean_metallicity,
                        s.supernovae_this_tick,
                        s.habitable_living_stars,
                        s.active_abiogenesis_stars,
                        s.cumulative_abiogenesis_stars,
                        s.active_panspermia_stars,
                        s.cumulative_panspermia_stars,
                        s.active_spacefaring_stars
                    );
                }
            }
            UiTextSlot::PinAbBtn => {
                text.0 = if has_baseline { "Clr A/B".into() } else { "Pin A/B".into() };
            }
            UiTextSlot::ChartLegend(idx) => {
                let labels = match runner.chart_mode {
                    ChartMode::ActiveLife => ["ABIO", "PANSP", "SF"],
                    ChartMode::CumulativeLife => ["CUM ABIO", "CUM PANSP", "CUM SF"],
                    ChartMode::Solvents => ["WATER", "METHANE", "BRINE"],
                    ChartMode::Astro => ["mZ_sun", "SFR/tick", "SNe x10"],
                };
                let cols = chart_colors(runner.chart_mode);
                let i = idx.min(2);
                text.0 = labels[i].into();
                let [r, g, b] = cols[i];
                tcolor.0 = Color::srgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
            }
            UiTextSlot::ChartScale => {
                if let Some(pin) = &runner.pinned_baseline {
                    text.0 = format!("Peak: {chart_peak} (vs {})", pin.label);
                } else {
                    text.0 = format!("Peak: {chart_peak}");
                }
            }
            UiTextSlot::DistanceReadout => {
                if runner.viewport_mode == ViewportMode::Galaxy3D {
                    let sel_str = runner
                        .expanded_system
                        .as_ref()
                        .map(|s| format!("Selected: {} ({})", s.star.designation, s.star.spectral_label))
                        .unwrap_or_else(|| "None".into());
                    text.0 = format!(
                        "Galaxy 3D ({} stars plotted) | {sel_str} | Click star to select, click again or press G to inspect",
                        runner.map_markers.len().min(900)
                    );
                } else if let Some(sys) = &runner.expanded_system {
                    let mode_str = match runner.view_mode {
                        ViewMode::Representative => "Representative Lineup",
                        ViewMode::TrueScale => "True-Scale Floating Origin",
                    };
                    match runner.focus_target {
                        FocusTarget::Star => {
                            text.0 = format!(
                                "{} | Focus: {} ({}) | R = {:.0} km | Dist to Star: 0.00 AU",
                                mode_str,
                                sys.star.designation,
                                sys.star.spectral_label,
                                sys.star.radius_km
                            );
                        }
                        FocusTarget::Planet(pi) => {
                            if let Some(p) = sys.planets.get(pi) {
                                let light_min = p.semi_major_axis_km / 17_987_547.48;
                                let m_str = if p.moons.is_empty() {
                                    String::new()
                                } else {
                                    format!(" | {} moons", p.moons.len())
                                };
                                text.0 = format!(
                                    "{} | Focus: {} {} | {:.3} AU | {:.2e} km | {:.2} lt-min | R = {:.0} km{}",
                                    mode_str,
                                    sys.star.designation,
                                    p.designation,
                                    p.semi_major_axis_au,
                                    p.semi_major_axis_km,
                                    light_min,
                                    p.radius_km,
                                    m_str
                                );
                            }
                        }
                        FocusTarget::Moon(pi, mi) => {
                            if let Some(p) = sys.planets.get(pi) {
                                if let Some(m) = p.moons.get(mi) {
                                    let m_cls = match m.class {
                                        MoonClass::Rocky => "Rocky",
                                        MoonClass::Ice => "Ice",
                                        MoonClass::Volcanic => "Volcanic",
                                        MoonClass::Ocean => "Ocean",
                                        MoonClass::HazyMethane => "Methane",
                                    };
                                    let bio = match m.biosphere_origin {
                                        OriginType::None => "",
                                        OriginType::Abiogenesis => " [ABIO]",
                                        OriginType::Panspermia => " [PANSP]",
                                    };
                                    text.0 = format!(
                                        "{} | Moon {}-{} ({}) | {:.0} km from {} | R = {:.0} km | {:.0} K{}",
                                        mode_str,
                                        p.designation,
                                        m.designation,
                                        m_cls,
                                        m.orbit_radius_km,
                                        p.designation,
                                        m.radius_km,
                                        m.surface_temp_k,
                                        bio
                                    );
                                }
                            }
                        }
                    }
                } else {
                    text.0 = "Select a star from the Glossary or Galactic Map".into();
                }
            }
            UiTextSlot::InspectorStarHeader => {
                if let Some(sys) = &runner.expanded_system {
                    let life_str = match sys.origin_at_tick {
                        OriginType::None => "Lifeless",
                        OriginType::Abiogenesis => "Abiogenesis",
                        OriginType::Panspermia => "Panspermia",
                    };
                    let sf_str = if sys.is_spacefaring_at_tick { " [SPACEFARING]" } else { "" };
                    text.0 = format!(
                        "{} ({}) - {}{}",
                        sys.star.designation, sys.star.spectral_label, life_str, sf_str
                    );
                } else {
                    text.0 = "NO STAR SELECTED".into();
                }
            }
            UiTextSlot::InspectorDonorBtn => {
                if let Some(d) = runner
                    .expanded_system
                    .as_ref()
                    .and_then(|s| s.panspermia_donor.as_ref())
                {
                    text.0 = format!(
                        "Seeded by {} ({:.0} ly @ {:.2} Gyr) -> Jump",
                        d.donor_designation, d.distance_ly, d.seeded_gyr
                    );
                } else {
                    text.0.clear();
                }
            }
            UiTextSlot::InspectorStarDetails => {
                if let Some(sys) = &runner.expanded_system {
                    let st = &sys.star;
                    let comp = &st.composition;
                    let hz = &sys.habitable_zones;
                    let stage = match st.lifecycle {
                        LifecycleStage::MainSequence => "Main Sequence".to_string(),
                        LifecycleStage::RedGiant => "Red Giant (RGB)".to_string(),
                        LifecycleStage::Remnant(r) => format!("Remnant ({r:?})"),
                    };
                    let seeded_line = if sys.seeded_children_count > 0 {
                        format!("\nPanspermia Donor: seeded {} worlds", sys.seeded_children_count)
                    } else {
                        String::new()
                    };
                    text.0 = format!(
                        "Stage: {stage} | Region: {:?}\nPos: ({:.0}, {:.0}, {:.0}) ly\nMass: {:.2} M_sun | Lum: {:.3} L_sun | Teff: {:.0} K\nRadius: {:.2} R_sun ({:.0} km)\nAge: {:.2} / {:.2} Gyr | [Fe/H]: {:+.2} ({:.2} Z_sun)\nComp: H {:.1}% He {:.1}% O {:.2}% C {:.2}% Fe {:.2}%\nHZ H2O: {:.2}-{:.2} AU | CH4: {:.2}-{:.2} AU | Frost: {:.2} AU{seeded_line}",
                        st.region,
                        st.position_ly[0],
                        st.position_ly[1],
                        st.position_ly[2],
                        st.mass_solar,
                        st.luminosity_solar,
                        st.effective_temp_k,
                        st.radius_solar,
                        st.radius_km,
                        st.age_gyr,
                        st.lifetime_gyr,
                        comp.fe_h,
                        comp.metallicity_solar,
                        comp.hydrogen * 100.0,
                        comp.helium * 100.0,
                        comp.oxygen * 100.0,
                        comp.carbon * 100.0,
                        comp.iron * 100.0,
                        hz.water_inner_au,
                        hz.water_outer_au,
                        hz.methane_inner_au,
                        hz.methane_outer_au,
                        hz.subsurface_frost_line_au,
                    );
                } else {
                    text.0 = "Click a star on the galactic map or glossary to materialize its planetary system.".into();
                }
            }
            UiTextSlot::InspectorPlanet(idx) => {
                if let Some(p) = runner.expanded_system.as_ref().and_then(|s| s.planets.get(idx)) {
                    let cls_short = match p.class {
                        PlanetClass::Rocky => "Rocky",
                        PlanetClass::SuperEarth => "Super-E",
                        PlanetClass::OceanWorld => "Ocean",
                        PlanetClass::IceWorld => "Ice",
                        PlanetClass::SubNeptune => "Sub-Nep",
                        PlanetClass::GasGiant => "Giant",
                    };
                    let mut solv = String::new();
                    if p.solvent_flags.has_water() {
                        solv.push_str("H2O ");
                    }
                    if p.solvent_flags.has_methane() {
                        solv.push_str("CH4 ");
                    }
                    if p.solvent_flags.has_subsurface() {
                        solv.push_str("Brine ");
                    }
                    let bio = match p.biosphere_origin {
                        OriginType::None => "",
                        OriginType::Abiogenesis => "[ABIO]",
                        OriginType::Panspermia => "[PANSP]",
                    };
                    let sf = if p.is_spacefaring_home { " *SF*" } else { "" };
                    let moon_tag = if p.moons.is_empty() {
                        String::new()
                    } else {
                        let moon_life = p.moons.iter().any(|m| !matches!(m.biosphere_origin, OriginType::None));
                        let moon_hab = p.moons.iter().any(|m| !m.solvent_flags.is_empty());
                        if moon_life {
                            format!(" +{}m[LIFE]", p.moons.len())
                        } else if moon_hab {
                            format!(" +{}m[HZ]", p.moons.len())
                        } else {
                            format!(" +{}m", p.moons.len())
                        }
                    };
                    text.0 = format!(
                        "{} ({}) {:.2} AU | {:.1} R_e | {:.0} K | {}{}{}{}",
                        p.designation,
                        cls_short,
                        p.semi_major_axis_au,
                        p.radius_earth,
                        p.surface_temp_k,
                        solv,
                        bio,
                        sf,
                        moon_tag
                    );
                } else {
                    text.0.clear();
                }
            }
            // Live 7-Factor Drake & Panspermia tuning readout slots (Tab 1)
            UiTextSlot::TuneDrakeSummary => {
                text.0 = format!(
                    "N_Drake = R*·f_p·n_e·f_l·f_i·f_c·L = {:.1}  |  Sim Active N = {} ({:.2}x)\nRealized @ T{}: R*={:.0}/Gyr · f_p={:.2} · n_e={:.2} · L={:.2} Gyr",
                    drake_snap.n_drake_analytical,
                    drake_snap.n_simulated_active,
                    drake_snap.amplification_ratio,
                    drake_snap.view_tick,
                    drake_snap.r_star_per_gyr,
                    drake_snap.f_p_realized,
                    drake_snap.n_e_realized,
                    drake_snap.longevity_gyr
                );
            }
            UiTextSlot::TuneSfrVal => {
                text.0 = format!("{}", cfg.sfr.peak_stars_per_tick);
            }
            UiTextSlot::TuneFpVal => {
                text.0 = format!("{:.2}", cfg.drake.f_p);
            }
            UiTextSlot::TuneNeVal => {
                text.0 = format!("{:.2}x", cfg.drake.n_e_scale);
            }
            UiTextSlot::TuneFlVal => {
                text.0 = format!("{:.3}", cfg.drake.f_l);
            }
            UiTextSlot::TuneFiVal => {
                text.0 = format!("{:.2}", cfg.drake.f_i);
            }
            UiTextSlot::TuneFcVal => {
                text.0 = format!("{:.2}", cfg.drake.f_c);
            }
            UiTextSlot::TuneLongevityVal => {
                text.0 = format!("{:.0} Myr", cfg.drake.civilization_longevity_myr);
            }
            UiTextSlot::TunePanspToggle => {
                text.0 = if cfg.panspermia.enabled { "ON".into() } else { "OFF".into() };
            }
            UiTextSlot::TuneReachVal => {
                text.0 = format!("{:.0} ly", cfg.panspermia.max_reach_ly);
            }
            UiTextSlot::TuneSpeedVal => {
                text.0 = format!("{:.4} c", cfg.panspermia.speed_c);
            }
            UiTextSlot::TuneOverwriteToggle => {
                text.0 = if cfg.panspermia.allow_overwrite_primitive {
                    "ON".into()
                } else {
                    "OFF".into()
                };
            }
            // Solvent & Galactic Hazard tuning readout slots (Tab 2)
            UiTextSlot::TuneWaterMinVal => {
                text.0 = format!("{:.0} K", cfg.solvents.water_min_k);
            }
            UiTextSlot::TuneWaterMaxVal => {
                text.0 = format!("{:.0} K", cfg.solvents.water_max_k);
            }
            UiTextSlot::TuneMethaneMinVal => {
                text.0 = format!("{:.0} K", cfg.solvents.methane_min_k);
            }
            UiTextSlot::TuneMethaneMaxVal => {
                text.0 = format!("{:.0} K", cfg.solvents.methane_max_k);
            }
            UiTextSlot::TuneSubsurfHeatVal => {
                text.0 = format!("{:.2}", cfg.solvents.subsurface_min_heating);
            }
            UiTextSlot::TuneFlareStripVal => {
                text.0 = format!("{:.2}", cfg.solvents.m_dwarf_flare_stripping);
            }
            UiTextSlot::TuneSnSterilVal => {
                text.0 = format!("{:.4}", cfg.hazards.supernova_sterilization_rate);
            }
            UiTextSlot::TuneBulgeHazardVal => {
                text.0 = format!("{:.2}x", cfg.hazards.bulge_hazard_multiplier);
            }
            UiTextSlot::TuneRecolonizeToggle => {
                text.0 = if cfg.hazards.allow_recolonization {
                    "ON".into()
                } else {
                    "OFF".into()
                };
            }
        }
    }

    // 2. Glossary row visibility, highlights, and origin-colored left accent stripe
    for (slot_comp, hovered, mut node, mut bg, mut border) in &mut q_glossary_rows {
        if let Some(entry) = runner.glossary_result.entries.get(slot_comp.0) {
            node.display = Display::Flex;
            let selected = runner.selected_star_index == Some(entry.star_index);
            *bg = BackgroundColor(if hovered.get() {
                COL_BTN_HOVER
            } else if selected {
                COL_BTN_ACTIVE
            } else {
                COL_CARD_BG
            });
            let accent = if entry.is_spacefaring_at_tick {
                COL_GOLD
            } else {
                match entry.origin_at_tick {
                    OriginType::Abiogenesis => COL_EMERALD,
                    OriginType::Panspermia => COL_MAGENTA,
                    OriginType::None => COL_BORDER,
                }
            };
            border.left = accent;
            border.top = COL_BORDER;
            border.right = COL_BORDER;
            border.bottom = COL_BORDER;
        } else {
            node.display = Display::None;
        }
    }

    // 3. Focus planet buttons & inspector planet card visibility
    let planet_count = runner
        .expanded_system
        .as_ref()
        .map(|s| s.planets.len())
        .unwrap_or(0);

    for (btn, mut node) in &mut q_focus_planets {
        node.display = if btn.0 < planet_count {
            Display::Flex
        } else {
            Display::None
        };
    }

    for (slot, hovered, mut node, mut bg) in &mut q_inspector_planets {
        if slot.0 < planet_count {
            node.display = Display::Flex;
            let focused = matches!(
                runner.focus_target,
                FocusTarget::Planet(pi) | FocusTarget::Moon(pi, _) if pi == slot.0
            );
            *bg = BackgroundColor(if hovered.get() {
                COL_BTN_HOVER
            } else if focused {
                COL_BTN_ACTIVE
            } else {
                COL_CARD_BG
            });
        } else {
            node.display = Display::None;
        }
    }

    // 4. Highlight active toggle / segmented filter buttons
    let all_spectral = (runner.query.spectral_mask & 0x7F) == 0x7F;
    let bio_mode = runner.biosphere_mode();
    let planet_filter = runner.planet_count_filter();
    let z_filter = runner.metallicity_filter();
    let reg_choice = runner.region_choice();

    for (action, hovered, mut bg) in &mut q_action_btns {
        if hovered.get() {
            *bg = BackgroundColor(COL_BTN_HOVER);
            continue;
        }
        let active_col = match *action {
            UiAction::SetPreset(p) if runner.preset == p => Some(COL_BTN_ACTIVE),
            UiAction::ToggleTuningDrawer if runner.tuning_open => Some(COL_BTN_ACTIVE),
            UiAction::TogglePinBaseline if has_baseline => Some(COL_BTN_AMBER),
            UiAction::TogglePlay if !matches!(runner.speed, PlaybackSpeed::Paused) => {
                Some(COL_BTN_EMERALD)
            }
            UiAction::ToggleFast if matches!(runner.speed, PlaybackSpeed::Fast) => {
                Some(COL_BTN_MAGENTA)
            }
            UiAction::SnapLive if runner.follow_live => Some(COL_BTN_ACTIVE),

            // Spectral class pills: when All is selected, highlight "All" (not all 7 letters)
            // so solo-clicking a letter visually lights up ONLY the selected classes!
            UiAction::AllSpectral if all_spectral => Some(COL_BTN_ACTIVE),
            UiAction::ClickSpectral(c)
                if !all_spectral && (runner.query.spectral_mask & c.bit()) != 0 =>
            {
                Some(COL_BTN_ACTIVE)
            }

            // Segmented biosphere filter
            UiAction::SetBiosphere(m) if m == bio_mode => match m {
                BiosphereMode::Abiogenesis => Some(COL_BTN_EMERALD),
                BiosphereMode::Panspermia => Some(COL_BTN_MAGENTA),
                BiosphereMode::Spacefaring => Some(COL_BTN_AMBER),
                BiosphereMode::Sterilized => Some(COL_BTN_RED),
                _ => Some(COL_BTN_ACTIVE),
            },

            // Solvent filter pills with distinct solvent colors
            UiAction::ToggleSolvent(SolventFlags::WATER)
                if runner.query.solvent_mask.has_water() =>
            {
                Some(COL_BTN_ACTIVE)
            }
            UiAction::ToggleSolvent(SolventFlags::METHANE)
                if runner.query.solvent_mask.has_methane() =>
            {
                Some(COL_BTN_AMBER)
            }
            UiAction::ToggleSolvent(SolventFlags::SUBSURFACE)
                if runner.query.solvent_mask.has_subsurface() =>
            {
                Some(COL_BTN_VIOLET)
            }
            UiAction::ToggleSolventMatchAll if runner.query.require_all_solvents => {
                Some(COL_BTN_ACTIVE)
            }

            // Planets, Metallicity, Region, Sort, Chart Mode segmented controls
            UiAction::SetPlanetFilter(pf) if pf == planet_filter => Some(COL_BTN_ACTIVE),
            UiAction::SetMetallicityFilter(zf) if zf == z_filter => Some(COL_BTN_ACTIVE),
            UiAction::SetRegion(r) if r == reg_choice => Some(COL_BTN_ACTIVE),
            UiAction::SetGlossarySort(s) if s == runner.query.sort => Some(COL_BTN_ACTIVE),
            UiAction::SetChartMode(m) if m == runner.chart_mode => Some(COL_BTN_ACTIVE),

            // Lab tabs & tuning toggles
            UiAction::SetLabTab(t) if t == runner.lab_tab => Some(COL_BTN_ACTIVE),
            UiAction::TogglePanspermiaEnabled if cfg.panspermia.enabled => Some(COL_BTN_EMERALD),
            UiAction::ToggleOverwritePrimitive if cfg.panspermia.allow_overwrite_primitive => {
                Some(COL_BTN_MAGENTA)
            }
            UiAction::ToggleRecolonization if cfg.hazards.allow_recolonization => {
                Some(COL_BTN_EMERALD)
            }

            // 3D viewport, motion, labels & map toggles
            UiAction::SetViewportMode(ViewportMode::System3D)
                if runner.viewport_mode == ViewportMode::System3D =>
            {
                Some(COL_BTN_ACTIVE)
            }
            UiAction::SetViewportMode(ViewportMode::Galaxy3D)
                if runner.viewport_mode == ViewportMode::Galaxy3D =>
            {
                Some(COL_BTN_MAGENTA)
            }
            UiAction::ToggleOrbitMotion if runner.orbit_motion => Some(COL_BTN_EMERALD),
            UiAction::Toggle3dLabels if runner.show_3d_labels => Some(COL_BTN_ACTIVE),
            UiAction::TogglePanspermiaOverlay if runner.show_panspermia_overlay => {
                Some(COL_BTN_MAGENTA)
            }
            UiAction::JumpToDonor => Some(COL_BTN_MAGENTA),
            UiAction::SetViewMode(m)
                if runner.viewport_mode == ViewportMode::System3D && runner.view_mode == m =>
            {
                Some(COL_BTN_ACTIVE)
            }
            UiAction::FocusBody(f) if runner.focus_target == f => Some(COL_BTN_ACTIVE),
            _ => None,
        };
        *bg = BackgroundColor(active_col.unwrap_or(COL_BTN));
    }
}
