//! **Solari's lighting denoised without DLSS Ray Reconstruction** (place-99, 2026-12-18; `denoise.wesl` says how).
//!
//! Put [`SolariDenoise`] on a camera with [`super::SolariLighting`] and no Ray Reconstruction: after Solari lights the
//! view, its lighting is accumulated over frames and filtered across the screen, edge-aware, before anything else is
//! drawn on it.

use super::node::solari_lighting;
use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_camera::{Camera, MainPassResolutionOverride};
use bevy_core_pipeline::{
    core_3d::main_opaque_pass_3d,
    prepass::ViewPrepassTextures,
    schedule::{Core3d, Core3dSystems},
};
use bevy_ecs::{prelude::*, system::Commands};
use bevy_math::UVec2;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        binding_types::{texture_2d, texture_depth_2d, texture_storage_2d, uniform_buffer},
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
        PipelineCache, ShaderStages, StorageTextureAccess, TextureDescriptor, TextureDimension,
        TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    sync_world::RenderEntity,
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
    ExtractSchedule, MainWorld, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::ShaderDefVal;
use bevy_utils::default;

/// Denoise this camera's Solari lighting (see the module). For a camera without DLSS Ray Reconstruction, which does its
/// own.
#[derive(Component, Reflect, Clone, Default)]
#[reflect(Component, Default, Clone)]
pub struct SolariDenoise;

/// The steps between an à-trous pass's taps, in order; the last writes the view.
const STEPS: [u32; 5] = [1, 2, 4, 8, 16];

pub(super) fn add(app: &mut bevy_app::App) {
    bevy_asset::embedded_asset!(app, "denoise.wesl");
    app.sub_app_mut(RenderApp)
        .add_systems(RenderStartup, init_denoise_pipelines)
        .add_systems(ExtractSchedule, extract_denoise)
        .add_systems(Render, prepare_denoise.in_set(RenderSystems::PrepareResources))
        .add_systems(
            Core3d,
            solari_denoise
                .after(solari_lighting)
                .before(main_opaque_pass_3d)
                .in_set(Core3dSystems::MainPass),
        );
}

fn extract_denoise(mut main_world: ResMut<MainWorld>, mut commands: Commands) {
    let mut cameras = main_world.query::<(RenderEntity, &Camera, Has<SolariDenoise>, Has<super::SolariLighting>)>();
    static SEEN: std::sync::Mutex<Vec<(bool, bool, bool)>> = std::sync::Mutex::new(Vec::new());
    for (entity, camera, denoise, lit) in cameras.iter(&main_world) {
        if let Ok(mut seen) = SEEN.lock()
            && !seen.contains(&(denoise, lit, camera.is_active))
            && seen.len() < 16
        {
            seen.push((denoise, lit, camera.is_active));
            tracing::warn!("solari denoise: a camera (denoise {denoise}, solari {lit}, active {})", camera.is_active);
        }
        let Ok(mut e) = commands.get_entity(entity) else { continue };
        if denoise && lit && camera.is_active {
            e.insert(SolariDenoise);
        } else {
            e.remove::<(SolariDenoise, DenoiseTextures)>();
        }
    }
}

#[derive(Resource)]
struct DenoisePipelines {
    layout: BindGroupLayoutDescriptor,
    temporal: CachedComputePipelineId,
    atrous: [CachedComputePipelineId; 5],
}

fn init_denoise_pipelines(mut commands: Commands, pipeline_cache: Res<PipelineCache>, asset_server: Res<AssetServer>) {
    let layout = BindGroupLayoutDescriptor::new(
        "solari_denoise_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
                texture_2d(TextureSampleType::Uint),
                texture_depth_2d(),
                texture_2d(TextureSampleType::Float { filterable: false }),
                uniform_buffer::<ViewUniform>(true),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::WriteOnly),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
        ),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "denoise.wesl");
    let pipeline = |label: &'static str, entry: &'static str, defs: Vec<ShaderDefVal>| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            shader_defs: defs,
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let temporal = pipeline("solari_denoise_temporal", "temporal", vec![ShaderDefVal::UInt("STEP".into(), 1)]);
    let atrous = STEPS.map(|step| {
        let mut defs = vec![ShaderDefVal::UInt("STEP".into(), step)];
        if step == STEPS[STEPS.len() - 1] {
            defs.push("FINAL".into());
        }
        pipeline("solari_denoise_atrous", "atrous", defs)
    });
    commands.insert_resource(DenoisePipelines { layout, temporal, atrous });
}

/// A view's history (its lighting so far, and its luminance's moments with the depth and normal they were of), two of
/// each to read last frame's and write this one's, and two to filter between.
#[derive(Component)]
struct DenoiseTextures {
    size: UVec2,
    history: [TextureView; 2],
    moments: [TextureView; 2],
    filter: [TextureView; 2],
    /// Which of each pair is this frame's to write.
    flip: usize,
}

fn prepare_denoise(
    mut views: Query<(Entity, &ExtractedCamera, Option<&MainPassResolutionOverride>, Option<&mut DenoiseTextures>), With<SolariDenoise>>,
    device: Res<RenderDevice>,
    mut commands: Commands,
) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    for (entity, camera, over, textures) in &mut views {
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!("solari denoise: a view to denoise, {:?}", camera.physical_viewport_size);
        }
        let Some(mut size) = camera.physical_viewport_size else { continue };
        if let Some(MainPassResolutionOverride(o)) = over {
            size = *o;
        }
        if let Some(mut t) = textures {
            if t.size == size {
                t.flip ^= 1;
                continue;
            }
        }
        let make = |label: &'static str, format: TextureFormat| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default())
        };
        commands.entity(entity).insert(DenoiseTextures {
            size,
            history: [make("solari_denoise_history_a", TextureFormat::Rgba16Float), make("solari_denoise_history_b", TextureFormat::Rgba16Float)],
            moments: [make("solari_denoise_moments_a", TextureFormat::Rgba32Float), make("solari_denoise_moments_b", TextureFormat::Rgba32Float)],
            filter: [make("solari_denoise_filter_a", TextureFormat::Rgba16Float), make("solari_denoise_filter_b", TextureFormat::Rgba16Float)],
            flip: 0,
        });
    }
}

fn solari_denoise(
    view: ViewQuery<(&DenoiseTextures, &ViewTarget, &ViewPrepassTextures, &ViewUniformOffset), With<SolariDenoise>>,
    pipelines: Option<Res<DenoisePipelines>>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (t, target, prepass, offset) = view.into_inner();
    let Some(pipelines) = pipelines else { return };
    // Once each: why it did not run, if it did not (the pipelines compile in the background).
    static SAID: [std::sync::atomic::AtomicBool; 3] = [const { std::sync::atomic::AtomicBool::new(false) }; 3];
    let say = |i: usize, what: &str| {
        if !SAID[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!("solari denoise: {what}");
        }
    };
    if let bevy_render::render_resource::CachedPipelineState::Err(e) = pipeline_cache.get_compute_pipeline_state(pipelines.temporal) {
        say(0, &format!("the temporal pass did not compile: {e}"));
    }
    let (Some(temporal), Some(gbuffer), Some(depth), Some(motion), Some(view_binding)) = (
        pipeline_cache.get_compute_pipeline(pipelines.temporal),
        prepass.deferred_view(),
        prepass.depth_only_view(),
        prepass.motion_vectors_view(),
        view_uniforms.uniforms.binding(),
    ) else {
        say(1, "missing a pipeline or a prepass texture");
        return;
    };
    let mut atrous = Vec::with_capacity(STEPS.len());
    for id in pipelines.atrous {
        let Some(p) = pipeline_cache.get_compute_pipeline(id) else {
            if let bevy_render::render_resource::CachedPipelineState::Err(e) = pipeline_cache.get_compute_pipeline_state(id) {
                say(1, &format!("a filter pass did not compile: {e}"));
            }
            return;
        };
        atrous.push(p);
    }
    say(2, "running");
    tracing::trace!("solari denoise: running");
    let output = target.get_unsampled_color_attachment().view;
    let (now, was) = (t.flip, t.flip ^ 1);
    // Filtering from `filter[from]` into the other.
    let bind = |from: usize| -> BindGroup {
        device.create_bind_group(
            "solari_denoise_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipelines.layout),
            &BindGroupEntries::sequential((
                output,
                gbuffer,
                depth,
                motion,
                view_binding.clone(),
                &t.history[was],
                &t.history[now],
                &t.moments[was],
                &t.moments[now],
                &t.filter[from],
                &t.filter[from ^ 1],
            )),
        )
    };
    // The temporal pass writes filter 0; the passes after go 0 → 1 → 0 → 1 → 0, the last into the view.
    let groups = [bind(1), bind(0)];
    let (dx, dy) = (t.size.x.div_ceil(8), t.size.y.div_ceil(8));
    let mut pass = ctx.command_encoder().begin_compute_pass(&ComputePassDescriptor { label: Some("solari_denoise"), timestamp_writes: None });
    pass.set_pipeline(temporal);
    pass.set_bind_group(0, &groups[0], &[offset.offset]);
    pass.dispatch_workgroups(dx, dy, 1);
    for (i, p) in atrous.into_iter().enumerate() {
        pass.set_pipeline(p);
        pass.set_bind_group(0, &groups[1 - (i % 2)], &[offset.offset]);
        pass.dispatch_workgroups(dx, dy, 1);
    }
}
