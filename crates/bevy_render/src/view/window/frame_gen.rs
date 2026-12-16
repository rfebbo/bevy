//! place-99: **frame generation's presenting.**
//!
//! While [`FrameGeneration::enabled`], the primary window's cameras draw not into the swap chain but into one of two
//! textures of its size ([`FrameGenBackbuffers`]), in turn, so the frame before is kept for an interpolator to read
//! (wgpu holds one acquired swap-chain image at a time, so the real frame cannot be drawn into the swap chain and an
//! in-between one presented ahead of it). The game, in the render graph after every camera, may put an in-between frame
//! in [`GeneratedFrame`]; at present time it is drawn into the swap chain and presented, and half a frame later the real
//! one is. With no in-between frame, the real one is presented at once.

use super::{ExtractedWindow, SurfaceData};
use crate::{
    render_resource::{Texture, TextureView},
    renderer::{RenderDevice, RenderQueue},
};
use bevy_ecs::prelude::*;
use bevy_log::warn;
use bevy_platform::time::Instant;
use core::time::Duration;
use wgpu::{TextureFormat, TextureUsages};

/// Whether frames are generated. Set in the render world by the game (extracted from its settings).
#[derive(Resource, Default, Clone, Debug)]
pub struct FrameGeneration {
    pub enabled: bool,
}

/// On the primary window while frames are generated: the two textures its cameras draw into, in turn.
#[derive(Component)]
pub struct FrameGenBackbuffers {
    pub textures: [Texture; 2],
    pub views: [TextureView; 2],
    /// The one drawn into this frame; the other holds the frame before.
    pub current: usize,
    /// Real frames drawn into these since they were made: below 2, there is no frame before to interpolate from.
    pub frames: u64,
    /// Their (sRGB) format, the swap chain's view format.
    pub format: TextureFormat,
    pub size: [u32; 2],
}

impl FrameGenBackbuffers {
    pub fn current_view(&self) -> &TextureView {
        &self.views[self.current]
    }
    pub fn previous_view(&self) -> &TextureView {
        &self.views[1 - self.current]
    }
}

/// The in-between frame to show before this frame's real one: a view of any filterable colour texture the window's
/// size, written by the game this frame. Taken (left `None`) when presented.
#[derive(Resource, Default)]
pub struct GeneratedFrame(pub Option<TextureView>);

/// How frames have been shown, for the game's counters.
#[derive(Resource, Default, Clone, Debug)]
pub struct FrameGenStats {
    /// Frames presented (real and generated) since the start.
    pub presented: u64,
    /// Of those, generated.
    pub generated: u64,
    /// The smoothed time between real frames, which the generated one is put half way across.
    pub interval: Duration,
}

pub(super) fn backbuffers(device: &RenderDevice, format: TextureFormat, size: [u32; 2]) -> FrameGenBackbuffers {
    let make = |i: usize| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if i == 0 { "frame_gen_backbuffer_0" } else { "frame_gen_backbuffer_1" }),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    };
    let (t0, v0) = make(0);
    let (t1, v1) = make(1);
    FrameGenBackbuffers { textures: [t0, t1], views: [v0, v1], current: 1, frames: 0, format, size }
}

/// The pipeline that draws a texture over the whole swap-chain image.
#[derive(Resource)]
pub(crate) struct FrameGenBlit {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipelines: Vec<(TextureFormat, wgpu::RenderPipeline)>,
    module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
}

const BLIT: &str = r#"
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0), uv);
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return vec4<f32>(textureSample(t, s, v.uv).rgb, 1.0); }
"#;

impl FrameGenBlit {
    pub(crate) fn new(device: &RenderDevice) -> Self {
        let device = device.wgpu_device();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_gen_blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("frame_gen_blit"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("frame_gen_blit"), source: wgpu::ShaderSource::Wgsl(BLIT.into()) });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("frame_gen_blit"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Self { layout, sampler, pipelines: Vec::new(), module, pipeline_layout }
    }

    fn pipeline(&mut self, device: &wgpu::Device, format: TextureFormat) -> wgpu::RenderPipeline {
        if let Some((_, p)) = self.pipelines.iter().find(|(f, _)| *f == format) {
            return p.clone();
        }
        let p = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("frame_gen_blit"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.push((format, p.clone()));
        p
    }

    /// Draws `from` over `to` (a swap-chain image's view, of `format`).
    fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, from: &wgpu::TextureView, to: &wgpu::TextureView, format: TextureFormat) {
        let pipeline = self.pipeline(device, format);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_gen_blit"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(from) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame_gen_blit") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frame_gen_blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: to, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    }
}

/// Acquires the surface's next image, configuring it again if it went out of date.
pub(super) fn acquire(device: &RenderDevice, data: &SurfaceData) -> Option<wgpu::SurfaceTexture> {
    match data.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
        wgpu::CurrentSurfaceTexture::Outdated => {
            device.configure_surface(&data.surface, &data.configuration);
            match data.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Pacing: when the last real frame was presented, and the smoothed interval between them.
#[derive(Default)]
pub struct Pacing {
    last_tick: Option<Instant>,
    interval: Option<Duration>,
}

/// Presents the frame-generating windows: the in-between frame now (if the game made one), then the real frame half the
/// smoothed interval later. Called from [`crate::renderer::render_system`] after everything is submitted.
pub(crate) fn present_generated(world: &mut World, pacing: &mut Pacing) {
    if !world.get_resource::<FrameGeneration>().is_some_and(|f| f.enabled) {
        *pacing = Pacing::default();
        return;
    }
    let now = Instant::now();
    if let Some(last) = pacing.last_tick {
        let d = now.duration_since(last).clamp(Duration::from_millis(2), Duration::from_millis(100));
        pacing.interval = Some(pacing.interval.map_or(d, |i| i.mul_f32(0.9) + d.mul_f32(0.1)));
    }
    pacing.last_tick = Some(now);
    let half = pacing.interval.map_or(Duration::ZERO, |i| i / 2);

    let generated = world.resource_mut::<GeneratedFrame>().0.take();
    if !world.contains_resource::<FrameGenBlit>() {
        let blit = FrameGenBlit::new(world.resource::<RenderDevice>());
        world.insert_resource(blit);
    }
    let device = world.resource::<RenderDevice>().clone();
    let queue = world.resource::<RenderQueue>().clone();
    let mut blit = world.remove_resource::<FrameGenBlit>().unwrap();
    let mut shown = (0u64, 0u64);
    let mut windows = world.query::<(&mut ExtractedWindow, &SurfaceData, &FrameGenBackbuffers)>();
    for (mut window, data, back) in windows.iter_mut(world) {
        window.needs_initial_present = false;
        let view_format = data.texture_view_format.unwrap_or(data.configuration.format);
        let show = |blit: &mut FrameGenBlit, from: &wgpu::TextureView| -> bool {
            let Some(frame) = acquire(&device, data) else {
                warn!("frame generation: no swap-chain image to present into");
                return false;
            };
            let to = frame.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(view_format), ..Default::default() });
            blit.draw(device.wgpu_device(), &queue, from, &to, view_format);
            queue.present(frame);
            true
        };
        let mut gen_at = None;
        if let Some(g) = generated.as_ref() {
            if back.frames >= 2 && show(&mut blit, g) {
                shown.0 += 1;
                shown.1 += 1;
                gen_at = Some(Instant::now());
            }
        }
        if let Some(t) = gen_at {
            let due = t + half;
            let wait = due.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
        }
        if show(&mut blit, back.current_view()) {
            shown.0 += 1;
        }
    }
    world.insert_resource(blit);
    let mut stats = world.get_resource_or_insert_with(FrameGenStats::default);
    stats.presented += shown.0;
    stats.generated += shown.1;
    stats.interval = pacing.interval.unwrap_or_default();
}
