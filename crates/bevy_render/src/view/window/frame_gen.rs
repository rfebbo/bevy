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
    /// Time the presenter thread has spent acquiring swap-chain images, and presenting them, since the start (µs), and
    /// images it could not get.
    pub acquire_us: u64,
    pub present_us: u64,
    pub missed: u64,
    /// Time the render thread has waited to hand frames to the presenter (µs), since the start.
    pub handover_us: u64,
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

/// Held while a frame-generating surface is acquired from, presented to or configured: the presenter thread does the
/// first two, the render thread the last (a resize), and they must not overlap.
pub(crate) static SURFACE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquires the surface's next image, configuring it again if it went out of date.
fn acquire(device: &wgpu::Device, surface: &wgpu::Surface<'static>, config: &wgpu::SurfaceConfiguration) -> Option<wgpu::SurfaceTexture> {
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
        wgpu::CurrentSurfaceTexture::Outdated => {
            surface.configure(device, config);
            match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
                _ => None,
            }
        }
        _ => None,
    }
}

/// One frame's presenting, for the presenter thread: the in-between frame at once, the real one `half` after it.
struct Job {
    surface: std::sync::Arc<super::WgpuSurface>,
    config: wgpu::SurfaceConfiguration,
    view_format: TextureFormat,
    generated: Option<wgpu::TextureView>,
    real: wgpu::TextureView,
    half: Duration,
}

/// **The presenter thread** (2026-12-16): the real frame is presented half a frame after the made one, and waiting for
/// that on the render thread lengthened every frame by the wait, which lengthened the next wait (Jelly: 26 frames drawn a
/// second where 50 were without). Here the render thread hands the two over and goes on; one job may wait in the
/// channel, so a presenter that falls behind holds the render thread back rather than piling frames up.
struct Presenter {
    jobs: std::sync::mpsc::SyncSender<Job>,
    shown: std::sync::Arc<(core::sync::atomic::AtomicU64, core::sync::atomic::AtomicU64)>,
    /// Acquiring, presenting (µs), misses.
    timed: std::sync::Arc<[core::sync::atomic::AtomicU64; 3]>,
}

impl Presenter {
    fn start(device: wgpu::Device, queue: wgpu::Queue, mut blit: FrameGenBlit) -> Self {
        let (jobs, rx) = std::sync::mpsc::sync_channel::<Job>(1);
        let shown = std::sync::Arc::new((core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0)));
        let counts = shown.clone();
        let timed = std::sync::Arc::new([core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0)]);
        let times = timed.clone();
        std::thread::Builder::new()
            .name("frame_gen_present".into())
            .spawn(move || {
                use core::sync::atomic::Ordering::Relaxed;
                let show = |blit: &mut FrameGenBlit, job: &Job, from: &wgpu::TextureView| -> bool {
                    let _held = SURFACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    let t = Instant::now();
                    let got = acquire(&device, &job.surface, &job.config);
                    times[0].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
                    let Some(frame) = got else {
                        times[2].fetch_add(1, Relaxed);
                        return false;
                    };
                    let to = frame.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(job.view_format), ..Default::default() });
                    let t = Instant::now();
                    blit.draw(&device, &queue, from, &to, job.view_format);
                    queue.present(frame);
                    times[1].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
                    true
                };
                while let Ok(job) = rx.recv() {
                    if let Some(g) = job.generated.as_ref() {
                        if show(&mut blit, &job, g) {
                            counts.0.fetch_add(1, Relaxed);
                            counts.1.fetch_add(1, Relaxed);
                            std::thread::sleep(job.half);
                        }
                    }
                    if show(&mut blit, &job, &job.real) {
                        counts.0.fetch_add(1, Relaxed);
                    }
                }
            })
            .expect("frame generation: the presenter thread");
        Self { jobs, shown, timed }
    }
}

/// Pacing: when the last real frame was handed over, the smoothed interval between them, and the presenter.
#[derive(Default)]
pub struct Pacing {
    last_tick: Option<Instant>,
    interval: Option<Duration>,
    presenter: Option<Presenter>,
    handover_us: u64,
}

/// Hands the frame-generating windows' frames to the presenter thread: the in-between frame (if the game made one), then
/// the real frame half the smoothed interval later. Called from [`crate::renderer::render_system`] after everything is
/// submitted.
pub(crate) fn present_generated(world: &mut World, pacing: &mut Pacing) {
    if !world.get_resource::<FrameGeneration>().is_some_and(|f| f.enabled) {
        pacing.last_tick = None;
        pacing.interval = None;
        return;
    }
    let now = Instant::now();
    if let Some(last) = pacing.last_tick {
        let d = now.duration_since(last).clamp(Duration::from_millis(2), Duration::from_millis(100));
        pacing.interval = Some(pacing.interval.map_or(d, |i| i.mul_f32(0.9) + d.mul_f32(0.1)));
    }
    pacing.last_tick = Some(now);
    let half = pacing.interval.map_or(Duration::ZERO, |i| i / 2);
    if pacing.presenter.is_none() {
        let device = world.resource::<RenderDevice>().clone();
        let queue = world.resource::<RenderQueue>().clone();
        let blit = FrameGenBlit::new(&device);
        pacing.presenter = Some(Presenter::start(device.wgpu_device().clone(), (*queue).clone(), blit));
    }
    let presenter = pacing.presenter.take().unwrap();
    let generated = world.resource_mut::<GeneratedFrame>().0.take();
    let mut windows = world.query::<(&mut ExtractedWindow, &SurfaceData, &FrameGenBackbuffers)>();
    for (mut window, data, back) in windows.iter_mut(world) {
        window.needs_initial_present = false;
        let job = Job {
            surface: data.surface.clone(),
            config: data.configuration.clone(),
            view_format: data.texture_view_format.unwrap_or(data.configuration.format),
            generated: generated.as_ref().filter(|_| back.frames >= 2).map(|g| (**g).clone()),
            real: (**back.current_view()).clone(),
            half,
        };
        let t = Instant::now();
        let sent = presenter.jobs.send(job);
        pacing.handover_us += t.elapsed().as_micros() as u64;
        if sent.is_err() {
            warn!("frame generation: the presenter thread is gone");
        }
    }
    use core::sync::atomic::Ordering::Relaxed;
    let (presented, made) = (presenter.shown.0.load(Relaxed), presenter.shown.1.load(Relaxed));
    let mut stats = world.get_resource_or_insert_with(FrameGenStats::default);
    stats.presented = presented;
    stats.generated = made;
    stats.interval = pacing.interval.unwrap_or_default();
    stats.acquire_us = presenter.timed[0].load(Relaxed);
    stats.present_us = presenter.timed[1].load(Relaxed);
    stats.missed = presenter.timed[2].load(Relaxed);
    stats.handover_us = pacing.handover_us;
    pacing.presenter = Some(presenter);
}
