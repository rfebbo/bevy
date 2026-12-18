use alloc::collections::VecDeque;
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_mesh::{Indices, Mesh};
use bevy_platform::collections::HashMap;
use bevy_render::{
    diagnostic::{DiagnosticsRecorder, RecordDiagnostics},
    mesh::{
        allocator::{MeshAllocator, MeshBufferSlice},
        RenderMesh,
    },
    render_asset::ExtractedAssets,
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
};

/// After compacting this many vertices worth of meshes per frame, no further BLAS will be compacted.
/// Lower this number to distribute the work across more frames.
const MAX_COMPACTION_VERTICES_PER_FRAME: u32 = 400_000;

/// Under the `wgpu_hal` build path, we need to manage BLAS lifetimes ourselves.
/// Since solari keeps both current and previous frame TLAS's around, only after
/// two TLAS builds since we marked it for deletion is it safe to delete a BLAS.
const TLAS_BUILDS_BEFORE_DELETION_ALLOWED: usize = 2;

#[derive(Resource, Default)]
pub struct BlasManager {
    blas: HashMap<AssetId<Mesh>, Blas>,
    /// `(mesh, vertices, compaction started, generation)`.
    compaction_queue: VecDeque<(AssetId<Mesh>, u32, bool, u32)>,
    /// **Which build of each mesh's BLAS is current** (place-99, 2026-12-14). A mesh modified while its last BLAS was
    /// still queued left that entry in the queue beside the new one, so the new BLAS could be asked to prepare its
    /// compaction twice, which wgpu treats as a fatal validation error ("Compaction is already being prepared"). An
    /// entry whose generation is not the mesh's current one is dropped.
    generation: HashMap<AssetId<Mesh>, u32>,
    changed: Vec<AssetId<Mesh>>,
    /// BLAS that are pending deletion, one batch per TLAS build. The back batch collects
    /// retirements since the last build, and every batch ahead of it has one more build to wait
    /// out.
    pending_deletions: VecDeque<Vec<Blas>>,
    /// place-99: each traced mesh's vertex layout ([`TracedLayout`]).
    layouts: HashMap<AssetId<Mesh>, TracedLayout>,
}

/// **How a mesh's vertices lie in its slab, for the tracer** (place-99, 2026-12-18): its stride in 4-byte words, and for its
/// normal, uv, tangent and colour the word each starts at and how it is stored, as `word | format << 16` (0: it has none;
/// formats [`TRACED_F32`], [`TRACED_SNORM8X4`], [`TRACED_UNORM16X2`], [`TRACED_UNORM16X4`] — what `bindings.wesl`'s
/// `load_vertex` unpacks). Bevy lays a vertex out by attribute id, position first; the rest are wherever their ids put
/// them. Until then only a mesh of exactly f32 position, normal, uv and tangent was traced, and `place-99` traced a copy of
/// every other — its plants' packed ones (8-bit normals and tangents, 16-bit uvs and colours) among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TracedLayout {
    pub stride_words: u32,
    pub normal: u32,
    pub uv: u32,
    pub tangent: u32,
    pub color: u32,
}

pub const TRACED_F32: u32 = 1;
pub const TRACED_SNORM8X4: u32 = 2;
pub const TRACED_UNORM16X2: u32 = 3;
pub const TRACED_UNORM16X4: u32 = 4;

impl Default for TracedLayout {
    fn default() -> Self {
        let at = |word: u32| word | TRACED_F32 << 16;
        Self { stride_words: 12, normal: at(3), uv: at(6), tangent: at(8), color: 0 }
    }
}

impl BlasManager {
    pub fn get(&self, mesh: &AssetId<Mesh>) -> Option<&Blas> {
        self.blas.get(mesh)
    }

    pub fn device_address(&self, mesh: &AssetId<Mesh>) -> Option<u64> {
        self.blas.get(mesh)?.handle()
    }

    pub fn layout(&self, mesh: &AssetId<Mesh>) -> Option<TracedLayout> {
        self.layouts.get(mesh).copied()
    }

    pub fn changed_meshes(&self) -> &[AssetId<Mesh>] {
        &self.changed
    }

    pub fn note_tlas_build(&mut self) {
        if !self.pending_deletions.is_empty() {
            self.pending_deletions.push_back(Vec::new());
        }
    }

    fn insert(&mut self, mesh: AssetId<Mesh>, blas: Blas) {
        if let Some(old) = self.blas.insert(mesh, blas) {
            self.retire(old);
        }

        self.changed.push(mesh);
    }

    fn remove(&mut self, mesh: AssetId<Mesh>) {
        self.changed.push(mesh);
        self.layouts.remove(&mesh);

        if let Some(removed) = self.blas.remove(&mesh) {
            self.retire(removed);
        }
    }

    fn retire(&mut self, blas: Blas) {
        match self.pending_deletions.back_mut() {
            Some(batch) => batch.push(blas),
            None => self.pending_deletions.push_back(vec![blas]),
        }
    }
}

pub fn prepare_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut diagnostics: Option<ResMut<DiagnosticsRecorder>>,
) {
    blas_manager.changed.clear();

    // Delete BLAS for deleted or modified meshes
    for asset_id in extracted_meshes
        .removed
        .iter()
        .chain(extracted_meshes.modified.iter())
    {
        blas_manager.remove(*asset_id);
        if extracted_meshes.removed.contains(asset_id) {
            blas_manager.generation.remove(asset_id);
        }
    }

    if extracted_meshes.extracted.is_empty() {
        return;
    }

    // Create new BLAS for added or changed meshes
    let blas_resources = extracted_meshes
        .extracted
        .iter()
        .filter_map(|(asset_id, mesh)| traced_layout(mesh).map(|layout| (asset_id, mesh, layout)))
        .map(|(asset_id, mesh, layout)| {
            let vertex_slice = mesh_allocator.mesh_vertex_slice(asset_id).unwrap();
            let index_slice = mesh_allocator.mesh_index_slice(asset_id).unwrap();

            let (blas, blas_size) = allocate_blas(
                &vertex_slice,
                &index_slice,
                asset_id,
                mesh.raytracing_alpha_tested,
                &render_device,
            );

            blas_manager.insert(*asset_id, blas);
            blas_manager.layouts.insert(*asset_id, layout);
            let generation = {
                let g = blas_manager.generation.entry(*asset_id).or_insert(0);
                *g = g.wrapping_add(1);
                *g
            };
            blas_manager
                .compaction_queue
                .push_back((*asset_id, blas_size.vertex_count, false, generation));

            (*asset_id, vertex_slice, index_slice, blas_size, layout)
        })
        .collect::<Vec<_>>();

    // Build geometry into each BLAS
    let build_entries = blas_resources
        .iter()
        .map(|(asset_id, vertex_slice, index_slice, blas_size, layout)| {
            let geometry = BlasTriangleGeometry {
                size: blas_size,
                vertex_buffer: vertex_slice.buffer,
                first_vertex: vertex_slice.range.start,
                vertex_stride: layout.stride_words as u64 * 4,
                index_buffer: Some(index_slice.buffer),
                first_index: Some(index_slice.range.start),
                transform_buffer: None,
                transform_buffer_offset: None,
            };
            BlasBuildEntry {
                blas: &blas_manager.blas[asset_id],
                geometry: BlasGeometries::TriangleGeometries(vec![geometry]),
            }
        })
        .collect::<Vec<_>>();

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("blas_build_command_encoder"),
    });
    let time_span = diagnostics
        .as_mut()
        .map(|diagnostics| diagnostics.time_span(&mut command_encoder, "blas_build"));
    command_encoder.build_acceleration_structures(&build_entries, &[]);
    if let Some(time_span) = time_span {
        time_span.end(&mut command_encoder);
    }
    render_queue.submit([command_encoder.finish()]);
}

pub fn compact_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    let queue_size = blas_manager.compaction_queue.len();
    let mut meshes_processed = 0;
    let mut vertices_compacted = 0;

    while !blas_manager.compaction_queue.is_empty()
        && vertices_compacted < MAX_COMPACTION_VERTICES_PER_FRAME
        && meshes_processed < queue_size
    {
        meshes_processed += 1;

        let (mesh, vertex_count, compaction_started, generation) =
            blas_manager.compaction_queue.pop_front().unwrap();

        if blas_manager.generation.get(&mesh) != Some(&generation) {
            continue;
        }
        let Some(blas) = blas_manager.get(&mesh) else {
            continue;
        };

        if !compaction_started {
            blas.prepare_compaction_async(|_| {});
        }

        if blas.ready_for_compaction() {
            let compacted_blas = render_queue.compact_blas(blas);
            blas_manager.insert(mesh, compacted_blas);

            vertices_compacted += vertex_count;
            continue;
        }

        // BLAS not ready for compaction, put back in queue
        blas_manager
            .compaction_queue
            .push_back((mesh, vertex_count, true, generation));
    }
}

pub fn delete_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    if blas_manager.pending_deletions.len() <= TLAS_BUILDS_BEFORE_DELETION_ALLOWED {
        return;
    }

    if let Some(deletable) = blas_manager
        .pending_deletions
        .pop_front()
        .filter(|b| !b.is_empty())
    {
        render_queue.on_submitted_work_done(move || drop(deletable));
    }
}

fn allocate_blas(
    vertex_slice: &MeshBufferSlice,
    index_slice: &MeshBufferSlice,
    asset_id: &AssetId<Mesh>,
    alpha_tested: bool,
    render_device: &RenderDevice,
) -> (Blas, BlasTriangleGeometrySizeDescriptor) {
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: Mesh::ATTRIBUTE_POSITION.format,
        vertex_count: vertex_slice.range.len() as u32,
        index_format: Some(IndexFormat::Uint32),
        index_count: Some(index_slice.range.len() as u32),
        // Not opaque: rays stop at its triangles as candidates, and `trace_ray` alpha-tests them (place-99).
        flags: if alpha_tested {
            AccelerationStructureGeometryFlags::empty()
        } else {
            AccelerationStructureGeometryFlags::OPAQUE
        },
    };

    // TODO: If we ever introduce BLAS refits, we need to be aware of the TLAS double-buffer
    // to avoid invalidating the previous frame TLAS
    let blas = render_device.wgpu_device().create_blas(
        &CreateBlasDescriptor {
            label: Some(&asset_id.to_string()),
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE
                | AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );

    (blas, blas_size)
}

/// **The layout a mesh is traced with, if it can be** (place-99: [`TracedLayout`]): a triangle list with 32-bit indices,
/// its position first and in 32-bit floats (the acceleration structure reads it), a normal, and its normal, uv, tangent
/// and colour in a format the tracer unpacks; whatever else it carries only widens the stride.
pub fn traced_layout(mesh: &Mesh) -> Option<TracedLayout> {
    let triangle_list = mesh.primitive_topology() == PrimitiveTopology::TriangleList;
    let indexed_32 = matches!(mesh.indices(), Some(Indices::U32(..)));
    if !(mesh.enable_raytracing && triangle_list && indexed_32) {
        return None;
    }
    let mut attributes = mesh.attributes().map(|(attribute, _)| (attribute.id, attribute.format));
    if attributes.next() != Some((Mesh::ATTRIBUTE_POSITION.id, VertexFormat::Float32x3)) {
        return None;
    }
    let mut layout = TracedLayout { stride_words: 0, normal: 0, uv: 0, tangent: 0, color: 0 };
    let mut bytes = 12u64;
    for (id, format) in attributes {
        let word = (bytes / 4) as u32;
        let code = match format {
            VertexFormat::Float32x2 | VertexFormat::Float32x3 | VertexFormat::Float32x4 => TRACED_F32,
            VertexFormat::Snorm8x4 => TRACED_SNORM8X4,
            VertexFormat::Unorm16x2 => TRACED_UNORM16X2,
            VertexFormat::Unorm16x4 => TRACED_UNORM16X4,
            _ => 0,
        };
        // What each is read as, and so which of the formats it may be in.
        let slot = if id == Mesh::ATTRIBUTE_NORMAL.id && matches!(format, VertexFormat::Float32x3 | VertexFormat::Snorm8x4) {
            Some(&mut layout.normal)
        } else if id == Mesh::ATTRIBUTE_UV_0.id && matches!(format, VertexFormat::Float32x2 | VertexFormat::Unorm16x2) {
            Some(&mut layout.uv)
        } else if id == Mesh::ATTRIBUTE_TANGENT.id && matches!(format, VertexFormat::Float32x4 | VertexFormat::Snorm8x4) {
            Some(&mut layout.tangent)
        } else if id == Mesh::ATTRIBUTE_COLOR.id && matches!(format, VertexFormat::Float32x4 | VertexFormat::Unorm16x4) {
            Some(&mut layout.color)
        } else if [Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_COLOR.id].contains(&id) {
            // One of the four in a format the tracer does not unpack: not traced as it is.
            return None;
        } else {
            None
        };
        if let Some(slot) = slot {
            *slot = word | code << 16;
        }
        bytes += format.size();
    }
    layout.stride_words = (bytes / 4) as u32;
    (bytes % 4 == 0 && layout.normal != 0).then_some(layout)
}
