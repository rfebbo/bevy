import bevy_pbr::render::pbr_functions::calculate_tbn_mikktspace;
import bevy_render::maths::affine3_to_square;

enable wgpu_ray_query;
enable wgpu_binding_array;

struct InstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
    // place-99: the slab's vertex in 4-byte words, and its normal, uv, tangent and colour each as `word | format << 16`
    // (0: none; `blas::TracedLayout`). The position leads, in f32.
    vertex_stride_words: u32,
    normal: u32,
    uv: u32,
    tangent: u32,
    color: u32,
}

// place-99: read as words, so a mesh with more than the four standard attributes (a vertex colour after its tangent) is
// traced as it is drawn, not through a copy in the standard layout.
struct VertexBuffer { vertices: array<f32> }

struct IndexBuffer { indices: array<u32> }

struct PackedVertex {
    a: vec4<f32>,
    b: vec4<f32>,
    tangent: vec4<f32>,
}

struct Vertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    tangent: vec4<f32>,
    color: vec4<f32>,
}

fn unpack_vertex(packed: PackedVertex) -> Vertex {
    var vertex: Vertex;
    vertex.position = packed.a.xyz;
    vertex.normal = vec3(packed.a.w, packed.b.xy);
    vertex.uv = packed.b.zw;
    vertex.tangent = packed.tangent;
    vertex.color = vec4(1.0);
    return vertex;
}

struct Material {
    normal_map_texture_id: u32,
    base_color_texture_id: u32,
    emissive_texture_id: u32,
    metallic_roughness_texture_id: u32,

    base_color: vec3<f32>,
    perceptual_roughness: f32,
    emissive: vec3<f32>,
    metallic: f32,
    alpha_cutoff: f32,
    diffuse_transmission: f32,
    _padding: f32,
    reflectance: f32,
}

const TEXTURE_MAP_NONE = 0xFFFFFFFFu;

const MIRROR_ROUGHNESS_THRESHOLD = 0.001f;

struct LightSource {
    kind: u32, // 1 bit for kind, 31 bits for extra data
    id: u32,
}

const LIGHT_SOURCE_KIND_EMISSIVE_MESH = 0u;
const LIGHT_SOURCE_KIND_DIRECTIONAL = 1u;

struct DirectionalLight {
    direction_to_light: vec3<f32>,
    cos_theta_max: f32,
    luminance: vec3<f32>,
    inverse_pdf: f32,
}

struct EnvironmentMapLight {
    light_from_world: mat3x3<f32>,
    intensity: f32,
    // The sun's cookie (place-99: `SolariSunCookie`): world to its frame, whether there is one, whether it tiles.
    cookie_from_world: mat4x4<f32>,
    cookie_present: u32,
    cookie_tiled: u32,
}

const LIGHT_NOT_PRESENT_THIS_FRAME = 0xFFFFFFFFu;

@group(0) @binding(0) var<storage> vertex_buffers: binding_array<VertexBuffer>;
@group(0) @binding(1) var<storage> index_buffers: binding_array<IndexBuffer>;
@group(0) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(3) var samplers: binding_array<sampler>;
@group(0) @binding(4) var<storage> materials: array<Material>;
@group(0) @binding(5) var tlas: acceleration_structure;
@group(0) @binding(6) var previous_frame_tlas: acceleration_structure;
@group(0) @binding(7) var<storage> transforms: array<mat3x4<f32>>;
@group(0) @binding(8) var<storage> previous_frame_transforms: array<mat3x4<f32>>;
@group(0) @binding(9) var<storage> geometry_ids: array<InstanceGeometryIds>;
@group(0) @binding(10) var<storage> material_ids: array<u32>;
@group(0) @binding(11) var<storage> light_sources: array<LightSource>;
@group(0) @binding(12) var<storage> directional_lights: array<DirectionalLight>;
@group(0) @binding(13) var<storage> previous_frame_light_id_translations: array<u32>;
@group(0) @binding(14) var brdf_dfg_lut: texture_2d<f32>;
@group(0) @binding(15) var brdf_dfg_lut_sampler: sampler;
@group(0) @binding(16) var environment_map: texture_cube<f32>;
@group(0) @binding(17) var environment_map_sampler: sampler;
@group(0) @binding(18) var<storage> environment_map_light: EnvironmentMapLight;
@group(0) @binding(19) var sun_cookie_texture: texture_2d<f32>;

// How much of the directional lights reaches `p` through the sun's cookie (place-99): its red channel, mapped as the
// raster maps a directional light's texture: the frame's x and y, a tile from -1 to 1.
fn sun_cookie(p: vec3<f32>) -> f32 {
    if environment_map_light.cookie_present == 0u { return 1.0; }
    let local = (environment_map_light.cookie_from_world * vec4(p, 1.0)).xyz;
    var uv = local.xy * vec2(-0.5, 0.5) + 0.5;
    if environment_map_light.cookie_tiled != 0u {
        uv = fract(uv);
    } else if any(uv != clamp(uv, vec2(0.0), vec2(1.0))) {
        return 1.0;
    }
    return textureSampleLevel(sun_cookie_texture, environment_map_sampler, uv, 0.0).r;
}

const RAY_T_MIN = 0.001f;
const RAY_T_MAX = 100000.0f;

const RAY_NO_CULL = 0xFFu;

// Rays toward a directional light meet only instances with this bit (place-99: `RaytracingNoSunShadow`).
const RAY_MASK_SUN_SHADOW = 0x01u;

fn trace_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    return trace_ray_masked(ray_origin, ray_direction, ray_t_min, ray_t_max, ray_flag, RAY_NO_CULL);
}

fn trace_ray_masked(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32, cull_mask: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, cull_mask, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, ray);
    // Opaque geometry is committed by the hardware; only triangles of an alpha-tested mesh
    // (`Mesh::raytracing_alpha_tested`) come back here as candidates, to be tested and kept or passed (place-99).
    while rayQueryProceed(&rq) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if candidate_is_solid(candidate, ray_direction) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

// Does an alpha-tested triangle stop this ray? Not where its base color texture's alpha is below
// the cutoff (the gaps in a cut-out card), and, where it is solid, not for a `diffuse_transmission`
// fraction of rays: stochastic translucency, which the temporal and spatial reuse average into light
// through a leaf.
fn candidate_is_solid(hit: RayIntersection, ray_direction: vec3<f32>) -> bool {
    let material = materials[material_ids[hit.instance_custom_data]];
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        let barycentrics = vec3(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
        let vertices = load_vertices(geometry_ids[hit.instance_custom_data], hit.primitive_index);
        let uv = mat3x2(vertices[0].uv, vertices[1].uv, vertices[2].uv) * barycentrics;
        let id = material.base_color_texture_id;
        if textureSampleLevel(textures[id], samplers[id], uv, 0.0).a < material.alpha_cutoff {
            return false;
        }
    }
    if material.diffuse_transmission > 0.0 {
        let d = bitcast<vec3<u32>>(ray_direction);
        let h = hash_u32(bitcast<u32>(hit.t) ^ hash_u32(hit.primitive_index ^ hash_u32(d.x ^ hash_u32(d.y ^ hash_u32(d.z)))));
        return f32(h >> 8u) * (1.0 / 16777216.0) >= material.diffuse_transmission;
    }
    return true;
}

fn hash_u32(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn trace_ray_previous_frame(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    return trace_ray_previous_frame_masked(ray_origin, ray_direction, ray_t_min, ray_t_max, ray_flag, RAY_NO_CULL);
}

fn trace_ray_previous_frame_masked(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32, cull_mask: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, cull_mask, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, previous_frame_tlas, ray);
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq);
}

fn sample_texture(id: u32, uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(textures[id], samplers[id], uv, 0.0).rgb; // TODO: Mipmap
}

struct ResolvedMaterial {
    base_color: vec3<f32>,
    emissive: vec3<f32>,
    reflectance: f32,
    perceptual_roughness: f32,
    roughness: f32,
    metallic: f32,
}

struct ResolvedRayHitFull {
    world_position: vec3<f32>,
    previous_frame_world_position: vec3<f32>,
    world_normal: vec3<f32>,
    geometric_world_normal: vec3<f32>,
    world_tangent: vec4<f32>,
    uv: vec2<f32>,
    triangle_area: f32,
    triangle_count: u32,
    material: ResolvedMaterial,
}

fn resolve_material(material: Material, uv: vec2<f32>) -> ResolvedMaterial {
    var m: ResolvedMaterial;

    m.base_color = material.base_color.rgb;
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        m.base_color *= sample_texture(material.base_color_texture_id, uv);
    }

    m.emissive = material.emissive.rgb;
    if material.emissive_texture_id != TEXTURE_MAP_NONE {
        m.emissive *= sample_texture(material.emissive_texture_id, uv);
    }

    m.reflectance = material.reflectance;

    m.perceptual_roughness = material.perceptual_roughness;
    m.metallic = material.metallic;
    if material.metallic_roughness_texture_id != TEXTURE_MAP_NONE {
        let metallic_roughness = sample_texture(material.metallic_roughness_texture_id, uv);
        m.perceptual_roughness *= metallic_roughness.g;
        m.metallic *= metallic_roughness.b;
    }

    m.roughness = m.perceptual_roughness * m.perceptual_roughness;

    return m;
}

fn resolve_ray_hit_full(ray_hit: RayIntersection) -> ResolvedRayHitFull {
    let barycentrics = vec3(1.0 - ray_hit.barycentrics.x - ray_hit.barycentrics.y, ray_hit.barycentrics);
    return resolve_triangle_data_full(ray_hit.instance_custom_data, ray_hit.primitive_index, barycentrics);
}

fn load_vertices(instance_geometry_ids: InstanceGeometryIds, triangle_id: u32) -> array<Vertex, 3> {
    let index_buffer = &index_buffers[instance_geometry_ids.index_buffer_id].indices;
    let indices_i = (triangle_id * 3u) + vec3(0u, 1u, 2u) + instance_geometry_ids.index_buffer_offset;
    let indices = vec3((*index_buffer)[indices_i.x], (*index_buffer)[indices_i.y], (*index_buffer)[indices_i.z]) + instance_geometry_ids.vertex_buffer_offset;

    return array<Vertex, 3>(
        load_vertex(instance_geometry_ids, indices.x),
        load_vertex(instance_geometry_ids, indices.y),
        load_vertex(instance_geometry_ids, indices.z)
    );
}

// place-99: an attribute of a vertex at word `at`, as the GPU's vertex fetch would widen it: `attr` is `word | format << 16`
// (`blas::TracedLayout`): 1 f32 (`n` of them), 2 snorm8x4, 3 unorm16x2, 4 unorm16x4. Unpadded components are 0, w 1.
fn load_attribute(vertex_buffer_id: u32, at: u32, attr: u32, n: u32) -> vec4<f32> {
    let vertex_buffer = &vertex_buffers[vertex_buffer_id].vertices;
    let w = at + (attr & 0xffffu);
    switch attr >> 16u {
        case 1u: {
            var v = vec4(0.0, 0.0, 0.0, 1.0);
            v.x = (*vertex_buffer)[w];
            v.y = (*vertex_buffer)[w + 1u];
            if n > 2u { v.z = (*vertex_buffer)[w + 2u]; }
            if n > 3u { v.w = (*vertex_buffer)[w + 3u]; }
            return v;
        }
        case 2u: { return max(unpack4x8snorm(bitcast<u32>((*vertex_buffer)[w])), vec4(-1.0)); }
        case 3u: { return vec4(unpack2x16unorm(bitcast<u32>((*vertex_buffer)[w])), 0.0, 1.0); }
        case 4u: { return vec4(unpack2x16unorm(bitcast<u32>((*vertex_buffer)[w])), unpack2x16unorm(bitcast<u32>((*vertex_buffer)[w + 1u]))); }
        default: { return vec4(0.0, 0.0, 0.0, 1.0); }
    }
}

// place-99: one vertex of a slab, read in its mesh's own layout (a missing uv is zero, a missing tangent along x, a
// missing colour white).
fn load_vertex(ids: InstanceGeometryIds, index: u32) -> Vertex {
    let vertex_buffer = &vertex_buffers[ids.vertex_buffer_id].vertices;
    let at = index * ids.vertex_stride_words;
    var vertex: Vertex;
    vertex.position = vec3((*vertex_buffer)[at], (*vertex_buffer)[at + 1u], (*vertex_buffer)[at + 2u]);
    vertex.normal = load_attribute(ids.vertex_buffer_id, at, ids.normal, 3u).xyz;
    vertex.uv = vec2(0.0);
    if ids.uv != 0u {
        vertex.uv = load_attribute(ids.vertex_buffer_id, at, ids.uv, 2u).xy;
    }
    vertex.tangent = vec4(1.0, 0.0, 0.0, 1.0);
    if ids.tangent != 0u {
        vertex.tangent = load_attribute(ids.vertex_buffer_id, at, ids.tangent, 4u);
        // A packed tangent's sign is its w, ±127/127.
        vertex.tangent.w = select(-1.0, 1.0, vertex.tangent.w >= 0.0);
    }
    vertex.color = vec4(1.0);
    if ids.color != 0u {
        vertex.color = load_attribute(ids.vertex_buffer_id, at, ids.color, 4u);
    }
    return vertex;
}

fn transform_positions(transform: mat4x4<f32>, vertices: array<Vertex, 3>) -> array<vec3<f32>, 3> {
    return array<vec3<f32>, 3>(
        (transform * vec4(vertices[0].position, 1.0)).xyz,
        (transform * vec4(vertices[1].position, 1.0)).xyz,
        (transform * vec4(vertices[2].position, 1.0)).xyz
    );
}

fn resolve_triangle_data_full(instance_id: u32, triangle_id: u32, barycentrics: vec3<f32>) -> ResolvedRayHitFull {
    let material_id = material_ids[instance_id];
    let material = materials[material_id];

    let transform = affine3_to_square(transforms[instance_id]);
    let previous_frame_transform = affine3_to_square(previous_frame_transforms[instance_id]);

    let instance_geometry_ids = geometry_ids[instance_id];
    let vertices = load_vertices(instance_geometry_ids, triangle_id);

    let world_vertices = transform_positions(transform, vertices);
    let world_position = mat3x3(world_vertices[0], world_vertices[1], world_vertices[2]) * barycentrics;

    let previous_frame_world_vertices = transform_positions(previous_frame_transform, vertices);
    let previous_frame_world_position = mat3x3(previous_frame_world_vertices[0], previous_frame_world_vertices[1], previous_frame_world_vertices[2]) * barycentrics;

    let uv = mat3x2(vertices[0].uv, vertices[1].uv, vertices[2].uv) * barycentrics;

    let transform_3x3 = mat3x3(transform[0].xyz, transform[1].xyz, transform[2].xyz);

    let cofactor = mat3x3(cross(transform_3x3[1], transform_3x3[2]), cross(transform_3x3[2], transform_3x3[0]), cross(transform_3x3[0], transform_3x3[1]));
    let determinant = dot(transform_3x3[0], cofactor[0]);
    let determinant_sign = select(sign(determinant), 1.0, determinant == 0.0);

    let local_tangent = mat3x3(vertices[0].tangent.xyz, vertices[1].tangent.xyz, vertices[2].tangent.xyz) * barycentrics;
    let world_tangent = vec4(normalize(transform_3x3 * local_tangent), vertices[0].tangent.w * determinant_sign);

    let local_normal = mat3x3(vertices[0].normal, vertices[1].normal, vertices[2].normal) * barycentrics; // TODO: Use barycentric lerp, ray_hit.object_to_world, cross product geo normal
    var world_normal = normalize(determinant_sign * (cofactor * local_normal));

    let geometric_world_normal = world_normal;
    if material.normal_map_texture_id != TEXTURE_MAP_NONE {
        let TBN = calculate_tbn_mikktspace(world_normal, world_tangent);
        let T = TBN[0];
        let B = TBN[1];
        let N = TBN[2];
        var Nt = sample_texture(material.normal_map_texture_id, uv) * 2.0 - 1.0;
        Nt.z = sqrt(max(1.0 - dot(Nt.xy, Nt.xy), 0.0)); // Reconstruct Z to support two-channel normal maps
        world_normal = normalize(Nt.x * T + Nt.y * B + Nt.z * N);
    }

    let triangle_edge0 = world_vertices[0] - world_vertices[1];
    let triangle_edge1 = world_vertices[0] - world_vertices[2];
    let triangle_area = length(cross(triangle_edge0, triangle_edge1)) / 2.0;

    var resolved_material = resolve_material(material, uv);
    // place-99: the vertex colour multiplies the base colour, as the drawn PBR does.
    let tint = mat3x4(vertices[0].color, vertices[1].color, vertices[2].color) * barycentrics;
    // Held under 0.9 a channel where a colour tints it: a surface giving back more light than it takes feeds Solari's world
    // cache until everything is white (place-99's `ALBEDO_MAX`).
    if instance_geometry_ids.color != 0u {
        resolved_material.base_color = min(resolved_material.base_color * tint.rgb, vec3(0.9));
    }

    return ResolvedRayHitFull(
        world_position,
        previous_frame_world_position,
        world_normal,
        geometric_world_normal,
        world_tangent,
        uv,
        triangle_area,
        instance_geometry_ids.triangle_count,
        resolved_material,
    );
}
