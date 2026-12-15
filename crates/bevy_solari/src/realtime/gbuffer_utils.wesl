import bevy_pbr::deferred::types::{unpack_24bit_normal, unpack_flags, DEFERRED_FLAGS_UNLIT_BIT};
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_render::utils::octahedral_decode;
import bevy_render::view::{View, depth_ndc_to_view_z};
import package::scene::bindings::{ResolvedMaterial, RAY_T_MIN};

// How far a ray from a pixel's surface starts off it, per metre from the camera (place-99). The surface is rebuilt from
// the depth buffer and the view's matrices in f32, and drawn and traced through different f32 transforms, so the point
// lands up to a few parts in ten million of its distance off the traced triangle. RAY_T_MIN (1 mm) covers that only
// to a kilometre or two; past it, rays from distant hills began inside their own ground often enough that their light
// came and went with each frame's jitter, and far terrain shimmered. 1e-5 is 1 mm at 100 m and 5 cm at 5 km.
const PRIMARY_RAY_OFFSET_PER_M: f32 = 1e-5;

fn primary_ray_origin(world_position: vec3<f32>, world_normal: vec3<f32>, view_position: vec3<f32>) -> vec3<f32> {
    let offset = max(RAY_T_MIN, distance(view_position, world_position) * PRIMARY_RAY_OFFSET_PER_M);
    return world_position + world_normal * offset;
}

struct ResolvedGPixel {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    material: ResolvedMaterial,
    // An unlit material (place-99). The G-buffer holds its colour in the emissive channel, as for the raster deferred
    // pass, which draws it as it is: not lit, and not exposed. Solari draws such a pixel as that colour and adds no
    // light to it (`restir`, `no_restir`).
    unlit: bool,
}

fn gpixel_resolve(gpixel: vec4<u32>, depth: f32, pixel_id: vec2<u32>, view_size: vec2<f32>, world_from_clip: mat4x4<f32>) -> ResolvedGPixel {
    let world_position = reconstruct_world_position(pixel_id, depth, view_size, world_from_clip);
    let world_normal = octahedral_decode(unpack_24bit_normal(gpixel.a));

    let base_rough = unpack4x8unorm(gpixel.r);
    let base_color = pow(base_rough.rgb, vec3(2.2));
    let perceptual_roughness = base_rough.a;
    let roughness = perceptual_roughness * perceptual_roughness;
    let props = unpack4x8unorm(gpixel.b);
    let reflectance = props.r;
    let metallic = props.g;
    let emissive = rgb9e5_to_vec3_(gpixel.g);
    let material = ResolvedMaterial(base_color, emissive, reflectance, perceptual_roughness, roughness, metallic);

    let unlit = (unpack_flags(gpixel.a) & DEFERRED_FLAGS_UNLIT_BIT) != 0u;

    return ResolvedGPixel(world_position, world_normal, material, unlit);
}

fn reconstruct_world_position(pixel_id: vec2<u32>, depth: f32, view_size: vec2<f32>, world_from_clip: mat4x4<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel_id) + 0.5) / view_size;
    let xy_ndc = (uv - vec2(0.5)) * vec2(2.0, -2.0);
    let world_pos = world_from_clip * vec4(xy_ndc, depth, 1.0);
    return world_pos.xyz / world_pos.w;
}

/// Reject if tangent plane differs more than 0.3% or angle between normals more than 90 degrees
fn pixel_dissimilar(depth: f32, world_position: vec3<f32>, other_world_position: vec3<f32>, normal: vec3<f32>, other_normal: vec3<f32>, view: View) -> bool {
    // https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22699-fast-denoising-with-self-stabilizing-recurrent-blurs.pdf#page=45
    let tangent_plane_distance = abs(dot(normal, other_world_position - world_position));
    let view_z = -depth_ndc_to_view_z(depth, view.clip_from_view, view.view_from_clip);

    return tangent_plane_distance / view_z > 0.003 || dot(normal, other_normal) < 0.0;
}

fn permute_pixel(pixel_id: vec2<u32>, frame_index: u32, view_size: vec2<f32>) -> vec2<u32> {
    let r = frame_index;
    let offset = vec2<i32>(i32(r & 3u), i32((r >> 2u) & 3u));
    var shifted_pixel_id = vec2<i32>(pixel_id) + offset;
    shifted_pixel_id ^= vec2<i32>(3);
    shifted_pixel_id -= offset;
    if any(shifted_pixel_id < vec2<i32>(0)) || any(shifted_pixel_id >= vec2<i32>(view_size)) {
        return pixel_id;
    }
    return vec2<u32>(shifted_pixel_id);
}
