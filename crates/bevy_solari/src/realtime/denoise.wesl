// **Solari's lighting denoised where DLSS Ray Reconstruction is not** (place-99, 2026-12-18): AMD and Intel GPUs, the
// Steam Deck, an NVIDIA card with Ray Reconstruction off. Solari's own reuse of samples (ReSTIR, the world cache) leaves
// its output grainy; Ray Reconstruction is what cleans it on an RTX card. This is spatiotemporal variance-guided filtering
// (SVGF, Schied et al. 2017) as ReLAX and most engines build on it:
//
// 1. `temporal`: the frame's lighting divided by the surface's albedo (so texture detail is not blurred), blended into
//    the history reprojected along the motion vectors — where the history's depth and normal say it is the same surface
//    — with the first and second moments of its luminance, whose difference is its variance.
// 2. `atrous`, five times, 1, 2, 4, 8 and 16 pixels apart: a 5×5 B3-spline blur whose weights fall off across depth,
//    normal and luminance edges, the luminance edge as wide as the noise there (its variance, filtered as it goes).
// 3. The last pass multiplies the albedo back in and writes the view.
//
// Emissive and unlit pixels, and the sky, are left as Solari wrote them.

import bevy_pbr::deferred::types::{unpack_24bit_normal, unpack_flags, DEFERRED_FLAGS_UNLIT_BIT};
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_render::utils::{octahedral_decode, octahedral_encode};
import bevy_render::view::{View, depth_ndc_to_view_z};

@group(0) @binding(0) var view_output: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(1) var gbuffer: texture_2d<u32>;
@group(0) @binding(2) var depth_buffer: texture_depth_2d;
@group(0) @binding(3) var motion_vectors: texture_2d<f32>;
@group(0) @binding(4) var<uniform> view: View;
@group(0) @binding(5) var history_in: texture_2d<f32>;
@group(0) @binding(6) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var moments_in: texture_2d<f32>;
@group(0) @binding(8) var moments_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var filter_in: texture_2d<f32>;
@group(0) @binding(10) var filter_out: texture_storage_2d<rgba16float, write>;

// The most frames a pixel's history counts as: past it, a new frame is a 1/32 share, enough to follow lighting that
// moves (the sun, a torch) within half a second.
const MAX_HISTORY: f32 = 32.0;

struct Pixel {
    view_z: f32,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    // Sky, unlit or emissive: not filtered.
    skip: bool,
}

fn pixel_at(p: vec2<i32>) -> Pixel {
    let depth = textureLoad(depth_buffer, p, 0);
    if depth == 0.0 {
        return Pixel(1e30, vec3(0.0, 0.0, 1.0), vec3(1.0), vec3(0.0), true);
    }
    let g = textureLoad(gbuffer, p, 0);
    let normal = octahedral_decode(unpack_24bit_normal(g.a));
    let base_rough = unpack4x8unorm(g.r);
    let base_color = pow(base_rough.rgb, vec3(2.2));
    let props = unpack4x8unorm(g.b);
    let reflectance = props.r;
    let metallic = props.g;
    let emissive = rgb9e5_to_vec3_(g.g);
    let unlit = (unpack_flags(g.a) & DEFERRED_FLAGS_UNLIT_BIT) != 0u;
    // What the light is multiplied by at the surface: the diffuse colour and the specular's tint, as Solari shades.
    let f0 = mix(vec3(0.16 * reflectance * reflectance), base_color, metallic);
    let albedo = max(base_color * (1.0 - metallic) + f0, vec3(0.02));
    let view_z = -depth_ndc_to_view_z(depth, view.clip_from_view, view.view_from_clip);
    return Pixel(view_z, normal, albedo, emissive, unlit || dot(emissive, emissive) > 0.0);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

fn pack_normal(n: vec3<f32>) -> f32 {
    return bitcast<f32>(pack2x16snorm(octahedral_encode(n) * 2.0 - 1.0));
}

fn unpack_normal(f: f32) -> vec3<f32> {
    return octahedral_decode(unpack2x16snorm(bitcast<u32>(f)) * 0.5 + 0.5);
}

@compute @workgroup_size(8, 8, 1)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(view_output));
    let p = vec2<i32>(id.xy);
    if any(p >= size) {
        return;
    }
    let px = pixel_at(p);
    let lit = textureLoad(view_output, p).rgb;
    if px.skip {
        textureStore(history_out, p, vec4(0.0));
        textureStore(moments_out, p, vec4(0.0, 0.0, px.view_z, pack_normal(px.normal)));
        textureStore(filter_out, p, vec4(lit, 0.0));
        return;
    }
    let color = lit / px.albedo;
    let lum = luminance(color);

    // The history where this surface was last frame, if it was there: its depth within 5% and its normal within ~25°.
    let mv = textureLoad(motion_vectors, p, 0).xy;
    let was = vec2<i32>(round(vec2<f32>(p) - mv * vec2<f32>(size)));
    var history = vec4(0.0);
    var moments = vec2(0.0);
    if all(was >= vec2(0)) && all(was < size) {
        let m = textureLoad(moments_in, was, 0);
        let same_depth = abs(m.z - px.view_z) < 0.05 * px.view_z;
        let same_normal = dot(unpack_normal(m.w), px.normal) > 0.9;
        if same_depth && same_normal {
            history = textureLoad(history_in, was, 0);
            moments = m.xy;
        }
    }
    let frames = min(history.a + 1.0, MAX_HISTORY);
    let a = 1.0 / frames;
    let blended = mix(history.rgb, color, a);
    let m = mix(moments, vec2(lum, lum * lum), a);
    // Few frames in, the moments say little: the variance is taken as large, so the first passes blur widely.
    var variance = max(m.y - m.x * m.x, 0.0);
    if frames < 4.0 {
        variance = max(variance, lum * lum) * (4.0 / frames);
    }
    textureStore(history_out, p, vec4(blended, frames));
    textureStore(moments_out, p, vec4(m, px.view_z, pack_normal(px.normal)));
    textureStore(filter_out, p, vec4(blended, variance));
}

// One à-trous pass, `constants::STEP` pixels between taps. The last (`FINAL`) writes the view.
@compute @workgroup_size(8, 8, 1)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(view_output));
    let p = vec2<i32>(id.xy);
    if any(p >= size) {
        return;
    }
    let px = pixel_at(p);
    let centre = textureLoad(filter_in, p, 0);
    if px.skip {
        @if(FINAL) {
            textureStore(view_output, p, vec4(centre.rgb, 1.0));
        }
        @if(!FINAL) {
            textureStore(filter_out, p, centre);
        }
        return;
    }
    let lum = luminance(centre.rgb);
    let sigma_l = 4.0 * sqrt(max(centre.a, 0.0)) + 1e-4;
    let kernel = array<f32, 3>(0.375, 0.25, 0.0625);
    var sum = centre.rgb * 0.140625;
    var var_sum = centre.a * 0.140625 * 0.140625;
    var w_sum = 0.140625;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            if x == 0 && y == 0 {
                continue;
            }
            let q = p + vec2(x, y) * i32(constants::STEP);
            if any(q < vec2(0)) || any(q >= size) {
                continue;
            }
            let qx = pixel_at(q);
            if qx.skip {
                continue;
            }
            let s = textureLoad(filter_in, q, 0);
            let w_z = exp(-abs(qx.view_z - px.view_z) / (0.02 * px.view_z * f32(constants::STEP) + 1e-3));
            let w_n = pow(max(dot(qx.normal, px.normal), 0.0), 64.0);
            let w_l = exp(-abs(luminance(s.rgb) - lum) / sigma_l);
            let w = kernel[abs(x)] * kernel[abs(y)] * w_z * w_n * w_l;
            sum += s.rgb * w;
            var_sum += s.a * w * w;
            w_sum += w;
        }
    }
    let filtered = sum / w_sum;
    @if(FINAL) {
        textureStore(view_output, p, vec4(filtered * px.albedo, 1.0));
    }
    @if(!FINAL) {
        textureStore(filter_out, p, vec4(filtered, var_sum / (w_sum * w_sum)));
    }
}
