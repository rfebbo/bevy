use bevy_asset::Handle;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
use bevy_mesh::Mesh;
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_reflect::{prelude::ReflectDefault, Reflect};
use bevy_render::sync_world::SyncToRenderWorld;
use bevy_transform::components::Transform;
use derive_more::derive::From;

/// A mesh component used for raytracing.
///
/// The mesh used in this component must have [`Mesh::enable_raytracing`] set to true,
/// use the following set of vertex attributes: `{POSITION, NORMAL, UV_0, TANGENT}`, use [`bevy_mesh::PrimitiveTopology::TriangleList`],
/// and use [`bevy_mesh::Indices::U32`].
///
/// The material used for this entity must be [`MeshMaterial3d<StandardMaterial>`].
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(MeshMaterial3d<StandardMaterial>, Transform, SyncToRenderWorld)]
pub struct RaytracingMesh3d(pub Handle<Mesh>);

/// On a [`RaytracingMesh3d`]: it casts no shadow from the directional lights (place-99).
///
/// For a stand-in seen only by the tracer — an emissive surface standing for a light Solari cannot
/// trace, or the black reflector shaping its beam — which would otherwise shadow the sun though
/// nothing is drawn there. Rays toward its own and other emissive surfaces still meet it.
#[derive(Component, Clone, Copy, Debug, Default, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct RaytracingNoSunShadow;

/// The instance mask bit that rays toward a directional light are cast with: an instance without it
/// casts no sun shadow ([`RaytracingNoSunShadow`]). Matches `RAY_MASK_SUN_SHADOW` in the shaders.
pub const RAY_MASK_SUN_SHADOW: u8 = 0x01;

/// The sky's light, for rays that leave the scene.
///
/// Without it a ray that hits nothing brings back nothing, and only the directional lights and
/// emissive meshes light the scene: shade under a roof or a tree is lit by bounce light alone. With
/// it, diffuse and specular indirect rays that escape return this radiance — zenith overhead, horizon
/// at the horizon, `ground` below it — and the sky comes through every gap it can reach.
///
/// Radiance, in the same units as emissive (a uniform sky of radiance `L` puts `π L` on level ground).
/// Absent, or black, is the upstream behaviour.
#[derive(bevy_ecs::resource::Resource, Clone, Copy, Debug, Reflect)]
#[reflect(Default, Clone)]
pub struct SolariSky {
    pub zenith: bevy_color::LinearRgba,
    pub horizon: bevy_color::LinearRgba,
    pub ground: bevy_color::LinearRgba,
    /// Which way is up for it (place-99: on a planet up is not `+Y`, and the half of the sky below
    /// `y = 0` was read as ground). Unit length; `+Y` by default.
    pub up: bevy_math::Vec3,
}

impl Default for SolariSky {
    /// Black: no sky (`LinearRgba`'s own default is white).
    fn default() -> Self {
        Self {
            zenith: bevy_color::LinearRgba::BLACK,
            horizon: bevy_color::LinearRgba::BLACK,
            ground: bevy_color::LinearRgba::BLACK,
            up: bevy_math::Vec3::Y,
        }
    }
}

impl bevy_render::extract_resource::ExtractResource for SolariSky {
    type Source = SolariSky;

    fn extract_resource(source: &Self::Source) -> Self {
        *source
    }
}
