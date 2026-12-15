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
/// nothing is drawn there. Rays toward emissive surfaces still meet it, within `STAND_IN_REACH` of the
/// light sampled (`sampling.wesl`), so one lamp's stand-in does not shadow another lamp.
#[derive(Component, Clone, Copy, Debug, Default, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct RaytracingNoSunShadow;

/// The instance mask bit that rays toward a directional light are cast with: an instance without it
/// casts no sun shadow ([`RaytracingNoSunShadow`]). Matches `RAY_MASK_SUN_SHADOW` in the shaders.
pub const RAY_MASK_SUN_SHADOW: u8 = 0x01;
