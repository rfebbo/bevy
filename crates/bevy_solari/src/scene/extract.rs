use super::{RaytracingMesh3d, RaytracingNoSunShadow, RAY_MASK_SUN_SHADOW};
use bevy_asset::{AssetId, Assets};
use bevy_derive::Deref;
use bevy_ecs::{
    lifecycle::RemovedComponents,
    resource::Resource,
    system::{Commands, Query},
};
use bevy_pbr::{MeshMaterial3d, PreviousGlobalTransform, StandardMaterial};
use bevy_platform::collections::HashMap;
use bevy_render::{extract_resource::ExtractResource, sync_world::RenderEntity, Extract};
use bevy_transform::components::GlobalTransform;

/// **The sun's cookie, in the render world** (place-99): the first directional light's
/// [`bevy_light::DirectionalLightTexture`], which the raster lights by (clustered decals) and the tracer ignored. Its
/// red channel scales what reaches a point from the directional lights, as the raster's does: cloud shadows.
#[derive(Resource, Clone, Copy, Debug)]
pub struct SolariSunCookie {
    pub image: AssetId<bevy_image::Image>,
    pub local_from_world: bevy_math::Mat4,
    pub tiled: bool,
}

pub fn extract_sun_cookie(
    cookies: Extract<Query<(&bevy_light::DirectionalLightTexture, &GlobalTransform), bevy_ecs::query::With<bevy_light::DirectionalLight>>>,
    mut commands: Commands,
) {
    match cookies.iter().next() {
        Some((cookie, transform)) => commands.insert_resource(SolariSunCookie {
            image: cookie.image.id(),
            local_from_world: transform.affine().inverse().into(),
            tiled: cookie.tiled,
        }),
        None => commands.remove_resource::<SolariSunCookie>(),
    }
}

/// An instance's mask in the TLAS, in the render world (place-99): see [`RaytracingNoSunShadow`].
#[derive(bevy_ecs::component::Component, Clone, Copy, Debug)]
pub struct RaytracingInstanceMask(pub u8);

pub fn extract_raytracing_scene(
    instances: Extract<
        Query<(
            RenderEntity,
            &RaytracingMesh3d,
            &MeshMaterial3d<StandardMaterial>,
            &GlobalTransform,
            Option<&PreviousGlobalTransform>,
            bevy_ecs::query::Has<RaytracingNoSunShadow>,
        )>,
    >,
    mut removed_raytracing_meshes: Extract<RemovedComponents<RaytracingMesh3d>>,
    render_entities: Extract<Query<RenderEntity>>,
    mut commands: Commands,
) {
    for main_entity in removed_raytracing_meshes.read() {
        if let Ok(render_entity) = render_entities.get(main_entity) {
            commands.entity(render_entity).remove::<RaytracingMesh3d>();
        }
    }

    for (render_entity, mesh, material, transform, previous_frame_transform, no_sun_shadow) in &instances {
        let mut commands = commands.entity(render_entity);
        let mask = RaytracingInstanceMask(if no_sun_shadow { 0xFF & !RAY_MASK_SUN_SHADOW } else { 0xFF });

        match previous_frame_transform.cloned() {
            Some(previous_frame_transform) => commands.insert((
                mesh.clone(),
                material.clone(),
                *transform,
                previous_frame_transform,
                mask,
            )),
            None => commands.insert((mesh.clone(), material.clone(), *transform, mask)),
        };
    }
}

#[derive(Resource, Deref, Default)]
pub struct StandardMaterialAssets(HashMap<AssetId<StandardMaterial>, StandardMaterial>);

impl ExtractResource for StandardMaterialAssets {
    type Source = Assets<StandardMaterial>;

    fn extract_resource(source: &Self::Source) -> Self {
        Self(
            source
                .iter()
                .map(|(asset_id, material)| (asset_id, material.clone()))
                .collect(),
        )
    }
}
