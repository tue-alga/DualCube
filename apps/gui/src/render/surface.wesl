import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

// The parameters of the material (see `surface::SurfaceParams`).
struct SurfaceParams {
    // The box kept by the slice, in the world: the rest is cut away.
    keep_min: vec4<f32>,
    keep_max: vec4<f32>,
    // 0: unlit, 1: toon, 3: the ghost of the part cut away.
    shading: u32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> params: SurfaceParams;

// A surface in its vertex colors, sliced open; both sides are shaded alike.
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let position = in.world_position.xyz;
    let kept = all(position >= params.keep_min.xyz) && all(position <= params.keep_max.xyz);
    if params.shading == 3u {
        // The ghost: only the part cut away, its front side, a faint gray.
        if kept || !is_front {
            discard;
        }
        return vec4(0.5, 0.5, 0.5, 0.25);
    }
    if !kept {
        discard;
    }
    if params.shading == 0u {
        return in.color;
    }

    // The normal, towards the side that is seen.
    var normal = normalize(in.world_normal);
    if !is_front {
        normal = -normal;
    }
    let view_dir = normalize(view.world_position - position);

    // The toon light from the camera (as `bevy_toon`): in three bands, at least 0.6.
    let bands = 3.0;
    let toon = round(max(dot(normal, view_dir), 0.0) * bands) / bands;
    let min_brightness = 0.6;
    let light = toon * (1.0 - min_brightness) + min_brightness;

    return vec4(in.color.rgb * light, 1.0);
}
