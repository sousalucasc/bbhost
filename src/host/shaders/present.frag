#version 450
// What vkCmdBlitImage with a linear filter does to each pixel of its
// destination: sample the source at the pixel's centre through a view in the
// source's own format, and write it in the destination's. At one texel a
// pixel the centres meet and the copy is exact.
//
// `power`: the Gamma setting (host/present_pass.h), 1 the picture as it is.
layout(push_constant) uniform Push { layout(offset = 16) float power; } pc;
layout(set = 0, binding = 0) uniform sampler2D picture;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_colour;
void main() {
    vec4 c = textureLod(picture, v_uv, 0.0);
    if (pc.power != 1.0) c.rgb = pow(max(c.rgb, vec3(0.0)), vec3(pc.power));
    out_colour = c;
}
