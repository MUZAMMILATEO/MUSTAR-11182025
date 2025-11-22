#version 330 core

layout(location = 0) in vec3 in_vert;
layout(location = 1) in vec3 in_color;

uniform mat4 m_model;
uniform mat4 m_proj;
uniform mat4 m_camera;
uniform float u_alpha; // New uniform for transparency

out vec4 v_color;

void main() {
    gl_Position = m_proj * m_camera * m_model * vec4(in_vert, 1.0);
    v_color = vec4(in_color, u_alpha); // Pass color with alpha to fragment shader
}