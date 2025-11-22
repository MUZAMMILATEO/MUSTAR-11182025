#version 330 core

in vec4 v_color; // Now vec4 including alpha

out vec4 frag_color;

void main() {
    frag_color = v_color; // Use the color (and alpha) passed from vertex shader
}