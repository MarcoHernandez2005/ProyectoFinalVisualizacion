/**
 * @file main.cpp
 * @brief Visualizador interactivo de campos escalares y vectoriales (gradiente)
 *        en OpenGL 4.1 Core.
 *
 * Proyecto Final - Visualizacion Cientifica (Semestre 27-1, FCiencias UNAM)
 * Autores: Hernandez Torres Marco Antonio y Morales Silva Libni Jael
 *
 * Caracteristicas principales:
 *  - Menu inicial con 3 funciones analiticas de R^2 -> R (cambiables en vivo).
 *  - Calculo de puntos minimo y maximo sobre la malla discreta con marcadores 3D.
 *  - Campo vectorial del gradiente representado con glifos 3D (flechas) orientados
 *    y escalados segun la magnitud ||grad(f)||.
 *  - 3 mapas de color para el campo escalar (Viridis, Plasma, Coolwarm) y
 *    3 mapas de color independientes para los glifos (Turbo, Inferno, Cividis).
 *  - Resolucion dinamica de la malla desde teclado.
 *  - Interfaz HUD nativa (telemetria, colorbars y controles) con fuente bitmap
 *    embebida en OpenGL 4.1, sin dependencias externas adicionales.
 *  - Ejes de coordenadas 3D y rejilla de referencia para contexto espacial.
 */

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

constexpr float PI = 3.14159265358979323846f;

// Valores por defecto de la camara orbital (usados al iniciar y con tecla R).
constexpr float kDefaultYaw    = 0.70f;
constexpr float kDefaultPitch  = 0.62f;
constexpr float kDefaultRadius = 9.2f;

// ============================================================================
// 1. ALGEBRA LINEAL MINIMA (Sin dependencia de GLM)
// ============================================================================

/** @brief Vector 3D simple con componentes de punto flotante. */
struct Vec3 {
    float x, y, z;
};

/** @brief Color RGBA normalizado en el rango [0, 1]. */
struct Vec4 {
    float r, g, b, a;
};

Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(const Vec3& a, float s)       { return {a.x * s, a.y * s, a.z * s}; }

float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float length(const Vec3& a) {
    return std::sqrt(dot(a, a));
}

Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return (l > 1e-6f) ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0.0f, 0.0f, 0.0f};
}

/**
 * @brief Matriz 4x4 almacenada en orden column-major (formato nativo de OpenGL).
 */
struct Mat4 {
    float m[16] = {};

    static Mat4 identity() {
        Mat4 r;
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }

    /** @brief Proyeccion en perspectiva estandar. */
    static Mat4 perspective(float fovRad, float aspect, float zNear, float zFar) {
        Mat4 r;
        float tanHalf = std::tan(fovRad / 2.0f);
        r.m[0]  = 1.0f / (aspect * tanHalf);
        r.m[5]  = 1.0f / tanHalf;
        r.m[10] = -(zFar + zNear) / (zFar - zNear);
        r.m[11] = -1.0f;
        r.m[14] = -(2.0f * zFar * zNear) / (zFar - zNear);
        return r;
    }

    /** @brief Matriz de vista que orienta la camara desde 'eye' hacia 'center'. */
    static Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
        Vec3 f = normalize(center - eye);
        Vec3 s = normalize(cross(f, up));
        Vec3 u = cross(s, f);
        Mat4 r = identity();
        r.m[0]  = s.x;  r.m[4]  = s.y;  r.m[8]  = s.z;
        r.m[1]  = u.x;  r.m[5]  = u.y;  r.m[9]  = u.z;
        r.m[2]  = -f.x; r.m[6]  = -f.y; r.m[10] = -f.z;
        r.m[12] = -dot(s, eye);
        r.m[13] = -dot(u, eye);
        r.m[14] =  dot(f, eye);
        return r;
    }

    /** @brief Producto matricial a * b. */
    static Mat4 multiply(const Mat4& a, const Mat4& b) {
        Mat4 r;
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a.m[k * 4 + row] * b.m[c * 4 + k];
                }
                r.m[c * 4 + row] = sum;
            }
        }
        return r;
    }
};

// ============================================================================
// 2. SHADERS GLSL 4.10 CORE (Escena 3D e Interfaz 2D)
// ============================================================================

/**
 * @brief Vertex shader para la escena 3D.
 * Atributos por vertice (stride = 7 floats):
 *   location 0 -> posicion (x, y, z)
 *   location 1 -> normal unitaria (nx, ny, nz)
 *   location 2 -> valor escalar normalizado en [0, 1] para el mapa de color
 */
const char* kVertShader3D = R"(
    #version 410 core
    layout (location = 0) in vec3 aPos;
    layout (location = 1) in vec3 aNormal;
    layout (location = 2) in float aValue;

    uniform mat4 uMVP;
    out vec3 vNormal;
    out float vValue;

    void main() {
        gl_Position = uMVP * vec4(aPos, 1.0);
        vNormal = aNormal;
        vValue = aValue;
    }
)";

/**
 * @brief Fragment shader para la escena 3D.
 * Soporta:
 *   - 6 paletas cientificas interpoladas linealmente en 5 paradas (0..2 campo, 3..5 glifos).
 *   - Color solido (marcadores de min/max, ejes y rejilla).
 *   - Modo sin iluminacion (uUnlit = 1) y transparencia (uAlpha) para guias espaciales.
 */
const char* kFragShader3D = R"(
    #version 410 core
    in vec3 vNormal;
    in float vValue;

    uniform int uColormap;
    uniform int uUseSolid;
    uniform int uUnlit;
    uniform float uAlpha;
    uniform vec3 uSolidColor;
    uniform vec3 uLightDir;

    out vec4 FragColor;

    vec3 sample5(float t, vec3 c0, vec3 c1, vec3 c2, vec3 c3, vec3 c4) {
        t = clamp(t, 0.0, 1.0) * 4.0;
        if (t < 1.0) return mix(c0, c1, t);
        if (t < 2.0) return mix(c1, c2, t - 1.0);
        if (t < 3.0) return mix(c2, c3, t - 2.0);
        return mix(c3, c4, t - 3.0);
    }

    vec3 applyColormap(int id, float t) {
        if (id == 0) { // Viridis (campo escalar 1)
            return sample5(t,
                vec3(0.267, 0.005, 0.329), vec3(0.229, 0.322, 0.546),
                vec3(0.128, 0.567, 0.551), vec3(0.369, 0.789, 0.383),
                vec3(0.993, 0.906, 0.144));
        } else if (id == 1) { // Plasma (campo escalar 2)
            return sample5(t,
                vec3(0.050, 0.030, 0.528), vec3(0.494, 0.012, 0.658),
                vec3(0.798, 0.280, 0.470), vec3(0.973, 0.580, 0.254),
                vec3(0.940, 0.975, 0.131));
        } else if (id == 2) { // Coolwarm (campo escalar 3)
            return sample5(t,
                vec3(0.230, 0.299, 0.754), vec3(0.553, 0.690, 0.996),
                vec3(0.865, 0.865, 0.865), vec3(0.957, 0.596, 0.478),
                vec3(0.706, 0.016, 0.150));
        } else if (id == 3) { // Turbo (glifos 1)
            return sample5(t,
                vec3(0.190, 0.072, 0.232), vec3(0.251, 0.588, 0.957),
                vec3(0.184, 0.898, 0.463), vec3(0.961, 0.761, 0.157),
                vec3(0.478, 0.016, 0.012));
        } else if (id == 4) { // Inferno (glifos 2)
            return sample5(t,
                vec3(0.001, 0.001, 0.014), vec3(0.341, 0.063, 0.429),
                vec3(0.735, 0.216, 0.330), vec3(0.978, 0.558, 0.035),
                vec3(0.988, 0.998, 0.645));
        } else { // Cividis (glifos 3)
            return sample5(t,
                vec3(0.000, 0.135, 0.305), vec3(0.257, 0.306, 0.423),
                vec3(0.486, 0.482, 0.471), vec3(0.741, 0.686, 0.435),
                vec3(0.996, 0.910, 0.216));
        }
    }

    void main() {
        vec3 base = (uUseSolid == 1) ? uSolidColor : applyColormap(uColormap, vValue);
        if (uUnlit == 1) {
            FragColor = vec4(base, uAlpha);
            return;
        }
        // Iluminacion difusa bilateral (abs) para que ambos lados de la malla se distingan.
        vec3 n = normalize(vNormal);
        vec3 l = normalize(uLightDir);
        float diff = abs(dot(n, l));
        float lit = 0.38 + 0.62 * diff;
        FragColor = vec4(base * lit, uAlpha);
    }
)";

/**
 * @brief Vertex shader 2D para el HUD (coordenadas en pixeles desde esquina superior izquierda).
 */
const char* kVertShaderUI = R"(
    #version 410 core
    layout (location = 0) in vec2 aPos;
    layout (location = 1) in vec2 aUV;
    layout (location = 2) in vec4 aColor;

    uniform vec2 uViewport;
    out vec2 vUV;
    out vec4 vColor;

    void main() {
        vec2 ndc = vec2(
            (aPos.x / uViewport.x) * 2.0 - 1.0,
            1.0 - (aPos.y / uViewport.y) * 2.0
        );
        gl_Position = vec4(ndc, 0.0, 1.0);
        vUV = aUV;
        vColor = aColor;
    }
)";

/**
 * @brief Fragment shader 2D: dibuja rectangulos/degradados solidos o texto bitmap texturizado.
 */
const char* kFragShaderUI = R"(
    #version 410 core
    in vec2 vUV;
    in vec4 vColor;

    uniform int uIsText;
    uniform sampler2D uFontAtlas;
    out vec4 FragColor;

    void main() {
        if (uIsText == 1) {
            float cov = texture(uFontAtlas, vUV).r;
            if (cov < 0.1) discard;
            FragColor = vec4(vColor.rgb, vColor.a * cov);
        } else {
            FragColor = vColor;
        }
    }
)";

// ============================================================================
// 3. COLORMAPS EN CPU (Exactamente identicos al shader para dibujar colorbars)
// ============================================================================

Vec3 mixVec3(const Vec3& a, const Vec3& b, float t) {
    return {
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t
    };
}

Vec3 sample5CPU(float t, const Vec3& c0, const Vec3& c1, const Vec3& c2,
                const Vec3& c3, const Vec3& c4) {
    t = std::clamp(t, 0.0f, 1.0f) * 4.0f;
    if (t < 1.0f) return mixVec3(c0, c1, t);
    if (t < 2.0f) return mixVec3(c1, c2, t - 1.0f);
    if (t < 3.0f) return mixVec3(c2, c3, t - 2.0f);
    return mixVec3(c3, c4, t - 3.0f);
}

Vec3 applyColormapCPU(int id, float t) {
    if (id == 0) {
        return sample5CPU(t,
            {0.267f, 0.005f, 0.329f}, {0.229f, 0.322f, 0.546f},
            {0.128f, 0.567f, 0.551f}, {0.369f, 0.789f, 0.383f},
            {0.993f, 0.906f, 0.144f});
    } else if (id == 1) {
        return sample5CPU(t,
            {0.050f, 0.030f, 0.528f}, {0.494f, 0.012f, 0.658f},
            {0.798f, 0.280f, 0.470f}, {0.973f, 0.580f, 0.254f},
            {0.940f, 0.975f, 0.131f});
    } else if (id == 2) {
        return sample5CPU(t,
            {0.230f, 0.299f, 0.754f}, {0.553f, 0.690f, 0.996f},
            {0.865f, 0.865f, 0.865f}, {0.957f, 0.596f, 0.478f},
            {0.706f, 0.016f, 0.150f});
    } else if (id == 3) {
        return sample5CPU(t,
            {0.190f, 0.072f, 0.232f}, {0.251f, 0.588f, 0.957f},
            {0.184f, 0.898f, 0.463f}, {0.961f, 0.761f, 0.157f},
            {0.478f, 0.016f, 0.012f});
    } else if (id == 4) {
        return sample5CPU(t,
            {0.001f, 0.001f, 0.014f}, {0.341f, 0.063f, 0.429f},
            {0.735f, 0.216f, 0.330f}, {0.978f, 0.558f, 0.035f},
            {0.988f, 0.998f, 0.645f});
    } else {
        return sample5CPU(t,
            {0.000f, 0.135f, 0.305f}, {0.257f, 0.306f, 0.423f},
            {0.486f, 0.482f, 0.471f}, {0.741f, 0.686f, 0.435f},
            {0.996f, 0.910f, 0.216f});
    }
}

// ============================================================================
// 4. FUENTE BITMAP 5x7 EMBEBIDA (Atlas 96x48 en textura GL_RED, sin archivos)
// ============================================================================

struct BitmapGlyph {
    char ch;
    uint8_t rows[7];
};

// Cada fila contiene 5 bits (de izquierda a derecha) para el glifo correspondiente.
static constexpr BitmapGlyph kFont[] = {
    {' ', {0b00000,0b00000,0b00000,0b00000,0b00000,0b00000,0b00000}},
    {'!', {0b00100,0b00100,0b00100,0b00100,0b00100,0b00000,0b00100}},
    {'(', {0b00010,0b00100,0b01000,0b01000,0b01000,0b00100,0b00010}},
    {')', {0b01000,0b00100,0b00010,0b00010,0b00010,0b00100,0b01000}},
    {'*', {0b00000,0b00100,0b10101,0b01110,0b10101,0b00100,0b00000}},
    {'+', {0b00000,0b00100,0b00100,0b11111,0b00100,0b00100,0b00000}},
    {',', {0b00000,0b00000,0b00000,0b00000,0b00110,0b00100,0b01000}},
    {'-', {0b00000,0b00000,0b00000,0b11111,0b00000,0b00000,0b00000}},
    {'.', {0b00000,0b00000,0b00000,0b00000,0b00000,0b01100,0b01100}},
    {'/', {0b00001,0b00010,0b00010,0b00100,0b01000,0b01000,0b10000}},
    {':', {0b00000,0b01100,0b01100,0b00000,0b01100,0b01100,0b00000}},
    {'=', {0b00000,0b00000,0b11111,0b00000,0b11111,0b00000,0b00000}},
    {'[', {0b01110,0b01000,0b01000,0b01000,0b01000,0b01000,0b01110}},
    {']', {0b01110,0b00010,0b00010,0b00010,0b00010,0b00010,0b01110}},
    {'^', {0b00100,0b01010,0b10001,0b00000,0b00000,0b00000,0b00000}},
    {'_', {0b00000,0b00000,0b00000,0b00000,0b00000,0b00000,0b11111}},
    {'|', {0b00100,0b00100,0b00100,0b00100,0b00100,0b00100,0b00100}},
    {'0', {0b01110,0b10001,0b10011,0b10101,0b11001,0b10001,0b01110}},
    {'1', {0b00100,0b01100,0b00100,0b00100,0b00100,0b00100,0b01110}},
    {'2', {0b01110,0b10001,0b00001,0b00110,0b01000,0b10000,0b11111}},
    {'3', {0b11110,0b00001,0b00001,0b01110,0b00001,0b00001,0b11110}},
    {'4', {0b00010,0b00110,0b01010,0b10010,0b11111,0b00010,0b00010}},
    {'5', {0b11111,0b10000,0b11110,0b00001,0b00001,0b10001,0b01110}},
    {'6', {0b00110,0b01000,0b10000,0b11110,0b10001,0b10001,0b01110}},
    {'7', {0b11111,0b00001,0b00010,0b00100,0b01000,0b01000,0b01000}},
    {'8', {0b01110,0b10001,0b10001,0b01110,0b10001,0b10001,0b01110}},
    {'9', {0b01110,0b10001,0b10001,0b01111,0b00001,0b00010,0b01100}},
    {'A', {0b01110,0b10001,0b10001,0b11111,0b10001,0b10001,0b10001}},
    {'B', {0b11110,0b10001,0b10001,0b11110,0b10001,0b10001,0b11110}},
    {'C', {0b01110,0b10001,0b10000,0b10000,0b10000,0b10001,0b01110}},
    {'D', {0b11100,0b10010,0b10001,0b10001,0b10001,0b10010,0b11100}},
    {'E', {0b11111,0b10000,0b10000,0b11110,0b10000,0b10000,0b11111}},
    {'F', {0b11111,0b10000,0b10000,0b11110,0b10000,0b10000,0b10000}},
    {'G', {0b01110,0b10001,0b10000,0b10111,0b10001,0b10001,0b01110}},
    {'H', {0b10001,0b10001,0b10001,0b11111,0b10001,0b10001,0b10001}},
    {'I', {0b01110,0b00100,0b00100,0b00100,0b00100,0b00100,0b01110}},
    {'J', {0b00111,0b00010,0b00010,0b00010,0b10010,0b10010,0b01100}},
    {'K', {0b10001,0b10010,0b10100,0b11000,0b10100,0b10010,0b10001}},
    {'L', {0b10000,0b10000,0b10000,0b10000,0b10000,0b10000,0b11111}},
    {'M', {0b10001,0b11011,0b10101,0b10101,0b10001,0b10001,0b10001}},
    {'N', {0b10001,0b11001,0b10101,0b10011,0b10001,0b10001,0b10001}},
    {'O', {0b01110,0b10001,0b10001,0b10001,0b10001,0b10001,0b01110}},
    {'P', {0b11110,0b10001,0b10001,0b11110,0b10000,0b10000,0b10000}},
    {'Q', {0b01110,0b10001,0b10001,0b10001,0b10101,0b10010,0b01101}},
    {'R', {0b11110,0b10001,0b10001,0b11110,0b10100,0b10010,0b10001}},
    {'S', {0b01111,0b10000,0b10000,0b01110,0b00001,0b00001,0b11110}},
    {'T', {0b11111,0b00100,0b00100,0b00100,0b00100,0b00100,0b00100}},
    {'U', {0b10001,0b10001,0b10001,0b10001,0b10001,0b10001,0b01110}},
    {'V', {0b10001,0b10001,0b10001,0b10001,0b10001,0b01010,0b00100}},
    {'W', {0b10001,0b10001,0b10001,0b10101,0b10101,0b11011,0b10001}},
    {'X', {0b10001,0b10001,0b01010,0b00100,0b01010,0b10001,0b10001}},
    {'Y', {0b10001,0b10001,0b01010,0b00100,0b00100,0b00100,0b00100}},
    {'Z', {0b11111,0b00001,0b00010,0b00100,0b01000,0b10000,0b11111}},
    {'a', {0b00000,0b00000,0b01110,0b00001,0b01111,0b10001,0b01111}},
    {'b', {0b10000,0b10000,0b11110,0b10001,0b10001,0b10001,0b11110}},
    {'c', {0b00000,0b00000,0b01110,0b10000,0b10000,0b10001,0b01110}},
    {'d', {0b00001,0b00001,0b01111,0b10001,0b10001,0b10001,0b01111}},
    {'e', {0b00000,0b00000,0b01110,0b10001,0b11111,0b10000,0b01110}},
    {'f', {0b00110,0b01001,0b01000,0b11100,0b01000,0b01000,0b01000}},
    {'g', {0b00000,0b01111,0b10001,0b10001,0b01111,0b00001,0b01110}},
    {'h', {0b10000,0b10000,0b11110,0b10001,0b10001,0b10001,0b10001}},
    {'i', {0b00100,0b00000,0b01100,0b00100,0b00100,0b00100,0b01110}},
    {'j', {0b00010,0b00000,0b00110,0b00010,0b00010,0b10010,0b01100}},
    {'k', {0b10000,0b10000,0b10010,0b10100,0b11000,0b10100,0b10010}},
    {'l', {0b01100,0b00100,0b00100,0b00100,0b00100,0b00100,0b01110}},
    {'m', {0b00000,0b00000,0b11010,0b10101,0b10101,0b10001,0b10001}},
    {'n', {0b00000,0b00000,0b11110,0b10001,0b10001,0b10001,0b10001}},
    {'o', {0b00000,0b00000,0b01110,0b10001,0b10001,0b10001,0b01110}},
    {'p', {0b00000,0b00000,0b11110,0b10001,0b11110,0b10000,0b10000}},
    {'q', {0b00000,0b00000,0b01111,0b10001,0b01111,0b00001,0b00001}},
    {'r', {0b00000,0b00000,0b10110,0b11001,0b10000,0b10000,0b10000}},
    {'s', {0b00000,0b00000,0b01111,0b10000,0b01110,0b00001,0b11110}},
    {'t', {0b01000,0b01000,0b11100,0b01000,0b01000,0b01001,0b00110}},
    {'u', {0b00000,0b00000,0b10001,0b10001,0b10001,0b10011,0b01101}},
    {'v', {0b00000,0b00000,0b10001,0b10001,0b10001,0b01010,0b00100}},
    {'w', {0b00000,0b00000,0b10001,0b10001,0b10101,0b10101,0b01010}},
    {'x', {0b00000,0b00000,0b10001,0b01010,0b00100,0b01010,0b10001}},
    {'y', {0b00000,0b00000,0b10001,0b10001,0b01111,0b00001,0b01110}},
    {'z', {0b00000,0b00000,0b11111,0b00010,0b00100,0b01000,0b11111}},
};

/**
 * @brief Empaqueta kFont en una textura OpenGL de un canal (96x48 px, celdas 6x8).
 * Usar GL_NEAREST garantiza texto pixel-crisp en cualquier resolucion.
 */
GLuint createFontAtlasTexture() {
    constexpr int kAtlasW = 16 * 6;
    constexpr int kAtlasH = 6 * 8;
    std::vector<uint8_t> pixels(static_cast<size_t>(kAtlasW * kAtlasH), 0);

    for (const auto& g : kFont) {
        int idx = static_cast<unsigned char>(g.ch) - 32;
        if (idx < 0 || idx >= 96) continue;
        int cellX = (idx % 16) * 6;
        int cellY = (idx / 16) * 8;
        for (int row = 0; row < 7; ++row) {
            for (int col = 0; col < 5; ++col) {
                if (g.rows[row] & (1u << (4 - col))) {
                    pixels[static_cast<size_t>((cellY + row) * kAtlasW + (cellX + col))] = 255;
                }
            }
        }
    }

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, kAtlasW, kAtlasH, 0,
                 GL_RED, GL_UNSIGNED_BYTE, pixels.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

// ============================================================================
// 5. DEFINICION DE FUNCIONES R^2 -> R Y SUS GRADIENTES ANALITICOS
// ============================================================================

/**
 * @brief Descriptor de una funcion escalar f(x, y) y su gradiente exacto.
 */
struct ScalarFunc {
    const char* name;        ///< Nombre descriptivo mostrado en HUD/titulo.
    const char* formula;     ///< Formula legible (ASCII) para HUD y consola.
    float minCoord;          ///< Limite inferior del dominio [minCoord, maxCoord]^2.
    float maxCoord;          ///< Limite superior del dominio.
    float heightScale;       ///< Factor vertical para mejorar lectura visual en 3D.
    float (*eval)(float x, float y);
    void  (*grad)(float x, float y, float& gx, float& gy);
};

// Funcion 1: f(x,y) = sin(x) * cos(y)
float f1Eval(float x, float y) { return std::sin(x) * std::cos(y); }
void f1Grad(float x, float y, float& gx, float& gy) {
    gx =  std::cos(x) * std::cos(y);
    gy = -std::sin(x) * std::sin(y);
}

// Funcion 2: f(x,y) = x * exp(-(x^2 + y^2))
float f2Eval(float x, float y) { return x * std::exp(-(x * x + y * y)); }
void f2Grad(float x, float y, float& gx, float& gy) {
    float e = std::exp(-(x * x + y * y));
    gx = (1.0f - 2.0f * x * x) * e;
    gy = -2.0f * x * y * e;
}

// Funcion 3: f(x,y) = sin(r^2) * exp(-0.2 * r^2), con r^2 = x^2 + y^2
float f3Eval(float x, float y) {
    float r2 = x * x + y * y;
    return std::sin(r2) * std::exp(-0.2f * r2);
}
void f3Grad(float x, float y, float& gx, float& gy) {
    float r2 = x * x + y * y;
    float df = 2.0f * (std::cos(r2) - 0.2f * std::sin(r2)) * std::exp(-0.2f * r2);
    gx = df * x;
    gy = df * y;
}

const ScalarFunc kFunctions[3] = {
    {"Ondas periodicas",        "sin(x)*cos(y)",          -PI,   PI,   0.8f, f1Eval, f1Grad},
    {"Dipolo gaussiano",        "x*exp(-(x^2+y^2))",      -2.5f, 2.5f, 2.2f, f2Eval, f2Grad},
    {"Onda radial amortiguada", "sin(r^2)*exp(-0.2*r^2)", -2.5f, 2.5f, 1.2f, f3Eval, f3Grad},
};

const char* kScalarCmapNames[3] = {"Viridis", "Plasma", "Coolwarm"};
const char* kGlyphCmapNames[3]  = {"Turbo", "Inferno", "Cividis"};

// ============================================================================
// 6. ESTADO GLOBAL DE LA APLICACION Y RECURSOS OPENGL
// ============================================================================

struct AppState {
    // Parametros interactivos
    int funcIdx = 0;         ///< Indice de funcion activa (0..2).
    int resolution = 40;     ///< Subdivisiones por lado de la malla [8..120].
    int scalarCmap = 0;      ///< Mapa de color del campo escalar (0..2).
    int glyphCmap = 0;       ///< Mapa de color de glifos (0..2 -> shader ID 3..5).
    bool mode3D = true;      ///< true: relieve 3D | false: vista plana 2D.
    bool showGlyphs = true;  ///< Visibilidad de las flechas del gradiente.
    bool wireframe = false;  ///< Modo malla alambrica para el campo escalar.
    bool showAxes = true;    ///< Visibilidad de ejes 3D y rejilla de referencia.
    bool showHUD = true;     ///< Visibilidad de paneles informativos en pantalla.
    bool needsRebuild = true;

    // Estadisticas calculadas sobre la malla activa
    float minVal = 0.0f, maxVal = 0.0f;
    float minX = 0.0f, minY = 0.0f;
    float maxX = 0.0f, maxY = 0.0f;
    float maxGrad = 0.0f;
    int glyphCount = 0;
    Vec3 minPos{0.0f, 0.0f, 0.0f};
    Vec3 maxPos{0.0f, 0.0f, 0.0f};

    // Camara orbital
    float yaw = kDefaultYaw;
    float pitch = kDefaultPitch;
    float radius = kDefaultRadius;
    bool dragging = false;
    double lastX = 0.0, lastY = 0.0;
    int fbWidth = 1280, fbHeight = 800;

    // Objetos OpenGL de geometria 3D
    GLuint surfVAO = 0, surfVBO = 0, surfEBO = 0;
    GLsizei surfIndexCount = 0;

    GLuint glyphVAO = 0, glyphVBO = 0;
    GLsizei glyphVertCount = 0;

    GLuint minVAO = 0, minVBO = 0;
    GLuint maxVAO = 0, maxVBO = 0;
    GLsizei markerVertCount = 0;

    GLuint gridVAO = 0, gridVBO = 0;
    GLsizei gridVertCount = 0;

    GLuint axesVAO = 0, axesVBO = 0;
    GLsizei axesVertCount = 0;

    GLuint stemVAO = 0, stemVBO = 0;

    // Objetos OpenGL de la interfaz 2D
    GLuint hudVAO = 0, hudVBO = 0;
    GLuint fontTex = 0;
};

// ============================================================================
// 7. CONSTRUCCION DE GEOMETRIA 3D (Superficie, Glifos, Marcadores y Ejes)
// ============================================================================

/** @brief Agrega un vertice con formato (pos, normal, valor) al buffer intercalado. */
void pushVert(std::vector<float>& buf, const Vec3& p, const Vec3& n, float v) {
    buf.push_back(p.x); buf.push_back(p.y); buf.push_back(p.z);
    buf.push_back(n.x); buf.push_back(n.y); buf.push_back(n.z);
    buf.push_back(v);
}

/** @brief Agrega un triangulo plano calculando su normal mediante producto cruz. */
void pushTri(std::vector<float>& buf, const Vec3& p0, const Vec3& p1, const Vec3& p2, float v) {
    Vec3 n = normalize(cross(p1 - p0, p2 - p0));
    pushVert(buf, p0, n, v);
    pushVert(buf, p1, n, v);
    pushVert(buf, p2, n, v);
}

/** @brief Agrega un segmento de linea (usado para rejilla, ejes y soportes de extremos). */
void pushLine(std::vector<float>& buf, const Vec3& p0, const Vec3& p1) {
    Vec3 up{0.0f, 1.0f, 0.0f};
    pushVert(buf, p0, up, 0.0f);
    pushVert(buf, p1, up, 0.0f);
}

/**
 * @brief Construye un glifo 3D en forma de flecha (cuerpo prismatico + cabeza piramidal)
 *        orientado en la direccion tangente del gradiente sobre la superficie.
 */
void addArrowGlyph(std::vector<float>& buf, const Vec3& pos, const Vec3& fwd,
                   const Vec3& up, float len, float cell, float t) {
    Vec3 right = normalize(cross(fwd, up));
    if (length(right) < 1e-5f) return;

    float shaftLen = len * 0.60f;
    float shaftW   = cell * 0.05f;
    float headW    = cell * 0.14f;
    float thick    = cell * 0.04f;

    Vec3 tail = pos - fwd * (len * 0.45f);
    Vec3 neck = tail + fwd * shaftLen;
    Vec3 tip  = tail + fwd * len;

    // Vastago (prisma rectangular)
    Vec3 tLB = tail - right * shaftW;
    Vec3 tRB = tail + right * shaftW;
    Vec3 nLB = neck - right * shaftW;
    Vec3 nRB = neck + right * shaftW;
    Vec3 tLT = tLB + up * thick;
    Vec3 tRT = tRB + up * thick;
    Vec3 nLT = nLB + up * thick;
    Vec3 nRT = nRB + up * thick;

    pushTri(buf, tLT, nLT, nRT, t); pushTri(buf, tLT, nRT, tRT, t);
    pushTri(buf, tLB, nRB, nLB, t); pushTri(buf, tLB, tRB, nRB, t);
    pushTri(buf, tLB, nLB, nLT, t); pushTri(buf, tLB, nLT, tLT, t);
    pushTri(buf, tRB, tRT, nRT, t); pushTri(buf, tRB, nRT, nRB, t);

    // Punta (piramide triangular-cuadrada)
    Vec3 hLB = neck - right * headW;
    Vec3 hRB = neck + right * headW;
    Vec3 hLT = hLB + up * (thick * 1.25f);
    Vec3 hRT = hRB + up * (thick * 1.25f);
    Vec3 tipM = tip + up * (thick * 0.4f);

    pushTri(buf, hLT, tipM, hRT, t);
    pushTri(buf, hLB, hRB, tipM, t);
    pushTri(buf, hLB, tipM, hLT, t);
    pushTri(buf, hRB, hRT, tipM, t);
    pushTri(buf, hLB, hLT, hRT, t);
    pushTri(buf, hLB, hRT, hRB, t);
}

/** @brief Genera un octaedro para senalar visualmente los puntos minimo y maximo. */
void addOctahedron(std::vector<float>& buf, const Vec3& c, float s) {
    Vec3 px{c.x + s, c.y, c.z}, nx{c.x - s, c.y, c.z};
    Vec3 py{c.x, c.y + s, c.z}, ny{c.x, c.y - s, c.z};
    Vec3 pz{c.x, c.y, c.z + s}, nz{c.x, c.y, c.z - s};
    pushTri(buf, py, pz, px, 0.0f); pushTri(buf, py, px, nz, 0.0f);
    pushTri(buf, py, nz, nx, 0.0f); pushTri(buf, py, nx, pz, 0.0f);
    pushTri(buf, ny, px, pz, 0.0f); pushTri(buf, ny, nz, px, 0.0f);
    pushTri(buf, ny, nx, nz, 0.0f); pushTri(buf, ny, pz, nx, 0.0f);
}

/** @brief Configura el layout intercalado (pos3, normal3, val1) en el VAO enlazado. */
void setupVertexLayout3D() {
    constexpr GLsizei stride = 7 * sizeof(float);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);
}

/** @brief Actualiza el titulo de la ventana con un resumen compacto del estado actual. */
void updateWindowTitle(GLFWwindow* window, const AppState& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "Visualizacion | " << kFunctions[s.funcIdx].name
        << " | Res: " << s.resolution << "x" << s.resolution
        << " | Min: " << s.minVal << " Max: " << s.maxVal
        << " | Campo: " << kScalarCmapNames[s.scalarCmap]
        << " | Glifos: " << kGlyphCmapNames[s.glyphCmap]
        << (s.mode3D ? " | 3D" : " | 2D");
    glfwSetWindowTitle(window, oss.str().c_str());
}

/**
 * @brief Regenera los buffers de OpenGL para la funcion, resolucion y modo actuales:
 *  1. Muestreo escalar + busqueda de minimo y maximo.
 *  2. Malla indexada del plano/superficie con normales analiticas.
 *  3. Arreglo de vectores del gradiente y geometria de glifos 3D.
 *  4. Octaedros de min/max con linea de anclaje hacia la superficie.
 *  5. Rejilla de referencia y ejes de coordenadas.
 */
void rebuildScene(GLFWwindow* window, AppState& s) {
    const ScalarFunc& fn = kFunctions[s.funcIdx];
    const int res = s.resolution;
    const float span = fn.maxCoord - fn.minCoord;
    const float step = span / static_cast<float>(res);

    // 1. Muestreo de f(x, y) y calculo de extremos globales sobre la malla
    const int side = res + 1;
    std::vector<float> zGrid(static_cast<size_t>(side * side));
    s.minVal = std::numeric_limits<float>::max();
    s.maxVal = std::numeric_limits<float>::lowest();

    for (int j = 0; j < side; ++j) {
        float y = fn.minCoord + j * step;
        for (int i = 0; i < side; ++i) {
            float x = fn.minCoord + i * step;
            float z = fn.eval(x, y);
            zGrid[static_cast<size_t>(j * side + i)] = z;
            if (z < s.minVal) { s.minVal = z; s.minX = x; s.minY = y; }
            if (z > s.maxVal) { s.maxVal = z; s.maxX = x; s.maxY = y; }
        }
    }

    // 2. Vertices e indices del campo escalar (mapeo: x->X, f(x,y)->Y, y->Z)
    float range = std::max(s.maxVal - s.minVal, 1e-6f);
    std::vector<float> surfVerts;
    surfVerts.reserve(static_cast<size_t>(side * side * 7));

    for (int j = 0; j < side; ++j) {
        float y = fn.minCoord + j * step;
        for (int i = 0; i < side; ++i) {
            float x = fn.minCoord + i * step;
            float z = zGrid[static_cast<size_t>(j * side + i)];
            float gx = 0.0f, gy = 0.0f;
            fn.grad(x, y, gx, gy);

            Vec3 pos{x, s.mode3D ? z * fn.heightScale : 0.0f, y};
            Vec3 norm = s.mode3D
                ? normalize(Vec3{-gx * fn.heightScale, 1.0f, -gy * fn.heightScale})
                : Vec3{0.0f, 1.0f, 0.0f};
            float t = (z - s.minVal) / range;
            pushVert(surfVerts, pos, norm, t);
        }
    }

    std::vector<unsigned int> surfIdx;
    surfIdx.reserve(static_cast<size_t>(res * res * 6));
    for (int j = 0; j < res; ++j) {
        for (int i = 0; i < res; ++i) {
            unsigned int v0 = static_cast<unsigned int>(j * side + i);
            unsigned int v1 = v0 + 1;
            unsigned int v2 = v0 + static_cast<unsigned int>(side);
            unsigned int v3 = v2 + 1;
            surfIdx.push_back(v0); surfIdx.push_back(v2); surfIdx.push_back(v1);
            surfIdx.push_back(v1); surfIdx.push_back(v2); surfIdx.push_back(v3);
        }
    }

    glBindVertexArray(s.surfVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.surfVBO);
    glBufferData(GL_ARRAY_BUFFER, surfVerts.size() * sizeof(float), surfVerts.data(), GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s.surfEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, surfIdx.size() * sizeof(unsigned int), surfIdx.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();
    s.surfIndexCount = static_cast<GLsizei>(surfIdx.size());

    // 3. Arreglo de gradientes y construccion de glifos 3D (limitado a 18x18 para legibilidad)
    int glyphRes = std::min(res, 18);
    float gStep = span / static_cast<float>(glyphRes);
    struct GradSample { float x, y, z, gx, gy, mag; };
    std::vector<GradSample> samples;
    samples.reserve(static_cast<size_t>((glyphRes + 1) * (glyphRes + 1)));
    s.maxGrad = 1e-6f;

    for (int j = 0; j <= glyphRes; ++j) {
        float y = fn.minCoord + j * gStep;
        for (int i = 0; i <= glyphRes; ++i) {
            float x = fn.minCoord + i * gStep;
            float gx = 0.0f, gy = 0.0f;
            fn.grad(x, y, gx, gy);
            float mag = std::sqrt(gx * gx + gy * gy);
            s.maxGrad = std::max(s.maxGrad, mag);
            samples.push_back({x, y, fn.eval(x, y), gx, gy, mag});
        }
    }

    std::vector<float> glyphVerts;
    s.glyphCount = 0;
    for (const auto& sp : samples) {
        if (sp.mag < 1e-4f) continue;
        float tGrad = std::clamp(sp.mag / s.maxGrad, 0.0f, 1.0f);
        Vec3 basePos{sp.x, s.mode3D ? sp.z * fn.heightScale : 0.0f, sp.y};
        Vec3 up = s.mode3D
            ? normalize(Vec3{-sp.gx * fn.heightScale, 1.0f, -sp.gy * fn.heightScale})
            : Vec3{0.0f, 1.0f, 0.0f};
        Vec3 fwd = s.mode3D
            ? normalize(Vec3{sp.gx, (sp.gx * sp.gx + sp.gy * sp.gy) * fn.heightScale, sp.gy})
            : normalize(Vec3{sp.gx, 0.0f, sp.gy});

        float arrowLen = gStep * (0.28f + 0.60f * tGrad);
        // Se eleva 0.045 unidades sobre la normal para evitar z-fighting con la malla.
        addArrowGlyph(glyphVerts, basePos + up * 0.045f, fwd, up, arrowLen, gStep, tGrad);
        ++s.glyphCount;
    }

    glBindVertexArray(s.glyphVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.glyphVBO);
    if (!glyphVerts.empty()) {
        glBufferData(GL_ARRAY_BUFFER, glyphVerts.size() * sizeof(float), glyphVerts.data(), GL_DYNAMIC_DRAW);
    }
    setupVertexLayout3D();
    s.glyphVertCount = static_cast<GLsizei>(glyphVerts.size() / 7);

    // 4. Marcadores de minimo (magenta) y maximo (verde) + vastago de anclaje
    Vec3 minSurface{s.minX, s.mode3D ? s.minVal * fn.heightScale : 0.0f, s.minY};
    Vec3 maxSurface{s.maxX, s.mode3D ? s.maxVal * fn.heightScale : 0.0f, s.maxY};
    s.minPos = minSurface + Vec3{0.0f, 0.20f, 0.0f};
    s.maxPos = maxSurface + Vec3{0.0f, 0.20f, 0.0f};

    std::vector<float> minVerts, maxVerts, stemVerts;
    addOctahedron(minVerts, s.minPos, 0.13f);
    addOctahedron(maxVerts, s.maxPos, 0.13f);
    pushLine(stemVerts, minSurface, s.minPos);
    pushLine(stemVerts, maxSurface, s.maxPos);

    glBindVertexArray(s.minVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.minVBO);
    glBufferData(GL_ARRAY_BUFFER, minVerts.size() * sizeof(float), minVerts.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();

    glBindVertexArray(s.maxVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.maxVBO);
    glBufferData(GL_ARRAY_BUFFER, maxVerts.size() * sizeof(float), maxVerts.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();
    s.markerVertCount = static_cast<GLsizei>(minVerts.size() / 7);

    glBindVertexArray(s.stemVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.stemVBO);
    glBufferData(GL_ARRAY_BUFFER, stemVerts.size() * sizeof(float), stemVerts.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();

    // 5. Rejilla de referencia y ejes X (rojo), Z=y (azul), Y=f(x,y) (verde)
    float baseY = s.mode3D ? (s.minVal * fn.heightScale - 0.22f) : -0.01f;
    std::vector<float> gridVerts;
    constexpr int kGridDivs = 10;
    for (int k = 0; k <= kGridDivs; ++k) {
        float t = static_cast<float>(k) / static_cast<float>(kGridDivs);
        float c = fn.minCoord + t * span;
        pushLine(gridVerts, {c, baseY, fn.minCoord}, {c, baseY, fn.maxCoord});
        pushLine(gridVerts, {fn.minCoord, baseY, c}, {fn.maxCoord, baseY, c});
    }

    glBindVertexArray(s.gridVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.gridVBO);
    glBufferData(GL_ARRAY_BUFFER, gridVerts.size() * sizeof(float), gridVerts.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();
    s.gridVertCount = static_cast<GLsizei>(gridVerts.size() / 7);

    std::vector<float> axesVerts;
    Vec3 origin{fn.minCoord, baseY, fn.minCoord};
    pushLine(axesVerts, origin, {fn.maxCoord + 0.45f, baseY, fn.minCoord}); // Eje X
    pushLine(axesVerts, origin, {fn.minCoord, baseY, fn.maxCoord + 0.45f}); // Eje Z (y matematica)
    if (s.mode3D) {
        float topY = s.maxVal * fn.heightScale + 0.45f;
        pushLine(axesVerts, origin, {fn.minCoord, topY, fn.minCoord});      // Eje Y (altura f)
    }

    glBindVertexArray(s.axesVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.axesVBO);
    glBufferData(GL_ARRAY_BUFFER, axesVerts.size() * sizeof(float), axesVerts.data(), GL_DYNAMIC_DRAW);
    setupVertexLayout3D();
    s.axesVertCount = static_cast<GLsizei>(axesVerts.size() / 7);

    glBindVertexArray(0);
    s.needsRebuild = false;

    std::cout << std::fixed << std::setprecision(4)
              << "\n[" << fn.name << "] Res: " << res << "x" << res
              << " | Modo: " << (s.mode3D ? "3D" : "2D")
              << " | Glifos: " << s.glyphCount << "\n"
              << "  Minimo (magenta): f(" << s.minX << ", " << s.minY << ") = " << s.minVal << "\n"
              << "  Maximo (verde):   f(" << s.maxX << ", " << s.maxY << ") = " << s.maxVal << "\n"
              << "  Gradiente maximo: |grad| = " << s.maxGrad << "\n";
    updateWindowTitle(window, s);
}

// ============================================================================
// 8. CONSTRUCCION Y RENDERIZADO DEL HUD 2D
// ============================================================================

struct UIVertex {
    float x, y;
    float u, v;
    float r, g, b, a;
};

void pushUIQuad(std::vector<UIVertex>& out, float x0, float y0, float x1, float y1,
                float u0, float v0, float u1, float v1, const Vec4& col) {
    out.push_back({x0, y0, u0, v0, col.r, col.g, col.b, col.a});
    out.push_back({x1, y0, u1, v0, col.r, col.g, col.b, col.a});
    out.push_back({x1, y1, u1, v1, col.r, col.g, col.b, col.a});
    out.push_back({x0, y0, u0, v0, col.r, col.g, col.b, col.a});
    out.push_back({x1, y1, u1, v1, col.r, col.g, col.b, col.a});
    out.push_back({x0, y1, u0, v1, col.r, col.g, col.b, col.a});
}

void drawRect(std::vector<UIVertex>& shapes, float x, float y, float w, float h, const Vec4& col) {
    pushUIQuad(shapes, x, y, x + w, y + h, 0.0f, 0.0f, 0.0f, 0.0f, col);
}

void drawBorder(std::vector<UIVertex>& shapes, float x, float y, float w, float h,
                float t, const Vec4& col) {
    drawRect(shapes, x, y, w, t, col);
    drawRect(shapes, x, y + h - t, w, t, col);
    drawRect(shapes, x, y, t, h, col);
    drawRect(shapes, x + w - t, y, t, h, col);
}

void drawText(std::vector<UIVertex>& textVerts, const std::string& text,
              float x, float y, float scale, const Vec4& col) {
    float cx = x;
    for (char ch : text) {
        int idx = static_cast<unsigned char>(ch) - 32;
        if (idx < 0 || idx >= 96) idx = 0;
        int cellCol = idx % 16;
        int cellRow = idx / 16;
        float u0 = (cellCol * 6.0f) / 96.0f;
        float v0 = (cellRow * 8.0f) / 48.0f;
        float u1 = (cellCol * 6.0f + 5.0f) / 96.0f;
        float v1 = (cellRow * 8.0f + 7.0f) / 48.0f;
        pushUIQuad(textVerts, cx, y, cx + 5.0f * scale, y + 7.0f * scale,
                   u0, v0, u1, v1, col);
        cx += 6.0f * scale;
    }
}

void drawColorbar(std::vector<UIVertex>& shapes, int cmapId,
                  float x, float y, float w, float h) {
    constexpr int kSteps = 64;
    float segW = w / static_cast<float>(kSteps);
    for (int i = 0; i < kSteps; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(kSteps - 1);
        Vec3 c = applyColormapCPU(cmapId, t);
        drawRect(shapes, x + i * segW, y, segW + 0.5f, h, {c.x, c.y, c.z, 1.0f});
    }
    drawBorder(shapes, x, y, w, h, 1.0f, {0.75f, 0.80f, 0.88f, 0.55f});
}

std::string fmtFloat(float v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

void setupUILayout() {
    constexpr GLsizei stride = sizeof(UIVertex);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, stride, (void*)(4 * sizeof(float)));
    glEnableVertexAttribArray(2);
}

/**
 * @brief Renderiza los paneles de telemetria, barras de color, leyenda de ejes y controles.
 */
void renderHUD(const AppState& s, GLuint shaderUI, GLint locViewport, GLint locIsText) {
    const float sc = (s.fbWidth >= 1000 && s.fbHeight >= 660) ? 2.0f : 1.0f;
    const float charW = 6.0f * sc;
    const float lineH = 10.0f * sc;
    const float pad = 6.0f * sc;
    const float margin = 16.0f;

    const Vec4 panelBg{0.05f, 0.07f, 0.11f, 0.82f};
    const Vec4 panelBorder{0.34f, 0.44f, 0.58f, 0.55f};
    const Vec4 accent{0.20f, 0.78f, 0.72f, 0.95f};
    const Vec4 txtMain{0.93f, 0.96f, 0.99f, 1.0f};
    const Vec4 txtMuted{0.68f, 0.76f, 0.86f, 1.0f};
    const Vec4 txtAccent{0.38f, 0.90f, 0.82f, 1.0f};
    const Vec4 minCol{1.0f, 0.15f, 0.85f, 1.0f};
    const Vec4 maxCol{0.15f, 1.0f, 0.30f, 1.0f};

    std::vector<UIVertex> shapes;
    std::vector<UIVertex> textVerts;
    const ScalarFunc& fn = kFunctions[s.funcIdx];

    // ---- 1. Panel superior izquierdo: telemetria de la funcion ----
    const float infoW = 218.0f * sc;
    const float infoH = pad * 2.0f + 7.0f * lineH + 6.0f * sc;
    const float ix = margin;
    const float iy = margin;

    drawRect(shapes, ix, iy, infoW, infoH, panelBg);
    drawBorder(shapes, ix, iy, infoW, infoH, 1.0f, panelBorder);
    drawRect(shapes, ix, iy, 3.0f, infoH, accent);

    float cy = iy + pad;
    float tx = ix + pad + 2.0f;
    drawText(textVerts, fn.name, tx, cy, sc, txtAccent);
    cy += lineH;
    drawText(textVerts, std::string("f(x,y) = ") + fn.formula, tx, cy, sc, txtMain);
    cy += lineH + 2.0f * sc;
    drawRect(shapes, tx, cy - 1.5f * sc, infoW - 2.0f * pad - 4.0f, 1.0f, panelBorder);
    cy += 2.0f * sc;

    drawText(textVerts,
             "Malla: " + std::to_string(s.resolution) + "x" + std::to_string(s.resolution) +
             " | Glifos: " + std::to_string(s.glyphCount),
             tx, cy, sc, txtMain);
    cy += lineH;

    // Fila de minimo con cuadro magenta
    drawRect(shapes, tx, cy + 1.0f * sc, 5.0f * sc, 5.0f * sc, minCol);
    drawText(textVerts,
             "Min: " + fmtFloat(s.minVal, 4) +
             " (" + fmtFloat(s.minX, 2) + "," + fmtFloat(s.minY, 2) + ")",
             tx + 7.5f * sc, cy, sc, txtMain);
    cy += lineH;

    // Fila de maximo con cuadro verde
    drawRect(shapes, tx, cy + 1.0f * sc, 5.0f * sc, 5.0f * sc, maxCol);
    drawText(textVerts,
             "Max: " + fmtFloat(s.maxVal, 4) +
             " (" + fmtFloat(s.maxX, 2) + "," + fmtFloat(s.maxY, 2) + ")",
             tx + 7.5f * sc, cy, sc, txtMain);
    cy += lineH;

    drawText(textVerts, "|grad| max: " + fmtFloat(s.maxGrad, 4), tx, cy, sc, txtMuted);
    cy += lineH;

    std::string modeLine = std::string("Modo: ") + (s.mode3D ? "3D" : "2D") +
                           " | Malla: " + (s.wireframe ? "ON" : "OFF") +
                           " | Ejes: " + (s.showAxes ? "ON" : "OFF");
    drawText(textVerts, modeLine, tx, cy, sc, txtMuted);

    // ---- 2. Panel superior derecho: barras de escala de color (colorbars) ----
    const float cbW = 136.0f * sc;
    const float barW = cbW - 2.0f * pad;
    const float barH = 9.0f * sc;
    const float cbH = pad * 2.0f + 2.0f * (lineH + barH + 3.0f * sc + lineH) + 4.0f * sc;
    const float cx = static_cast<float>(s.fbWidth) - cbW - margin;
    const float cby = margin;

    drawRect(shapes, cx, cby, cbW, cbH, panelBg);
    drawBorder(shapes, cx, cby, cbW, cbH, 1.0f, panelBorder);

    float by = cby + pad;
    float bx = cx + pad;

    // Colorbar del campo escalar
    drawText(textVerts, std::string("Campo: ") + kScalarCmapNames[s.scalarCmap], bx, by, sc, txtAccent);
    by += lineH;
    drawColorbar(shapes, s.scalarCmap, bx, by, barW, barH);
    by += barH + 3.0f * sc;
    std::string sMin = fmtFloat(s.minVal, 2);
    std::string sMax = fmtFloat(s.maxVal, 2);
    drawText(textVerts, sMin, bx, by, sc, txtMuted);
    drawText(textVerts, sMax, bx + barW - static_cast<float>(sMax.size()) * charW, by, sc, txtMuted);
    by += lineH + 2.0f * sc;
    drawRect(shapes, bx, by - 1.5f * sc, barW, 1.0f, panelBorder);
    by += 2.0f * sc;

    // Colorbar de la magnitud del gradiente (glifos)
    drawText(textVerts, std::string("Glifos: ") + kGlyphCmapNames[s.glyphCmap], bx, by, sc, txtAccent);
    by += lineH;
    drawColorbar(shapes, 3 + s.glyphCmap, bx, by, barW, barH);
    by += barH + 3.0f * sc;
    std::string gMin = "0.00";
    std::string gMax = fmtFloat(s.maxGrad, 2);
    drawText(textVerts, gMin, bx, by, sc, txtMuted);
    drawText(textVerts, gMax, bx + barW - static_cast<float>(gMax.size()) * charW, by, sc, txtMuted);

    // ---- 3. Panel inferior izquierdo: guia rapida de controles ----
    const float ctrlW = 308.0f * sc;
    const float ctrlH = pad * 2.0f + 3.0f * lineH - 2.0f * sc;
    const float ctrlX = margin;
    const float ctrlY = static_cast<float>(s.fbHeight) - ctrlH - margin;

    drawRect(shapes, ctrlX, ctrlY, ctrlW, ctrlH, panelBg);
    drawBorder(shapes, ctrlX, ctrlY, ctrlW, ctrlH, 1.0f, panelBorder);

    float ky = ctrlY + pad;
    drawText(textVerts, "[F] Func | [+/-] Res | [1-3] Campo | [4-6] Glifos", ctrlX + pad, ky, sc, txtMain);
    ky += lineH;
    drawText(textVerts, "[V] 3D/2D | [G] Glifos | [M] Malla | [E] Ejes", ctrlX + pad, ky, sc, txtMuted);
    ky += lineH;
    drawText(textVerts, "[H] HUD | [R] Cam | [Mouse] Orbitar | [ESC] Salir", ctrlX + pad, ky, sc, txtMuted);

    // ---- 4. Chip inferior derecho: leyenda de ejes de coordenadas ----
    if (s.showAxes) {
        const float axW = 136.0f * sc;
        const float axH = pad * 2.0f + 7.0f * sc;
        const float axX = static_cast<float>(s.fbWidth) - axW - margin;
        const float axY = static_cast<float>(s.fbHeight) - axH - margin;

        drawRect(shapes, axX, axY, axW, axH, panelBg);
        drawBorder(shapes, axX, axY, axW, axH, 1.0f, panelBorder);

        float lx = axX + pad;
        float ly = axY + pad;
        drawRect(shapes, lx, ly + 1.0f * sc, 5.0f * sc, 5.0f * sc, {0.95f, 0.25f, 0.25f, 1.0f});
        drawText(textVerts, "X=x", lx + 7.0f * sc, ly, sc, txtMain);

        lx += 38.0f * sc;
        drawRect(shapes, lx, ly + 1.0f * sc, 5.0f * sc, 5.0f * sc, {0.25f, 0.90f, 0.35f, 1.0f});
        drawText(textVerts, "Y=f", lx + 7.0f * sc, ly, sc, txtMain);

        lx += 38.0f * sc;
        drawRect(shapes, lx, ly + 1.0f * sc, 5.0f * sc, 5.0f * sc, {0.30f, 0.60f, 1.0f, 1.0f});
        drawText(textVerts, "Z=y", lx + 7.0f * sc, ly, sc, txtMain);
    }

    // Dibujo de la capa 2D encima de la escena 3D
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glUseProgram(shaderUI);
    glUniform2f(locViewport, static_cast<float>(s.fbWidth), static_cast<float>(s.fbHeight));
    glBindVertexArray(s.hudVAO);
    glBindBuffer(GL_ARRAY_BUFFER, s.hudVBO);

    // Pasada 1: fondos, bordes, cuadros de color y barras de escala
    if (!shapes.empty()) {
        glUniform1i(locIsText, 0);
        glBufferData(GL_ARRAY_BUFFER, shapes.size() * sizeof(UIVertex), shapes.data(), GL_DYNAMIC_DRAW);
        setupUILayout();
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(shapes.size()));
    }

    // Pasada 2: glifos de texto usando el atlas bitmap
    if (!textVerts.empty()) {
        glUniform1i(locIsText, 1);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s.fontTex);
        glBufferData(GL_ARRAY_BUFFER, textVerts.size() * sizeof(UIVertex), textVerts.data(), GL_DYNAMIC_DRAW);
        setupUILayout();
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(textVerts.size()));
    }

    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

// ============================================================================
// 9. UTILIDADES DE COMPILACION DE SHADERS
// ============================================================================

GLuint compileShader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(sh, 512, nullptr, log);
        std::cerr << "Error compilando shader:\n" << log << std::endl;
    }
    return sh;
}

GLuint createProgram(const char* vs, const char* fs) {
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(prog, 512, nullptr, log);
        std::cerr << "Error enlazando programa:\n" << log << std::endl;
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return prog;
}

// ============================================================================
// 10. CALLBACKS DE VENTANA, MOUSE Y TECLADO (GLFW)
// ============================================================================

void framebufferCallback(GLFWwindow* w, int width, int height) {
    auto* s = static_cast<AppState*>(glfwGetWindowUserPointer(w));
    s->fbWidth = std::max(width, 1);
    s->fbHeight = std::max(height, 1);
    glViewport(0, 0, s->fbWidth, s->fbHeight);
}

void mouseButtonCallback(GLFWwindow* w, int button, int action, int /*mods*/) {
    auto* s = static_cast<AppState*>(glfwGetWindowUserPointer(w));
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        s->dragging = (action == GLFW_PRESS);
        glfwGetCursorPos(w, &s->lastX, &s->lastY);
    }
}

void cursorPosCallback(GLFWwindow* w, double x, double y) {
    auto* s = static_cast<AppState*>(glfwGetWindowUserPointer(w));
    if (!s->dragging) return;
    double dx = x - s->lastX;
    double dy = y - s->lastY;
    s->lastX = x;
    s->lastY = y;
    s->yaw -= static_cast<float>(dx) * 0.008f;
    s->pitch = std::clamp(s->pitch + static_cast<float>(dy) * 0.008f, -1.45f, 1.45f);
}

void scrollCallback(GLFWwindow* w, double /*xoff*/, double yoff) {
    auto* s = static_cast<AppState*>(glfwGetWindowUserPointer(w));
    s->radius = std::clamp(s->radius - static_cast<float>(yoff) * 0.5f, 2.5f, 22.0f);
}

void keyCallback(GLFWwindow* w, int key, int /*scancode*/, int action, int /*mods*/) {
    auto* s = static_cast<AppState*>(glfwGetWindowUserPointer(w));
    if (action == GLFW_RELEASE) return;

    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(w, true);
    } else if (key == GLFW_KEY_UP || key == GLFW_KEY_KP_ADD || key == GLFW_KEY_EQUAL) {
        int nextRes = std::min(s->resolution + 4, 120);
        if (nextRes != s->resolution) {
            s->resolution = nextRes;
            s->needsRebuild = true;
        }
    } else if (key == GLFW_KEY_DOWN || key == GLFW_KEY_KP_SUBTRACT || key == GLFW_KEY_MINUS) {
        int nextRes = std::max(s->resolution - 4, 8);
        if (nextRes != s->resolution) {
            s->resolution = nextRes;
            s->needsRebuild = true;
        }
    } else if (key == GLFW_KEY_1) {
        s->scalarCmap = 0; updateWindowTitle(w, *s);
    } else if (key == GLFW_KEY_2) {
        s->scalarCmap = 1; updateWindowTitle(w, *s);
    } else if (key == GLFW_KEY_3) {
        s->scalarCmap = 2; updateWindowTitle(w, *s);
    } else if (key == GLFW_KEY_4) {
        s->glyphCmap = 0; updateWindowTitle(w, *s);
    } else if (key == GLFW_KEY_5) {
        s->glyphCmap = 1; updateWindowTitle(w, *s);
    } else if (key == GLFW_KEY_6) {
        s->glyphCmap = 2; updateWindowTitle(w, *s);
    } else if (action == GLFW_PRESS && key == GLFW_KEY_V) {
        s->mode3D = !s->mode3D;
        s->needsRebuild = true;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_G) {
        s->showGlyphs = !s->showGlyphs;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_M) {
        s->wireframe = !s->wireframe;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_E) {
        s->showAxes = !s->showAxes;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_H) {
        s->showHUD = !s->showHUD;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_R) {
        s->yaw = kDefaultYaw;
        s->pitch = kDefaultPitch;
        s->radius = kDefaultRadius;
    } else if (action == GLFW_PRESS && key == GLFW_KEY_F) {
        s->funcIdx = (s->funcIdx + 1) % 3;
        s->needsRebuild = true;
    }
}

// ============================================================================
// 11. FUNCION PRINCIPAL (Menu, Inicializacion OpenGL y Loop de Render)
// ============================================================================

int main() {
    std::cout << "=== Visualizacion Escalar y Vectorial (Proyecto Final) ===\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  " << (i + 1) << ") " << kFunctions[i].name
                  << " -> " << kFunctions[i].formula << "\n";
    }
    std::cout << "Seleccione una funcion (1-3): ";
    int choice = 1;
    if (!(std::cin >> choice) || choice < 1 || choice > 3) {
        std::cout << "Entrada invalida. Se usara la funcion 1.\n";
        choice = 1;
    }

    if (!glfwInit()) {
        std::cerr << "Error inicializando GLFW\n";
        return -1;
    }

    // Contexto OpenGL 4.1 Core compatible con Windows, Linux y macOS.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    AppState state;
    state.funcIdx = choice - 1;

    GLFWwindow* window = glfwCreateWindow(state.fbWidth, state.fbHeight, "Proyecto Final", nullptr, nullptr);
    if (!window) {
        std::cerr << "Error creando ventana GLFW\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetWindowUserPointer(window, &state);
    glfwSetFramebufferSizeCallback(window, framebufferCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetScrollCallback(window, scrollCallback);
    glfwSetKeyCallback(window, keyCallback);

    if (glewInit() != GLEW_OK) {
        std::cerr << "Error inicializando GLEW\n";
        glfwTerminate();
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);

    // Compilacion de shaders 3D y 2D (HUD)
    GLuint shader3D = createProgram(kVertShader3D, kFragShader3D);
    GLint locMVP      = glGetUniformLocation(shader3D, "uMVP");
    GLint locColormap = glGetUniformLocation(shader3D, "uColormap");
    GLint locUseSolid = glGetUniformLocation(shader3D, "uUseSolid");
    GLint locUnlit    = glGetUniformLocation(shader3D, "uUnlit");
    GLint locAlpha    = glGetUniformLocation(shader3D, "uAlpha");
    GLint locSolidCol = glGetUniformLocation(shader3D, "uSolidColor");
    GLint locLightDir = glGetUniformLocation(shader3D, "uLightDir");

    GLuint shaderUI = createProgram(kVertShaderUI, kFragShaderUI);
    GLint locViewport  = glGetUniformLocation(shaderUI, "uViewport");
    GLint locIsText    = glGetUniformLocation(shaderUI, "uIsText");
    GLint locFontAtlas = glGetUniformLocation(shaderUI, "uFontAtlas");

    glUseProgram(shaderUI);
    glUniform1i(locFontAtlas, 0);

    // Creacion de buffers OpenGL y textura de fuente
    glGenVertexArrays(1, &state.surfVAO);  glGenBuffers(1, &state.surfVBO); glGenBuffers(1, &state.surfEBO);
    glGenVertexArrays(1, &state.glyphVAO); glGenBuffers(1, &state.glyphVBO);
    glGenVertexArrays(1, &state.minVAO);   glGenBuffers(1, &state.minVBO);
    glGenVertexArrays(1, &state.maxVAO);   glGenBuffers(1, &state.maxVBO);
    glGenVertexArrays(1, &state.gridVAO);  glGenBuffers(1, &state.gridVBO);
    glGenVertexArrays(1, &state.axesVAO);  glGenBuffers(1, &state.axesVBO);
    glGenVertexArrays(1, &state.stemVAO);  glGenBuffers(1, &state.stemVBO);
    glGenVertexArrays(1, &state.hudVAO);   glGenBuffers(1, &state.hudVBO);
    state.fontTex = createFontAtlasTexture();

    glfwGetFramebufferSize(window, &state.fbWidth, &state.fbHeight);
    state.fbWidth = std::max(state.fbWidth, 1);
    state.fbHeight = std::max(state.fbHeight, 1);
    glViewport(0, 0, state.fbWidth, state.fbHeight);

    std::cout << "\nControles:\n"
              << "  Mouse izq + arrastrar / Rueda : orbitar / zoom\n"
              << "  Flecha Arriba / Abajo (+ / -) : subir / bajar resolucion de la malla\n"
              << "  1, 2, 3 : mapa de color del campo escalar (Viridis, Plasma, Coolwarm)\n"
              << "  4, 5, 6 : mapa de color de los glifos (Turbo, Inferno, Cividis)\n"
              << "  V : alternar superficie 3D / plano 2D\n"
              << "  G : mostrar / ocultar glifos del gradiente\n"
              << "  M : modo wireframe en el campo escalar\n"
              << "  E : mostrar / ocultar ejes 3D y rejilla\n"
              << "  H : mostrar / ocultar HUD\n"
              << "  R : restablecer camara orbital\n"
              << "  F : cambiar funcion sin reiniciar\n"
              << "  ESC : salir\n";

    // Bucle principal de renderizado
    while (!glfwWindowShouldClose(window)) {
        if (state.needsRebuild) rebuildScene(window, state);

        glClearColor(0.07f, 0.08f, 0.11f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        float aspect = static_cast<float>(state.fbWidth) / static_cast<float>(state.fbHeight);
        Vec3 eye{
            state.radius * std::cos(state.pitch) * std::sin(state.yaw),
            state.radius * std::sin(state.pitch),
            state.radius * std::cos(state.pitch) * std::cos(state.yaw)
        };
        Mat4 proj = Mat4::perspective(45.0f * PI / 180.0f, aspect, 0.1f, 100.0f);
        Mat4 view = Mat4::lookAt(eye, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
        Mat4 mvp = Mat4::multiply(proj, view);

        glUseProgram(shader3D);
        glUniformMatrix4fv(locMVP, 1, GL_FALSE, mvp.m);
        glUniform3f(locLightDir, 0.45f, 0.85f, 0.55f);

        // 1) Rejilla de referencia y ejes 3D
        if (state.showAxes) {
            glUniform1i(locUseSolid, 1);
            glUniform1i(locUnlit, 1);

            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glUniform1f(locAlpha, 0.25f);
            glUniform3f(locSolidCol, 0.42f, 0.50f, 0.65f);
            glBindVertexArray(state.gridVAO);
            glDrawArrays(GL_LINES, 0, state.gridVertCount);
            glDisable(GL_BLEND);

            glUniform1f(locAlpha, 1.0f);
            glBindVertexArray(state.axesVAO);
            glUniform3f(locSolidCol, 0.95f, 0.25f, 0.25f);
            glDrawArrays(GL_LINES, 0, 2); // Eje X
            glUniform3f(locSolidCol, 0.30f, 0.60f, 1.0f);
            glDrawArrays(GL_LINES, 2, 2); // Eje Z (y matematica)
            if (state.mode3D && state.axesVertCount >= 6) {
                glUniform3f(locSolidCol, 0.25f, 0.90f, 0.35f);
                glDrawArrays(GL_LINES, 4, 2); // Eje Y (f(x,y))
            }
        }

        // 2) Campo escalar (superficie o plano)
        glUniform1i(locUseSolid, 0);
        glUniform1i(locUnlit, 0);
        glUniform1f(locAlpha, 1.0f);
        glUniform1i(locColormap, state.scalarCmap);
        glPolygonMode(GL_FRONT_AND_BACK, state.wireframe ? GL_LINE : GL_FILL);
        glBindVertexArray(state.surfVAO);
        glDrawElements(GL_TRIANGLES, state.surfIndexCount, GL_UNSIGNED_INT, nullptr);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

        // 3) Glifos del campo vectorial (gradiente)
        if (state.showGlyphs && state.glyphVertCount > 0) {
            glUniform1i(locColormap, 3 + state.glyphCmap);
            glBindVertexArray(state.glyphVAO);
            glDrawArrays(GL_TRIANGLES, 0, state.glyphVertCount);
        }

        // 4) Vastagos y marcadores de minimo (magenta) y maximo (verde)
        glUniform1i(locUseSolid, 1);
        glUniform1i(locUnlit, 1);
        glBindVertexArray(state.stemVAO);
        glUniform3f(locSolidCol, 1.0f, 0.15f, 0.85f);
        glDrawArrays(GL_LINES, 0, 2);
        glUniform3f(locSolidCol, 0.15f, 1.0f, 0.30f);
        glDrawArrays(GL_LINES, 2, 2);

        glUniform1i(locUnlit, 0);
        glUniform3f(locSolidCol, 1.0f, 0.15f, 0.85f);
        glBindVertexArray(state.minVAO);
        glDrawArrays(GL_TRIANGLES, 0, state.markerVertCount);

        glUniform3f(locSolidCol, 0.15f, 1.0f, 0.30f);
        glBindVertexArray(state.maxVAO);
        glDrawArrays(GL_TRIANGLES, 0, state.markerVertCount);

        // 5) Interfaz HUD 2D superpuesta
        if (state.showHUD) {
            renderHUD(state, shaderUI, locViewport, locIsText);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // Liberacion ordenada de recursos GPU
    glDeleteVertexArrays(1, &state.surfVAO);  glDeleteBuffers(1, &state.surfVBO); glDeleteBuffers(1, &state.surfEBO);
    glDeleteVertexArrays(1, &state.glyphVAO); glDeleteBuffers(1, &state.glyphVBO);
    glDeleteVertexArrays(1, &state.minVAO);   glDeleteBuffers(1, &state.minVBO);
    glDeleteVertexArrays(1, &state.maxVAO);   glDeleteBuffers(1, &state.maxVBO);
    glDeleteVertexArrays(1, &state.gridVAO);  glDeleteBuffers(1, &state.gridVBO);
    glDeleteVertexArrays(1, &state.axesVAO);  glDeleteBuffers(1, &state.axesVBO);
    glDeleteVertexArrays(1, &state.stemVAO);  glDeleteBuffers(1, &state.stemVBO);
    glDeleteVertexArrays(1, &state.hudVAO);   glDeleteBuffers(1, &state.hudVBO);
    glDeleteTextures(1, &state.fontTex);
    glDeleteProgram(shader3D);
    glDeleteProgram(shaderUI);
    glfwTerminate();
    return 0;
}