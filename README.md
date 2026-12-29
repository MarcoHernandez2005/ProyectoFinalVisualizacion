# Visualizador de Campos Escalares y Vectoriales (Gradiente)

**Práctica 3 / Proyecto Final — Visualización Científica (Semestre 27-1)**  
**Facultad de Ciencias, UNAM**  
**Autor:** Marco Antonio Hernández Torres

Aplicación interactiva en **C++** y **OpenGL 4.1 Core** para visualizar campos escalares $f:\mathbb{R}^2 \to \mathbb{R}$, sus puntos extremos (mínimo y máximo sobre la malla discreta) y su campo vectorial gradiente $\nabla f(x,y)$ mediante glifos 3D orientados y escalados por magnitud. Incluye un HUD nativo (sin dependencias de ImGui ni FreeType) con fuente bitmap 5×7 embebida y barras de escala de color (*colorbars*) en tiempo real.

---

## Funciones implementadas

| # | Nombre | Fórmula $f(x,y)$ | Dominio | Escala vertical | Gradiente analítico $\nabla f(x,y)$ |
|---|--------|------------------|---------|-----------------|--------------------------------------|
| 1 | Ondas periódicas | $\sin(x)\cos(y)$ | $[-\pi, \pi]^2$ | `0.8` | $(\cos x\cos y,\; -\sin x\sin y)$ |
| 2 | Dipolo gaussiano | $x\,e^{-(x^2+y^2)}$ | $[-2.5, 2.5]^2$ | `2.2` | $((1-2x^2)e^{-(x^2+y^2)},\; -2xy\,e^{-(x^2+y^2)})$ |
| 3 | Onda radial amortiguada | $\sin(r^2)\,e^{-0.2r^2}$ | $[-2.5, 2.5]^2$ | `1.2` | $2(\cos r^2 - 0.2\sin r^2)e^{-0.2r^2}(x, y)$ |

*(En la onda radial, $r^2 = x^2 + y^2$. El mapeo de coordenadas en escena es `X = x`, `Y = f(x,y)`, `Z = y`.)*

### Valores de referencia en malla `40x40`

| Función | Glifos | Mínimo (magenta) | Máximo (verde) | $\Vert{}\nabla f\Vert{}_{\max}$ |
|---------|--------|------------------|----------------|------------------------|
| Ondas periódicas | 361 | `f(1.5708, -3.1416) = -1.0000` | `f(-1.5708, -3.1416) = 1.0000` | `1.0000` |
| Dipolo gaussiano | 357 | `f(-0.7500, 0.0000) = -0.4273` | `f(0.7500, 0.0000) = 0.4273` | `1.0000` |
| Onda radial amortiguada | 360 | `f(0.0000, -2.1250) = -0.3975` | `f(-0.6250, -1.0000) = 0.7449` | `1.9393` |

---

## Características principales

* **Superficie 3D y vista plana 2D** con iluminación difusa bilateral y modo *wireframe*.
* **Glifos 3D del gradiente** (flechas con vástago prismático y cabeza piramidal) limitados a una sub-malla máxima de `18x18` para mantener legibilidad.
* **Extremos globales sobre la malla** resaltados con octaedros (magenta = mínimo, verde = máximo) y línea vertical de anclaje hacia la superficie.
* **Mapas de color independientes:**
  * Campo escalar: **Viridis**, **Plasma**, **Coolwarm**.
  * Glifos del gradiente: **Turbo**, **Inferno**, **Cividis**.
* **Contexto espacial:** ejes `X` (rojo), `Y=f` (verde) y `Z=y` (azul) con rejilla de referencia translúcida en la base.
* **HUD nativo en OpenGL 4.1:** panel de telemetría (función, malla, extremos, $\vert{}\nabla f\vert{}_{\max}$ y modos activos), *colorbars* sincronizadas con los shaders, guía de controles y leyenda de ejes.

---

## Requisitos

* **CMake** `>= 3.24`
* Compilador **C++** (probado en Windows con GNU `16.2.0` vía **MSYS2 UCRT64** y generador `MinGW Makefiles`)
* **OpenGL 4.1 Core**
* **GLEW**
* **GLFW**

> **Nota importante en Windows:** clona o coloca el proyecto en una ruta **sin acentos ni caracteres especiales** (por ejemplo, `C:\proyectos\practica3_MarcoAntonioHernandezTorres`), ya que `mingw32-make` falla al resolver rutas con acentos como `Visualización`.

---

## Compilación y ejecución

### Windows (PowerShell + MSYS2 UCRT64)

```powershell
cmake -G "MinGW Makefiles" -B build
cmake --build build
./build/practica3.exe
```

### Linux / macOS

```bash
cmake -B build
cmake --build build
./build/practica3
```

Al iniciar, selecciona la función deseada en consola (`1`–`3`). Después puedes cambiar de función sin reiniciar con la tecla `F`.

---

## Controles

| Entrada | Acción |
|---------|--------|
| `Mouse izq. + arrastrar` | Orbitar cámara |
| `Rueda del mouse` | Zoom (radio entre `2.5` y `22.0`) |
| `Flecha Arriba` / `+` / `=` | Aumentar resolución de la malla (+4, máx. `120x120`) |
| `Flecha Abajo` / `-` | Disminuir resolución de la malla (-4, mín. `8x8`) |
| `1`, `2`, `3` | Mapa de color del campo escalar (`Viridis`, `Plasma`, `Coolwarm`) |
| `4`, `5`, `6` | Mapa de color de los glifos (`Turbo`, `Inferno`, `Cividis`) |
| `V` | Alternar superficie `3D` / plano `2D` |
| `G` | Mostrar / ocultar glifos del gradiente |
| `M` | Activar / desactivar modo *wireframe* |
| `E` | Mostrar / ocultar ejes 3D y rejilla |
| `H` | Mostrar / ocultar HUD |
| `R` | Restablecer cámara orbital |
| `F` | Cambiar función sin reiniciar |
| `ESC` | Salir |

---

## Estructura del proyecto

```text
practica3_MarcoAntonioHernandezTorres/
├── CMakeLists.txt
├── README.md
└── src/
    └── main.cpp
```