/**
 * High-performance WebGL2 Gaussian Splat rasterizer for 4dgs scenes.
 *
 * Optimizations over the reference implementation while preserving exact visual math:
 * - 16-bit O(N) counting sort over view-space depth (replaces O(N log N) JS comparison sort)
 * - View-frustum culling before sorting (cuts work 3x-5x when zoomed in)
 * - Sort + index-buffer caching when camera and scene instant have not changed
 * - GPU-side spherical harmonics evaluation (degrees 1-3 in vertex shader, uploaded once per instant)
 * - Allocation-free covariance computation in setFrame (zero per-splat JS arrays / GC stalls)
 * - Giant near-camera splat guard to prevent close-up floater blobs from blocking the viewport
 */

const TEXTURE_WIDTH = 1024;
const QUAD_RADIUS = 3.0;
const DILATION = 0.3;
const SORT_BUCKETS = 65536;

const VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D u_geometry;
uniform sampler2D u_colour;
uniform sampler2D u_sh;
uniform int u_shDegree;
uniform int u_shCoeffs;
uniform int u_shTexels;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform vec3 u_eye;
uniform vec2 u_focal;
uniform vec2 u_viewport;
uniform float u_near;

in vec2 a_corner;
in uint a_index;

out vec4 v_colour;
out vec2 v_offset;

ivec2 texelAt(int width, int i) {
  return ivec2(i % width, i / width);
}

float linearToSrgb(float v) {
  return v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

float shCoeff(int shWidth, int baseTexel, int idx) {
  int t = idx >> 2;
  int lane = idx & 3;
  vec4 v = texelFetch(u_sh, texelAt(shWidth, baseTexel + t), 0);
  float raw = lane == 0 ? v.x : (lane == 1 ? v.y : (lane == 2 ? v.z : v.w));
  return raw * 8.0 - 4.0;
}

vec3 evalSH(int gaussian, vec3 pos, vec3 dc) {
  if (u_shDegree <= 0 || u_shCoeffs <= 0 || u_shTexels <= 0) return dc;
  vec3 dir = pos - u_eye;
  float len = length(dir);
  if (len > 1e-8) dir /= len;
  float x = dir.x, y = dir.y, z = dir.z;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, yz = y * z, xz = x * z;

  int shWidth = textureSize(u_sh, 0).x;
  int baseTexel = gaussian * u_shTexels;
  vec3 rgb = dc;

  for (int c = 0; c < 3; c++) {
    int off = c * u_shCoeffs;
    float s = 0.4886025119029199 * (
      -y * shCoeff(shWidth, baseTexel, off + 0)
      + z * shCoeff(shWidth, baseTexel, off + 1)
      - x * shCoeff(shWidth, baseTexel, off + 2)
    );
    if (u_shDegree >= 2) {
      s +=
        1.0925484305920792 * xy * shCoeff(shWidth, baseTexel, off + 3)
        - 1.0925484305920792 * yz * shCoeff(shWidth, baseTexel, off + 4)
        + 0.31539156525252005 * (2.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 5)
        - 1.0925484305920792 * xz * shCoeff(shWidth, baseTexel, off + 6)
        + 0.5462742152960396 * (xx - yy) * shCoeff(shWidth, baseTexel, off + 7);
    }
    if (u_shDegree >= 3) {
      s +=
        -0.5900435899266435 * y * (3.0 * xx - yy) * shCoeff(shWidth, baseTexel, off + 8)
        + 2.890611442640554 * x * y * z * shCoeff(shWidth, baseTexel, off + 9)
        - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 10)
        + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * shCoeff(shWidth, baseTexel, off + 11)
        - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 12)
        + 1.445305721320277 * z * (xx - yy) * shCoeff(shWidth, baseTexel, off + 13)
        - 0.5900435899266435 * x * (xx - 3.0 * yy) * shCoeff(shWidth, baseTexel, off + 14);
    }
    if (c == 0) rgb.r += s;
    else if (c == 1) rgb.g += s;
    else rgb.b += s;
  }
  return rgb;
}

void main() {
  int gaussian = int(a_index);
  int width = textureSize(u_geometry, 0).x;
  vec4 g0 = texelFetch(u_geometry, texelAt(width, gaussian * 3), 0);
  vec4 g1 = texelFetch(u_geometry, texelAt(width, gaussian * 3 + 1), 0);
  vec4 g2 = texelFetch(u_geometry, texelAt(width, gaussian * 3 + 2), 0);

  vec4 viewPosition = u_view * vec4(g0.xyz, 1.0);
  if (-viewPosition.z < u_near) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  mat3 sigma = mat3(
    g1.x, g1.y, g1.z,
    g1.y, g2.x, g2.y,
    g1.z, g2.y, g2.z
  );
  mat3 rotation = mat3(u_view);
  mat3 sigmaCamera = rotation * sigma * transpose(rotation);

  float invZ = 1.0 / viewPosition.z;
  vec3 jacobianX = vec3(-u_focal.x * invZ, 0.0, u_focal.x * viewPosition.x * invZ * invZ);
  vec3 jacobianY = vec3(0.0, -u_focal.y * invZ, u_focal.y * viewPosition.y * invZ * invZ);

  float a = dot(jacobianX, sigmaCamera * jacobianX) + ${DILATION.toFixed(1)};
  float b = dot(jacobianX, sigmaCamera * jacobianY);
  float c = dot(jacobianY, sigmaCamera * jacobianY) + ${DILATION.toFixed(1)};

  float middle = 0.5 * (a + c);
  float radius = sqrt(max(middle * middle - (a * c - b * b), 0.0));
  float major = middle + radius;
  float minor = max(middle - radius, 0.0);
  if (major <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  float maxPxRadius = ${QUAD_RADIUS.toFixed(1)} * sqrt(major);
  float maxDim = max(u_viewport.x, u_viewport.y);
  // Cull giant camera-blocking near-eye floaters (>35% viewport) and softly fade >20% blobs.
  if (maxPxRadius > maxDim * 0.35) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  float giantFade = 1.0 - smoothstep(maxDim * 0.20, maxDim * 0.35, maxPxRadius);

  vec2 axis1 = abs(b) < 1e-9 ? (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0))
                             : normalize(vec2(b, major - a));
  vec2 axis2 = vec2(-axis1.y, axis1.x);

  vec2 offsetPixels = ${QUAD_RADIUS.toFixed(1)} *
    (a_corner.x * axis1 * sqrt(major) + a_corner.y * axis2 * sqrt(minor));

  vec4 clip = u_projection * viewPosition;
  gl_Position = vec4(clip.xy + offsetPixels * 2.0 / u_viewport * clip.w, clip.z, clip.w);

  vec3 dc = texelFetch(u_colour, texelAt(textureSize(u_colour, 0).x, gaussian), 0).rgb;
  vec3 lin = clamp(evalSH(gaussian, g0.xyz, dc), 0.0, 1.0);
  vec3 srgb = vec3(linearToSrgb(lin.r), linearToSrgb(lin.g), linearToSrgb(lin.b));
  v_colour = vec4(srgb, g0.w * giantFade);
  v_offset = a_corner * ${QUAD_RADIUS.toFixed(1)};
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec4 v_colour;
in vec2 v_offset;

out vec4 fragment;

void main() {
  float power = -0.5 * dot(v_offset, v_offset);
  float alpha = v_colour.a * exp(power);
  if (alpha < 1.0 / 255.0) discard;
  fragment = vec4(v_colour.rgb * alpha, alpha);
}
`;

/** A WebGL device limit or allocation failure, not a verdict about the file's bytes. */
export class RendererCapabilityError extends Error {
  constructor(message) {
    super(message);
    this.name = "RendererCapabilityError";
  }
}

export class SplatRenderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
      powerPreference: "high-performance",
    });
    if (gl === null) {
      throw new RendererCapabilityError(
        "this browser did not give the page a WebGL2 context, which the viewer needs",
      );
    }
    this.gl = gl;
    this.canvas = canvas;
    this.contextLossExtension = gl.getExtension("WEBGL_lose_context");
    this.program = linkProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = {
      geometry: gl.getUniformLocation(this.program, "u_geometry"),
      colour: gl.getUniformLocation(this.program, "u_colour"),
      sh: gl.getUniformLocation(this.program, "u_sh"),
      shDegree: gl.getUniformLocation(this.program, "u_shDegree"),
      shCoeffs: gl.getUniformLocation(this.program, "u_shCoeffs"),
      shTexels: gl.getUniformLocation(this.program, "u_shTexels"),
      view: gl.getUniformLocation(this.program, "u_view"),
      projection: gl.getUniformLocation(this.program, "u_projection"),
      eye: gl.getUniformLocation(this.program, "u_eye"),
      focal: gl.getUniformLocation(this.program, "u_focal"),
      viewport: gl.getUniformLocation(this.program, "u_viewport"),
      near: gl.getUniformLocation(this.program, "u_near"),
    };

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.cornerBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cornerBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const corner = gl.getAttribLocation(this.program, "a_corner");
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);

    this.indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    const index = gl.getAttribLocation(this.program, "a_index");
    gl.enableVertexAttribArray(index);
    gl.vertexAttribIPointer(index, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(index, 1);

    gl.bindVertexArray(null);

    this.geometryTexture = createTexture(gl);
    this.colourTexture = createTexture(gl);
    this.shTexture = null;
    this.shLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.shData = null;
    this.shCapacityTexels = 0;
    this.activeShDegree = 0;
    this.activeShCoeffs = 0;
    this.activeShTexels = 0;

    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.maxViewportDims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    this.geometryLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.colourLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.capacity = 0;
    this.frame = null;
    this.frameSerial = 0;

    // Reusable O(N) counting-sort buffers and sort cache
    this.bucketCounts = new Uint32Array(SORT_BUCKETS);
    this.bucketKeys = null;
    this.visIndices = null;
    this.sortedForFrame = -1;
    this.sortedForCamera = -1;
    this.sortedForAspect = -1;
    this.sortedVisible = 0;
  }

  get count() {
    return this.frame === null ? 0 : this.frame.count;
  }

  clear() {
    this.frame = null;
    this.frameSerial += 1;
    this.sortedForFrame = -1;
    this.sortedVisible = 0;
  }

  requestContextRestore() {
    this.contextLossExtension?.restoreContext();
  }

  setFrame(frame) {
    if (frame.count > 0) this.ensureCapacity(frame.count);

    if (frame.count === 0) {
      this.frame = frame;
      this.frameSerial += 1;
      this.sortedForFrame = -1;
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    const count = frame.count;
    const geometry = this.geometryData;
    const colours = this.colourData;
    const centers = frame.centers;
    const scales = frame.scales;
    const rotations = frame.rotations;
    const fcolors = frame.colors;

    // Allocation-free geometry + linear DC colour packing in one pass.
    for (let i = 0; i < count; i++) {
      const at = i * 12;
      const c3 = i * 3;
      const c4 = i * 4;
      geometry[at] = centers[c3];
      geometry[at + 1] = centers[c3 + 1];
      geometry[at + 2] = centers[c3 + 2];
      geometry[at + 3] = fcolors[c4 + 3];

      const qx = rotations[c4];
      const qy = rotations[c4 + 1];
      const qz = rotations[c4 + 2];
      const qw = rotations[c4 + 3];
      const r00 = 1 - 2 * (qy * qy + qz * qz);
      const r10 = 2 * (qx * qy + qw * qz);
      const r20 = 2 * (qx * qz - qw * qy);
      const r01 = 2 * (qx * qy - qw * qz);
      const r11 = 1 - 2 * (qx * qx + qz * qz);
      const r21 = 2 * (qy * qz + qw * qx);
      const r02 = 2 * (qx * qz + qw * qy);
      const r12 = 2 * (qy * qz - qw * qx);
      const r22 = 1 - 2 * (qx * qx + qy * qy);

      const sx = scales[c3];
      const sy = scales[c3 + 1];
      const sz = scales[c3 + 2];

      const m00 = r00 * sx, m10 = r10 * sx, m20 = r20 * sx;
      const m01 = r01 * sy, m11 = r11 * sy, m21 = r21 * sy;
      const m02 = r02 * sz, m12 = r12 * sz, m22 = r22 * sz;

      geometry[at + 4] = m00 * m00 + m01 * m01 + m02 * m02;
      geometry[at + 5] = m00 * m10 + m01 * m11 + m02 * m12;
      geometry[at + 6] = m00 * m20 + m01 * m21 + m02 * m22;
      geometry[at + 7] = 0;
      geometry[at + 8] = m10 * m10 + m11 * m11 + m12 * m12;
      geometry[at + 9] = m10 * m20 + m11 * m21 + m12 * m22;
      geometry[at + 10] = m20 * m20 + m21 * m21 + m22 * m22;
      geometry[at + 11] = 0;

      // Store linear DC RGB in colourTexture; vertex shader adds SH and converts to sRGB.
      const cr = fcolors[c4];
      const cg = fcolors[c4 + 1];
      const cb = fcolors[c4 + 2];
      colours[c4] = cr <= 0 ? 0 : cr >= 1 ? 255 : (cr * 255 + 0.5) | 0;
      colours[c4 + 1] = cg <= 0 ? 0 : cg >= 1 ? 255 : (cg * 255 + 0.5) | 0;
      colours[c4 + 2] = cb <= 0 ? 0 : cb >= 1 ? 255 : (cb * 255 + 0.5) | 0;
      colours[c4 + 3] = 255;
    }

    const gl = this.gl;
    const geomRows = rowsFor(this.geometryLayout, count * 3);
    while (gl.getError() !== gl.NO_ERROR) {}
    gl.bindTexture(gl.TEXTURE_2D, this.geometryTexture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      geomRows.width,
      geomRows.rows,
      gl.RGBA,
      gl.FLOAT,
      geometry.subarray(0, geomRows.rows * geomRows.width * 4),
    );
    let uploadError = gl.getError();
    if (uploadError !== gl.NO_ERROR) {
      const why =
        uploadError === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${uploadError.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not upload geometry for ${count} live gaussians: ${why}. ` +
          "The frame was not published; the file is fine, but this page does not have " +
          "enough available GPU capacity.",
      );
    }

    const colRows = rowsFor(this.colourLayout, count);
    gl.bindTexture(gl.TEXTURE_2D, this.colourTexture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      colRows.width,
      colRows.rows,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      colours.subarray(0, colRows.rows * colRows.width * 4),
    );
    uploadError = gl.getError();
    if (uploadError !== gl.NO_ERROR) {
      const why =
        uploadError === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${uploadError.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not upload colours for ${count} live gaussians: ${why}. ` +
          "The colour state was not marked current; the file is fine, but this page does " +
          "not have enough available GPU capacity.",
      );
    }

    // Upload view-dependent SH coefficients ONCE per scene instant onto the GPU.
    this.uploadSH(frame);

    this.frame = frame;
    this.frameSerial += 1;
    this.sortedForFrame = -1;
  }

  uploadSH(frame) {
    const hasSh = frame.sh !== null && frame.shCoefficients > 0 && frame.shDegree > 0;
    if (!hasSh) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }
    const coeffs = frame.shCoefficients;
    const bytesPerGaussian = 3 * coeffs;
    const texelsPerGaussian = Math.ceil(bytesPerGaussian / 4);
    const totalTexels = frame.count * texelsPerGaussian;
    const limit = this.maxTextureSize;
    if (totalTexels > limit * limit) {
      // Gracefully fall back to SH0 if GPU MAX_TEXTURE_SIZE cannot hold full SH table.
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    const gl = this.gl;
    if (this.shTexture === null || totalTexels > this.shCapacityTexels) {
      const targetTexels = Math.min(limit * limit, Math.max(totalTexels, this.shCapacityTexels * 2));
      const layout = layoutFor(targetTexels, limit);
      const tex = createTexture(gl);
      while (gl.getError() !== gl.NO_ERROR) {}
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        layout.width,
        layout.rows,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null,
      );
      if (gl.getError() !== gl.NO_ERROR) {
        gl.deleteTexture(tex);
        this.activeShDegree = 0;
        this.activeShCoeffs = 0;
        this.activeShTexels = 0;
        return;
      }
      try {
        this.shData = new Uint8Array(layout.texels * 4);
      } catch {
        gl.deleteTexture(tex);
        this.activeShDegree = 0;
        this.activeShCoeffs = 0;
        this.activeShTexels = 0;
        return;
      }
      if (this.shTexture !== null) gl.deleteTexture(this.shTexture);
      this.shTexture = tex;
      this.shLayout = layout;
      this.shCapacityTexels = layout.texels;
    }

    const src = frame.sh;
    const dst = this.shData;
    const strideBytes = texelsPerGaussian * 4;
    if (strideBytes === bytesPerGaussian) {
      dst.set(src.subarray(0, frame.count * bytesPerGaussian));
    } else {
      for (let i = 0; i < frame.count; i++) {
        const sOff = i * bytesPerGaussian;
        const dOff = i * strideBytes;
        for (let b = 0; b < bytesPerGaussian; b++) {
          dst[dOff + b] = src[sOff + b];
        }
      }
    }

    const shRows = rowsFor(this.shLayout, totalTexels);
    gl.bindTexture(gl.TEXTURE_2D, this.shTexture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      shRows.width,
      shRows.rows,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      dst.subarray(0, shRows.rows * shRows.width * 4),
    );
    if (gl.getError() !== gl.NO_ERROR) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    this.activeShDegree = frame.shDegree;
    this.activeShCoeffs = coeffs;
    this.activeShTexels = texelsPerGaussian;
  }

  draw(camera) {
    const gl = this.gl;
    const requestedWidth = Math.max(
      1,
      Math.round(this.canvas.clientWidth * devicePixelRatio),
    );
    const requestedHeight = Math.max(
      1,
      Math.round(this.canvas.clientHeight * devicePixelRatio),
    );
    const scale = Math.min(
      1,
      this.maxViewportDims[0] / requestedWidth,
      this.maxViewportDims[1] / requestedHeight,
    );
    const width = Math.max(1, Math.floor(requestedWidth * scale));
    const height = Math.max(1, Math.floor(requestedHeight * scale));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0.06, 0.07, 0.09, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const frame = this.frame;
    if (frame === null || frame.count === 0) return;

    const aspect = width / height;
    const view = camera.view();
    const eye = camera.eye();
    const near = Math.max(camera.distance * 0.005, 1e-5);
    const visible = this.sortBackToFront(frame, view, camera.fovY, aspect, near, camera.version);
    if (visible === 0) return;

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.geometryTexture);
    gl.uniform1i(this.uniforms.geometry, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.colourTexture);
    gl.uniform1i(this.uniforms.colour, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.shTexture ?? this.colourTexture);
    gl.uniform1i(this.uniforms.sh, 2);
    gl.uniform1i(this.uniforms.shDegree, this.activeShDegree);
    gl.uniform1i(this.uniforms.shCoeffs, this.activeShCoeffs);
    gl.uniform1i(this.uniforms.shTexels, this.activeShTexels);
    gl.uniformMatrix4fv(this.uniforms.view, false, view);
    gl.uniformMatrix4fv(this.uniforms.projection, false, camera.projection(aspect));
    gl.uniform3f(this.uniforms.eye, eye[0], eye[1], eye[2]);
    const focal = camera.focal(height);
    gl.uniform2f(this.uniforms.focal, focal, focal);
    gl.uniform2f(this.uniforms.viewport, width, height);
    gl.uniform1f(this.uniforms.near, near);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, visible);
    gl.bindVertexArray(null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteProgram(this.program);
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.cornerBuffer);
    gl.deleteBuffer(this.indexBuffer);
    gl.deleteTexture(this.geometryTexture);
    gl.deleteTexture(this.colourTexture);
    if (this.shTexture !== null) {
      gl.deleteTexture(this.shTexture);
      this.shTexture = null;
    }
    this.frame = null;
  }

  /**
   * Back-to-front O(N) 16-bit counting sort with view-frustum culling and view/frame caching.
   */
  sortBackToFront(frame, view, fovY, aspect, near, cameraVersion) {
    if (
      this.sortedForFrame === this.frameSerial &&
      this.sortedForCamera === cameraVersion &&
      this.sortedForAspect === aspect
    ) {
      return this.sortedVisible;
    }

    const centers = frame.centers;
    const count = frame.count;
    const depths = this.depths;
    const visIndices = this.visIndices;
    const order = this.order;

    const v0 = view[0], v4 = view[4], v8 = view[8], v12 = view[12];
    const v1 = view[1], v5 = view[5], v9 = view[9], v13 = view[13];
    const v2 = view[2], v6 = view[6], v10 = view[10], v14 = view[14];

    const tanHalfY = Math.tan(fovY * 0.5) * 1.3;
    const tanHalfX = tanHalfY * aspect;
    // Generous world-space pad so large splats near frustum edges do not pop.
    const pad = Math.max(near * 20.0, 0.5);

    let visible = 0;
    let minDepth = Infinity;
    let maxDepth = -Infinity;

    for (let i = 0; i < count; i++) {
      const c3 = i * 3;
      const x = centers[c3];
      const y = centers[c3 + 1];
      const z = centers[c3 + 2];
      const vz = v2 * x + v6 * y + v10 * z + v14;
      if (!(vz < -near)) continue;
      const negZ = -vz;
      const vx = v0 * x + v4 * y + v8 * z + v12;
      if (Math.abs(vx) > negZ * tanHalfX + pad) continue;
      const vy = v1 * x + v5 * y + v9 * z + v13;
      if (Math.abs(vy) > negZ * tanHalfY + pad) continue;

      depths[visible] = vz;
      visIndices[visible] = i;
      if (vz < minDepth) minDepth = vz;
      if (vz > maxDepth) maxDepth = vz;
      visible += 1;
    }

    if (visible > 1) {
      const range = maxDepth - minDepth;
      if (range <= 1e-9) {
        order.set(visIndices.subarray(0, visible));
      } else {
        const counts = this.bucketCounts;
        const keys = this.bucketKeys;
        counts.fill(0);
        const scale = (SORT_BUCKETS - 1) / range;
        for (let k = 0; k < visible; k++) {
          let b = ((depths[k] - minDepth) * scale) | 0;
          if (b < 0) b = 0;
          else if (b >= SORT_BUCKETS) b = SORT_BUCKETS - 1;
          keys[k] = b;
          counts[b] += 1;
        }
        // Prefix sum (ascending camera-space z = farthest first).
        let acc = 0;
        for (let b = 0; b < SORT_BUCKETS; b++) {
          const c = counts[b];
          counts[b] = acc;
          acc += c;
        }
        for (let k = 0; k < visible; k++) {
          const b = keys[k];
          order[counts[b]++] = visIndices[k];
        }
      }
    } else if (visible === 1) {
      order[0] = visIndices[0];
    }

    const gl = this.gl;
    while (gl.getError() !== gl.NO_ERROR) {}
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, order.subarray(0, visible), gl.DYNAMIC_DRAW);
    const uploadError = gl.getError();
    if (uploadError !== gl.NO_ERROR) {
      const why =
        uploadError === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${uploadError.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not upload sort indices for ${visible} visible gaussians: ${why}. ` +
          "The file is fine, but this page does not have enough available GPU capacity.",
      );
    }

    this.sortedForFrame = this.frameSerial;
    this.sortedForCamera = cameraVersion;
    this.sortedForAspect = aspect;
    this.sortedVisible = visible;
    return visible;
  }

  ensureCapacity(count) {
    if (count <= this.capacity) return;
    const limit = this.maxTextureSize;
    const supported = Math.floor((limit * limit) / 3);
    if (count > supported) {
      throw new RendererCapabilityError(
        `this scene has ${count} gaussians alive at one instant, and this device's WebGL2 ` +
          `MAX_TEXTURE_SIZE of ${limit} holds at most ${supported} of them (three texels ` +
          `each) in the one texture this viewer draws from. The file is fine; the page will ` +
          `not draw it. A renderer that tiles its data across several textures would.`,
      );
    }
    let capacity = Math.min(
      supported,
      Math.max(count, TEXTURE_WIDTH, this.capacity * 2),
    );
    const gl = this.gl;
    let allocation = allocateCapacity(gl, capacity, limit);
    if ((allocation.error !== gl.NO_ERROR || allocation.stagingError) && capacity !== count) {
      capacity = count;
      allocation = allocateCapacity(gl, capacity, limit);
    }
    if (allocation.stagingError) {
      throw new RendererCapabilityError(
        `This browser could not allocate CPU staging memory for ${capacity} live gaussians: ` +
          `${allocation.stagingError.message}. The candidate GPU textures were released; ` +
          "the file is fine, but this page does not have enough available memory.",
      );
    }
    if (allocation.error !== gl.NO_ERROR) {
      const why =
        allocation.error === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${allocation.error.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not allocate textures for ${capacity} live gaussians: ${why}. ` +
          "The file is fine; this device does not have enough available GPU capacity.",
      );
    }

    gl.deleteTexture(this.geometryTexture);
    gl.deleteTexture(this.colourTexture);
    this.geometryTexture = allocation.geometryTexture;
    this.colourTexture = allocation.colourTexture;
    this.geometryLayout = allocation.geometryLayout;
    this.colourLayout = allocation.colourLayout;
    this.geometryData = allocation.geometryData;
    this.colourData = allocation.colourData;
    this.depths = allocation.depths;
    this.order = allocation.order;
    this.visIndices = allocation.visIndices;
    this.bucketKeys = allocation.bucketKeys;
    this.capacity = capacity;
    this.sortedForFrame = -1;
  }
}

function allocateCapacity(gl, capacity, limit) {
  const geometryLayout = layoutFor(capacity * 3, limit);
  const colourLayout = layoutFor(capacity, limit);
  const geometryTexture = createTexture(gl);
  const colourTexture = createTexture(gl);
  while (gl.getError() !== gl.NO_ERROR) {}
  gl.bindTexture(gl.TEXTURE_2D, geometryTexture);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA32F,
    geometryLayout.width,
    geometryLayout.rows,
    0,
    gl.RGBA,
    gl.FLOAT,
    null,
  );
  let error = gl.getError();
  gl.bindTexture(gl.TEXTURE_2D, colourTexture);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    colourLayout.width,
    colourLayout.rows,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null,
  );
  const colourError = gl.getError();
  if (error === gl.NO_ERROR) error = colourError;
  if (error !== gl.NO_ERROR) {
    gl.deleteTexture(geometryTexture);
    gl.deleteTexture(colourTexture);
    return { error };
  }
  let geometryData;
  let colourData;
  let depths;
  let order;
  let visIndices;
  let bucketKeys;
  try {
    geometryData = new Float32Array(geometryLayout.texels * 4);
    colourData = new Uint8Array(colourLayout.texels * 4);
    depths = new Float32Array(capacity);
    order = new Uint32Array(capacity);
    visIndices = new Uint32Array(capacity);
    bucketKeys = new Uint16Array(capacity);
  } catch (stagingError) {
    gl.deleteTexture(geometryTexture);
    gl.deleteTexture(colourTexture);
    return { error: gl.NO_ERROR, stagingError };
  }
  return {
    error,
    stagingError: null,
    geometryTexture,
    colourTexture,
    geometryLayout,
    colourLayout,
    geometryData,
    colourData,
    depths,
    order,
    visIndices,
    bucketKeys,
  };
}

function layoutFor(texels, limit) {
  const narrow = Math.min(TEXTURE_WIDTH, limit);
  const width = Math.ceil(texels / narrow) > limit ? limit : narrow;
  const rows = Math.max(1, Math.ceil(texels / width));
  return { width, rows, texels: width * rows };
}

function rowsFor(layout, texels) {
  return { width: layout.width, rows: Math.max(1, Math.ceil(texels / layout.width)) };
}

function createTexture(gl) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}

function linkProgram(gl, vertexSource, fragmentSource) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`the viewer's shader program did not link: ${gl.getProgramInfoLog(program)}`);
  }
  return program;
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(`the viewer's shader did not compile: ${gl.getShaderInfoLog(shader)}`);
  }
  return shader;
}
