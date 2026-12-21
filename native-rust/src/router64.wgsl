// Router programs in DOUBLE precision (needs wgpu::Features::SHADER_F64).
//
// Goal: the same numbers as vanilla Minecraft. Every noise/blend/gradient formula below follows
// the JVM code operation by operation (ImprovedNoise.noise/sampleAndLerp, PerlinNoise.getValue,
// NormalNoise.getValue, BlendedNoise.compute, Mth.clampedMap, ...), in f64, from exact absolute
// block coordinates. Splines stay f32 because vanilla CubicSpline is float.
//
// Only + - * /, comparisons, select and int<->float conversions are used on f64: some backends
// (DX12/DXIL) have no f64 floor/fract/mix, so floor is done through i32.
//
// Bindings are a subset of the shared layout in lib.rs (same binding numbers/kinds):
//   0 perm atlas (u32, 512 per table)   2 results (f64)        3 points (f32 offsets)
//   4 program data block (f64)          5 uniforms             7 input columns (f64)
//   8/9 spline atlases (f32)            10 op atlas

struct SamplePoint {
    dx: f32,
    dy: f32,
    dz: f32,
    _pad: f32,
};

struct FusedUniforms {
    point_count: u32,
    octave_count: u32,      // router: op count
    value_factor: f32,      // unused here
    extra_count: u32,       // router: input stride
    node_offset: u32,       // router: op atlas base
    table_offset: u32,      // router: perm atlas slot of the program's table 0
    spline_node_base: u32,
    spline_table_base: u32,
};

struct SplineNode {
    op_type: u32,
    coord_idx: u32,
    count: u32,
    payload: u32,
};

struct GraphNode {
    op: u32,
    arg_u32: u32,
    param0: u32,
    param1: u32,
};

@group(0) @binding(0) var<storage, read> perm: array<u32>;
@group(0) @binding(2) var<storage, read_write> results: array<f64>;
@group(0) @binding(3) var<storage, read> points: array<SamplePoint>;
@group(0) @binding(4) var<storage, read> rdata: array<f64>;
@group(0) @binding(5) var<uniform> um: FusedUniforms;
@group(0) @binding(7) var<storage, read> rin: array<f64>;
@group(0) @binding(8) var<storage, read> spline_nodes: array<SplineNode>;
@group(0) @binding(9) var<storage, read> spline_tables: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read> graph_nodes: array<GraphNode>;
// Level-parallel pre-pass output: levels[job * point_count + point] (f64).
@group(0) @binding(11) var<storage, read_write> levels: array<f64>;

// Data header (written per batch by RouterProgram.writeData):
//   [0..2] batch origin (block x, y, z)   [3] NormalNoise input factor 1.0181268882175227
//   [4] (double) 1.0E-7F                  [5] 3.3554432E7 (PerlinNoise.wrap)
//   [6] 2^-25 = 1 / 3.3554432E7           [7] 0.5
//   [8] level job table start             [9] level job count  (static, set by the compiler)
//
// Noise descriptor (16 doubles): levelsStart, nFirst, nSecond, valueFactor, sx, sy, sz, mapping,
//   outMult, jobBase (-1 = not precomputed), shifted (0/1), srcX, srcY, srcZ, 0, 0
//   src >= 0: input column, src < 0: constant at data[-src - 1]
// Level job (4 doubles): kind 0 = noise level {desc, levelPtr, second}, kind 1 = blended level {block, index, 0}
//
// um.value_factor = 1 when the pre-pass ran for this batch (precomputed levels are valid).
//
// Speed note: f64 division is very slow on consumer GPUs. Division by a power of two is replaced
// by multiplication with its exact reciprocal - bit-identical in IEEE arithmetic.

fn cd(i: i32) -> f64 {
    return f64(i);
}

// Mth.floor for |x| < 2^31.
fn floor_i(x: f64) -> i32 {
    let t = i32(x); // rounds toward zero
    return select(t, t - 1, f64(t) > x);
}

fn floor_d(x: f64) -> f64 {
    return f64(floor_i(x));
}

// PerlinNoise.wrap: d - (double) Mth.lfloor(d / 3.3554432E7 + 0.5) * 3.3554432E7
fn wrap_d(d: f64) -> f64 {
    // d / 2^25 == d * 2^-25 exactly
    return d - floor_d(d * rdata[6] + rdata[7]) * rdata[5];
}

// Mth.lerp_d(delta, start, end) = start + delta * (end - start)
fn lerp_d(t: f64, a: f64, b: f64) -> f64 {
    return a + t * (b - a);
}

// Mth.smoothstep
fn smooth_d(d: f64) -> f64 {
    return d * d * d * (d * (d * cd(6) - cd(15)) + cd(10));
}

// ImprovedNoise.gradDot = SimplexNoise.dot(GRADIENT[hash & 15], x, y, z); all weights are 0/+-1.
fn grad_d(hash: u32, x: f64, y: f64, z: f64) -> f64 {
    switch (hash & 15u) {
        case 0u, 12u: { return x + y; }
        case 1u, 14u: { return -x + y; }
        case 2u:      { return x - y; }
        case 3u:      { return -x - y; }
        case 4u:      { return x + z; }
        case 5u:      { return -x + z; }
        case 6u:      { return x - z; }
        case 7u:      { return -x - z; }
        case 8u:      { return y + z; }
        case 9u, 13u: { return -y + z; }
        case 10u:     { return y - z; }
        default:      { return -y - z; }
    }
}

// ImprovedNoise.sampleAndLerp. Tables hold 512 entries (doubled), so p(i + y) == perm[p(i) + (y & 255)].
fn sample_and_lerp(base: u32, ix: u32, iy: u32, iz: u32, xd: f64, yd: f64, zd: f64, y_fade: f64) -> f64 {
    let i = perm[base + ix];
    let j = perm[base + ix + 1u];
    let k = perm[base + i + iy];
    let l = perm[base + i + iy + 1u];
    let m = perm[base + j + iy];
    let n = perm[base + j + iy + 1u];

    let one = cd(1);
    let d = grad_d(perm[base + k + iz], xd, yd, zd);
    let e = grad_d(perm[base + m + iz], xd - one, yd, zd);
    let f = grad_d(perm[base + l + iz], xd, yd - one, zd);
    let g = grad_d(perm[base + n + iz], xd - one, yd - one, zd);
    let h = grad_d(perm[base + k + iz + 1u], xd, yd, zd - one);
    let o = grad_d(perm[base + m + iz + 1u], xd - one, yd, zd - one);
    let p = grad_d(perm[base + l + iz + 1u], xd, yd - one, zd - one);
    let q = grad_d(perm[base + n + iz + 1u], xd - one, yd - one, zd - one);

    let r = smooth_d(xd);
    let s = smooth_d(y_fade);
    let t = smooth_d(zd);
    // Mth.lerp3(r, s, t, d, e, f, g, h, o, p, q)
    let a = lerp_d(s, lerp_d(r, d, e), lerp_d(r, f, g));
    let b = lerp_d(s, lerp_d(r, h, o), lerp_d(r, p, q));
    return lerp_d(t, a, b);
}

// ImprovedNoise.noise(x, y, z, yScale, yMax); xo/yo/zo are the instance offsets.
fn improved(base: u32, xo: f64, yo: f64, zo: f64, x: f64, y: f64, z: f64, y_scale: f64, y_max: f64) -> f64 {
    let d = x + xo;
    let e = y + yo;
    let f = z + zo;
    let i = floor_i(d);
    let j = floor_i(e);
    let k = floor_i(f);
    let g = d - f64(i);
    let h = e - f64(j);
    let l = f - f64(k);
    var o = cd(0);
    if (y_scale != cd(0)) {
        var m = h;
        if (y_max >= cd(0) && y_max < h) {
            m = y_max;
        }
        o = floor_d(m / y_scale + rdata[4]) * y_scale;
    }
    return sample_and_lerp(base, u32(i) & 255u, u32(j) & 255u, u32(k) & 255u, g, h - o, l, h);
}

fn perm_base(table: f64) -> u32 {
    return (um.table_offset + u32(table)) * 512u;
}

// One PerlinNoise level (8 doubles: xo, yo, zo, e, amp, f, table, 0):  amp * noise(wrap_d(x*e), ...) * f
fn perlin_level(b: u32, x: f64, y: f64, z: f64) -> f64 {
    let e = rdata[b + 3u];
    let g = improved(perm_base(rdata[b + 6u]), rdata[b], rdata[b + 1u], rdata[b + 2u],
                     wrap_d(x * e), wrap_d(y * e), wrap_d(z * e), cd(0), cd(0));
    return rdata[b + 4u] * g * rdata[b + 5u];
}

// NormalNoise.getValue(x, y, z). Descriptor: levelsStart, nFirst, nSecond, valueFactor, ...
fn normal_noise(desc: u32, x: f64, y: f64, z: f64) -> f64 {
    let start = u32(rdata[desc]);
    let n1 = u32(rdata[desc + 1u]);
    let n2 = u32(rdata[desc + 2u]);
    var d1 = cd(0);
    for (var i: u32 = 0u; i < n1; i = i + 1u) {
        d1 = d1 + perlin_level(start + i * 8u, x, y, z);
    }
    let fac = rdata[3];
    let x2 = x * fac;
    let y2 = y * fac;
    let z2 = z * fac;
    var d2 = cd(0);
    for (var i: u32 = 0u; i < n2; i = i + 1u) {
        d2 = d2 + perlin_level(start + (n1 + i) * 8u, x2, y2, z2);
    }
    return (d1 + d2) * rdata[desc + 3u];
}

// Block coordinates as the noise node maps them: 0 = (x,y,z), 1 = (x,0,z) ShiftA, 2 = (z,x,0) ShiftB.
fn mapped_coords(desc: u32, ax: f64, ay: f64, az: f64) -> vec3<f64> {
    let mapping = u32(rdata[desc + 7u]);
    if (mapping == 1u) {
        return vec3<f64>(ax, cd(0), az);
    }
    if (mapping == 2u) {
        return vec3<f64>(az, ax, cd(0));
    }
    return vec3<f64>(ax, ay, az);
}

fn shift_src(src: f64, p: u32) -> f64 {
    if (src >= cd(0)) {
        return rin[p * um.extra_count + u32(src)];
    }
    return rdata[u32(-src - cd(1))];
}

// Coordinates a noise op passes to NormalNoise.getValue (same expressions as ops 16 / 17).
fn noise_xyz(desc: u32, p: u32, ax: f64, ay: f64, az: f64) -> vec3<f64> {
    if (rdata[desc + 10u] > cd(0)) {
        return vec3<f64>(ax * rdata[desc + 4u] + shift_src(rdata[desc + 11u], p),
                         ay * rdata[desc + 5u] + shift_src(rdata[desc + 12u], p),
                         az * rdata[desc + 6u] + shift_src(rdata[desc + 13u], p));
    }
    let c = mapped_coords(desc, ax, ay, az);
    return vec3<f64>(c.x * rdata[desc + 4u], c.y * rdata[desc + 5u], c.z * rdata[desc + 6u]);
}

fn have_levels() -> bool {
    return um.value_factor > 0.5;
}

// NormalNoise.getValue from precomputed level values, summed in the original order.
fn normal_noise_pre(desc: u32, job_base: u32, p: u32) -> f64 {
    let n1 = u32(rdata[desc + 1u]);
    let n2 = u32(rdata[desc + 2u]);
    let pc = um.point_count;
    var d1 = cd(0);
    for (var i: u32 = 0u; i < n1; i = i + 1u) {
        d1 = d1 + levels[(job_base + i) * pc + p];
    }
    var d2 = cd(0);
    for (var i: u32 = 0u; i < n2; i = i + 1u) {
        d2 = d2 + levels[(job_base + n1 + i) * pc + p];
    }
    return (d1 + d2) * rdata[desc + 3u];
}

// BlendedNoise.compute. Block: xzMul, yMul, xzFactor, yFactor, smear, 0, 0, 0, then 40 x {xo, yo, zo, table|-1}.
fn blended_level(blk: u32, idx: u32, x: f64, y: f64, z: f64, y_scale: f64, y_max: f64, present: ptr<function, bool>) -> f64 {
    let b = blk + 8u + idx * 4u;
    let table = rdata[b + 3u];
    if (table < cd(0)) {
        *present = false;
        return cd(0);
    }
    *present = true;
    return improved(perm_base(table), rdata[b], rdata[b + 1u], rdata[b + 2u], x, y, z, y_scale, y_max);
}

// One BlendedNoise level value for the pre-pass: exactly the noise(...) call blended_noise makes
// for level idx (0..7 main, 8..23 min limit, 24..39 max limit); 0 when the level is absent.
fn blended_level_value(blk: u32, idx: u32, ax: f64, ay: f64, az: f64) -> f64 {
    let xz_mul = rdata[blk];
    let y_mul = rdata[blk + 1u];
    let d = ax * xz_mul;
    let e = ay * y_mul;
    let f = az * xz_mul;
    let j = y_mul * rdata[blk + 4u];
    let half = rdata[7];
    var present = false;
    if (idx < 8u) {
        let xz_factor = rdata[blk + 2u];
        let y_factor = rdata[blk + 3u];
        let g = d / xz_factor;
        let h = e / y_factor;
        let i = f / xz_factor;
        let k = j / y_factor;
        var o = cd(1);
        for (var q: u32 = 0u; q < idx; q = q + 1u) {
            o = o * half;
        }
        return blended_level(blk, idx, wrap_d(g * o), wrap_d(h * o), wrap_d(i * o), k * o, h * o, &present);
    }
    let r = (idx - 8u) % 16u;
    var o = cd(1);
    for (var q: u32 = 0u; q < r; q = q + 1u) {
        o = o * half;
    }
    return blended_level(blk, idx, wrap_d(d * o), wrap_d(e * o), wrap_d(f * o), j * o, e * o, &present);
}

fn blended_noise(blk: u32, ax: f64, ay: f64, az: f64, p: u32) -> f64 {
    let pre = have_levels() && rdata[blk + 5u] >= cd(0);
    let job_base = u32(select(cd(0), rdata[blk + 5u], pre));
    let pc = um.point_count;
    let xz_mul = rdata[blk];
    let y_mul = rdata[blk + 1u];
    let xz_factor = rdata[blk + 2u];
    let y_factor = rdata[blk + 3u];
    let smear = rdata[blk + 4u];

    let d = ax * xz_mul;
    let e = ay * y_mul;
    let f = az * xz_mul;
    let g = d / xz_factor;
    let h = e / y_factor;
    let i = f / xz_factor;
    let j = y_mul * smear;
    let k = j / y_factor;
    var l = cd(0);
    var m = cd(0);
    var n = cd(0);
    var present = false;

    // o = 1, 1/2, 1/4, ... ; v / o == v * inv_o and o / 2 == o * 0.5 exactly (powers of two)
    let half = rdata[7];
    var o = cd(1);
    var inv_o = cd(1);
    for (var q: u32 = 0u; q < 8u; q = q + 1u) {
        var v = cd(0);
        if (pre) {
            present = rdata[blk + 8u + q * 4u + 3u] >= cd(0);
            v = levels[(job_base + q) * pc + p];
        } else {
            v = blended_level(blk, q, wrap_d(g * o), wrap_d(h * o), wrap_d(i * o), k * o, h * o, &present);
        }
        if (present) {
            n = n + v * inv_o;
        }
        o = o * half;
        inv_o = inv_o * cd(2);
    }

    let q = (n / cd(10) + cd(1)) * half;
    let bl2 = q >= cd(1);
    let bl3 = q <= cd(0);
    o = cd(1);
    inv_o = cd(1);
    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
        let s = wrap_d(d * o);
        let t = wrap_d(e * o);
        let u = wrap_d(f * o);
        let v = j * o;
        if (!bl2) {
            var w = cd(0);
            if (pre) {
                present = rdata[blk + 8u + (8u + r) * 4u + 3u] >= cd(0);
                w = levels[(job_base + 8u + r) * pc + p];
            } else {
                w = blended_level(blk, 8u + r, s, t, u, v, e * o, &present);
            }
            if (present) {
                l = l + w * inv_o;
            }
        }
        if (!bl3) {
            var w = cd(0);
            if (pre) {
                present = rdata[blk + 8u + (24u + r) * 4u + 3u] >= cd(0);
                w = levels[(job_base + 24u + r) * pc + p];
            } else {
                w = blended_level(blk, 24u + r, s, t, u, v, e * o, &present);
            }
            if (present) {
                m = m + w * inv_o;
            }
        }
        o = o * half;
        inv_o = inv_o * cd(2);
    }
    // Mth.clampedLerp(l / 512.0, m / 512.0, q) / 128.0
    let a = l * (half * half * half * half * half * half * half * half * half); // / 512
    let b = m * (half * half * half * half * half * half * half * half * half);
    var res = lerp_d(q, a, b);
    if (q < cd(0)) {
        res = a;
    } else if (q > cd(1)) {
        res = b;
    }
    return res * (half * half * half * half * half * half * half); // / 128
}

// ---- splines: float, exactly like CubicSpline.Multipoint.apply --------------------------------

// Opaque to the optimiser (point_count is never 0): stops a*b+c from being contracted into an
// FMA, which would round differently from the JVM's float arithmetic.
fn nc(v: f32) -> f32 {
    return select(v, 0.0, um.point_count == 0u);
}

fn lerp_f(t: f32, a: f32, b: f32) -> f32 {
    return a + nc(t * (b - a));
}

fn spline_eval(node_base: u32, node_count: u32, tbl_global_base: u32, coords: ptr<function, array<f32, 32>>) -> f32 {
    var stack: array<f32, 64>;
    var sp: u32 = 0u;

    for (var pc: u32 = 0u; pc < node_count; pc = pc + 1u) {
        let node = spline_nodes[node_base + pc];
        if (node.op_type == 0u) {
            stack[sp] = bitcast<f32>(node.payload);
            sp = sp + 1u;
        } else {
            let cnt = node.count;
            let tbl = tbl_global_base + node.payload;
            let f = (*coords)[node.coord_idx];
            let child = sp - cnt;
            var res: f32;
            // findIntervalStart: last i with f >= locations[i], or -1
            let first = spline_tables[tbl];
            if (f < first.x) {
                // linearExtend(f, locations, value0, derivatives, 0)
                res = select(stack[child] + nc(first.y * (f - first.x)), stack[child], first.y == 0.0);
            } else {
                let last = spline_tables[tbl + cnt - 1u];
                if (f >= last.x) {
                    res = select(stack[child + cnt - 1u] + nc(last.y * (f - last.x)), stack[child + cnt - 1u], last.y == 0.0);
                } else {
                    var lo: u32 = 0u;
                    var hi: u32 = cnt - 1u;
                    while (hi - lo > 1u) {
                        let mid = (lo + hi) >> 1u;
                        if (f < spline_tables[tbl + mid].x) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    let e0 = spline_tables[tbl + lo];
                    let e1 = spline_tables[tbl + lo + 1u];
                    let g = e0.x;
                    let h = e1.x;
                    let k = (f - g) / (h - g);
                    let n = e0.y;
                    let o = e1.y;
                    let p = stack[child + lo];
                    let q = stack[child + lo + 1u];
                    let r = nc(n * (h - g)) - (q - p);
                    let s = nc(-o * (h - g)) + (q - p);
                    res = lerp_f(k, p, q) + nc(nc(k * (1.0 - k)) * lerp_f(k, r, s));
                }
            }
            stack[child] = res;
            sp = child + 1u;
        }
    }
    return stack[0];
}

// ---- ops (shared by the interpreter below and by generated per-program kernels) -------------

fn op_min(a: f64, b: f64) -> f64 {
    return select(b, a, a <= b);
}

fn op_max(a: f64, b: f64) -> f64 {
    return select(b, a, a >= b);
}

// Mth.clamp(v, lo, hi)
fn op_clamp(v: f64, lo: f64, hi: f64) -> f64 {
    return select(select(v, hi, v > hi), lo, v < lo);
}

fn op_abs(v: f64) -> f64 {
    return select(v, -v, v < cd(0));
}

fn op_half_negative(v: f64) -> f64 {
    return select(v * rdata[7], v, v > cd(0));
}

fn op_quarter_negative(v: f64) -> f64 {
    return select(v * (rdata[7] * rdata[7]), v, v > cd(0));
}

fn op_squeeze(v: f64) -> f64 {
    let e = select(select(v, cd(1), v > cd(1)), cd(-1), v < cd(-1));
    return e * rdata[7] - e * e * e / cd(24);
}

// RangeChoice
fn op_range(v_in: f64, v_yes: f64, v_no: f64, lo: f64, hi: f64) -> f64 {
    return select(v_no, v_yes, v_in >= lo && v_in < hi);
}

// YClampedGradient: Mth.clampedMap(blockY, fromY, toY, fromValue, toValue)
fn op_ygrad(b: u32, ay: f64) -> f64 {
    let t = (ay - rdata[b]) / (rdata[b + 1u] - rdata[b]);
    let from_v = rdata[b + 2u];
    let to_v = rdata[b + 3u];
    var r = lerp_d(t, from_v, to_v);
    if (t < cd(0)) {
        r = from_v;
    } else if (t > cd(1)) {
        r = to_v;
    }
    return r;
}

// Noise / ShiftA / ShiftB / Shift
fn op_noise(desc: u32, idx: u32, ax: f64, ay: f64, az: f64) -> f64 {
    var v = cd(0);
    if (have_levels() && rdata[desc + 9u] >= cd(0)) {
        v = normal_noise_pre(desc, u32(rdata[desc + 9u]), idx);
    } else {
        let c = mapped_coords(desc, ax, ay, az);
        v = normal_noise(desc, c.x * rdata[desc + 4u], c.y * rdata[desc + 5u], c.z * rdata[desc + 6u]);
    }
    return v * rdata[desc + 8u];
}

// DensityFunctions.ShiftedNoise: noise(blockX * xzScale + shiftX, ...)
fn op_shifted(desc: u32, idx: u32, ax: f64, ay: f64, az: f64, sx: f64, sy: f64, sz: f64) -> f64 {
    if (have_levels() && rdata[desc + 9u] >= cd(0)) {
        return normal_noise_pre(desc, u32(rdata[desc + 9u]), idx);
    }
    return normal_noise(desc, ax * rdata[desc + 4u] + sx, ay * rdata[desc + 5u] + sy, az * rdata[desc + 6u] + sz);
}

// MulOrAdd: d + argument / d * argument
fn op_muladd(v: f64, k: f64, mul: bool) -> f64 {
    return select(v + k, v * k, mul);
}

// WeirdScaledSampler: e = rarity(input); e * |noise(x / e, y / e, z / e)|
fn op_weird(desc: u32, t: u32, d: f64, ax: f64, ay: f64, az: f64) -> f64 {
    let k = u32(rdata[t]);
    var e = rdata[t + 1u + k + k];
    for (var r: u32 = 0u; r < k; r = r + 1u) {
        if (d < rdata[t + 1u + r]) {
            e = rdata[t + 1u + k + r];
            break;
        }
    }
    let v = normal_noise(desc, ax / e, ay / e, az / e);
    return e * op_abs(v);
}

// Block position of a block program's point (BlockFill), when the batch has no points buffer:
// rdata[10] = geometry block + 1, rdata[11] = index of the batch's first block. The index runs in
// doFill's loop order (cell x, cell z, cell y top-down, y in cell top-down, x, z; ChunkLayout).
fn layout_point(geo: u32, kk: u32) -> SamplePoint {
    let cw = u32(rdata[geo]);
    let ch = u32(rdata[geo + 1u]);
    let cxz = u32(rdata[geo + 2u]) - 1u;
    let ncy = u32(rdata[geo + 3u]) - 1u;
    var k = kk;
    let iz = k % cw;
    k = k / cw;
    let ix = k % cw;
    k = k / cw;
    let iy = ch - 1u - (k % ch);
    k = k / ch;
    let cy = ncy - 1u - (k % ncy);
    k = k / ncy;
    let cz = k % cxz;
    let cx = k / cxz;
    return SamplePoint(f32(cx * cw + ix), f32(cy * ch + iy), f32(cz * cw + iz), 0.0);
}

fn point_at(idx: u32) -> SamplePoint {
    if (rdata[10] > cd(0)) {
        return layout_point(u32(rdata[10]) - 1u, idx + u32(rdata[11]));
    }
    return points[idx];
}

// Interpolated marker at a block (op 22, block programs of BlockFill): the cell-corner grid of
// the marker sits in rin at gbase, laid out [x corner][z corner][y corner]; the block position
// is the point's offset from the chunk origin. Geometry block at rdata[geo]: cellW, cellH,
// corners per x/z side, corners along y, then cellW x-deltas (i / cellW) and cellH y-deltas.
// mode 0: Mth.lerp3 (x, then y, then z) - what NoiseChunk's interpolators return while it fills
//         cache_all_in_cell (the final density);
// mode 1: updateForY / updateForX / updateForZ order (y, then x, then z) - the plain value.
fn op_interp(gbase: u32, geo: u32, mode: u32, pt: SamplePoint) -> f64 {
    let cw = u32(rdata[geo]);
    let ch = u32(rdata[geo + 1u]);
    let nxz = u32(rdata[geo + 2u]);
    let ny = u32(rdata[geo + 3u]);
    let rx = u32(pt.dx);
    let ry = u32(pt.dy);
    let rz = u32(pt.dz);
    let cx = rx / cw;
    let cy = ry / ch;
    let cz = rz / cw;
    let fx = rdata[geo + 4u + (rx - cx * cw)];
    let fz = rdata[geo + 4u + (rz - cz * cw)];
    let fy = rdata[geo + 4u + cw + (ry - cy * ch)];
    let b00 = gbase + (cx * nxz + cz) * ny + cy;
    let b10 = b00 + nxz * ny;
    let b01 = b00 + ny;
    let b11 = b10 + ny;
    let n000 = rin[b00];
    let n010 = rin[b00 + 1u];
    let n100 = rin[b10];
    let n110 = rin[b10 + 1u];
    let n001 = rin[b01];
    let n011 = rin[b01 + 1u];
    let n101 = rin[b11];
    let n111 = rin[b11 + 1u];
    if (mode == 0u) {
        let a = lerp_d(fy, lerp_d(fx, n000, n100), lerp_d(fx, n010, n110));
        let b = lerp_d(fy, lerp_d(fx, n001, n101), lerp_d(fx, n011, n111));
        return lerp_d(fz, a, b);
    }
    let a = lerp_d(fx, lerp_d(fy, n000, n010), lerp_d(fy, n100, n110));
    let b = lerp_d(fx, lerp_d(fy, n001, n011), lerp_d(fy, n101, n111));
    return lerp_d(fz, a, b);
}

// ---- interpreter ----------------------------------------------------------------------------

// 16 threads per workgroup: a chunk-sized batch (~1200 points) then spreads over every SM, and
// consumer GPUs have only a few f64 units per SM anyway.
@compute @workgroup_size(16)
fn main_router64(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= um.point_count) {
        return;
    }

    let pt = point_at(idx);
    // Exact absolute block coordinates (origin and offsets are integers).
    let ax = rdata[0] + f64(pt.dx);
    let ay = rdata[1] + f64(pt.dy);
    let az = rdata[2] + f64(pt.dz);

    let op_count = um.octave_count;
    let input_base = idx * um.extra_count;
    let node_base = um.node_offset;

    var stack: array<f64, 64>;
    var sp: u32 = 0u;
    var coords: array<f32, 32>;

    for (var pc: u32 = 0u; pc < op_count; pc = pc + 1u) {
        let node = graph_nodes[node_base + pc];
        switch (node.op) {
            case 0u: { stack[sp] = rdata[node.arg_u32]; sp = sp + 1u; }
            case 1u: { stack[sp] = rin[input_base + node.arg_u32]; sp = sp + 1u; }
            case 2u: { sp = sp - 1u; stack[sp - 1u] = stack[sp - 1u] + stack[sp]; }
            case 3u: { sp = sp - 1u; stack[sp - 1u] = stack[sp - 1u] * stack[sp]; }
            case 4u: { sp = sp - 1u; stack[sp - 1u] = op_min(stack[sp - 1u], stack[sp]); }
            case 5u: { sp = sp - 1u; stack[sp - 1u] = op_max(stack[sp - 1u], stack[sp]); }
            case 6u: { stack[sp - 1u] = op_clamp(stack[sp - 1u], rdata[node.param0], rdata[node.param1]); }
            case 7u: { stack[sp - 1u] = op_abs(stack[sp - 1u]); }
            case 8u: { let v = stack[sp - 1u]; stack[sp - 1u] = v * v; }
            case 9u: { let v = stack[sp - 1u]; stack[sp - 1u] = v * v * v; }
            case 10u: { stack[sp - 1u] = op_half_negative(stack[sp - 1u]); }
            case 11u: { stack[sp - 1u] = op_quarter_negative(stack[sp - 1u]); }
            case 12u: { stack[sp - 1u] = op_squeeze(stack[sp - 1u]); }
            case 13u: {
                sp = sp - 2u;
                stack[sp - 1u] = op_range(stack[sp - 1u], stack[sp], stack[sp + 1u], rdata[node.param0], rdata[node.param1]);
            }
            case 14u: { stack[sp] = op_ygrad(node.arg_u32, ay); sp = sp + 1u; }
            case 16u: { stack[sp] = op_noise(node.arg_u32, idx, ax, ay, az); sp = sp + 1u; }
            case 17u: {
                sp = sp - 3u;
                stack[sp] = op_shifted(node.arg_u32, idx, ax, ay, az, stack[sp], stack[sp + 1u], stack[sp + 2u]);
                sp = sp + 1u;
            }
            case 18u: { // Spline (float, coords converted like Spline.Coordinate.apply)
                let n_count = node.param0 & 0xFFFFu;
                let c_count = node.param0 >> 16u;
                sp = sp - c_count;
                for (var c: u32 = 0u; c < c_count; c = c + 1u) {
                    coords[c] = f32(stack[sp + c]);
                }
                stack[sp] = f64(spline_eval(um.spline_node_base + node.arg_u32, n_count,
                                            um.spline_table_base + node.param1, &coords));
                sp = sp + 1u;
            }
            case 19u: { stack[sp] = blended_noise(node.arg_u32, ax, ay, az, idx); sp = sp + 1u; }
            case 20u: { stack[sp - 1u] = op_muladd(stack[sp - 1u], rdata[node.arg_u32], node.param0 == 1u); }
            case 21u: { stack[sp - 1u] = op_weird(node.arg_u32, node.param0, stack[sp - 1u], ax, ay, az); }
            case 22u: { stack[sp] = op_interp(node.arg_u32, node.param0, node.param1, pt); sp = sp + 1u; }
            default: {
            }
        }
    }

    results[idx] = stack[0];
}

// ---- level-parallel pre-pass ---------------------------------------------------------------
// One thread per (level job, point): the per-thread chain is one octave instead of ~250, so the
// GPU has hundreds of thousands of threads to hide memory latency with. The values are exactly
// the terms the serial code would compute; main_router64 sums them in the original order.

@compute @workgroup_size(64)
fn router64_levels(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let pc = um.point_count;
    let jobs = u32(rdata[9]);
    let g = global_id.x;
    if (g >= pc * jobs) {
        return;
    }
    let job = g / pc;
    let p = g % pc;
    let pt = point_at(p);
    let ax = rdata[0] + f64(pt.dx);
    let ay = rdata[1] + f64(pt.dy);
    let az = rdata[2] + f64(pt.dz);

    let jb = u32(rdata[8]) + job * 4u;
    var v = cd(0);
    if (rdata[jb] < cd(1) / cd(2)) {
        // noise level: amp * noise(wrap(x * e), ...) * f, second perlin on x * 1.0181268882175227
        let desc = u32(rdata[jb + 1u]);
        let lvl = u32(rdata[jb + 2u]);
        var c = noise_xyz(desc, p, ax, ay, az);
        if (rdata[jb + 3u] > cd(0)) {
            let fac = rdata[3];
            c = vec3<f64>(c.x * fac, c.y * fac, c.z * fac);
        }
        v = perlin_level(lvl, c.x, c.y, c.z);
    } else {
        v = blended_level_value(u32(rdata[jb + 1u]), u32(rdata[jb + 2u]), ax, ay, az);
    }
    levels[job * pc + p] = v;
}
