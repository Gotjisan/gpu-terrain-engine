struct NoiseInput {
    ix: u32,
    iy: u32,
    iz: u32,
    perm_offset: u32,
    fx: f32,
    fy_grad: f32,
    fy_fade: f32,
    fz: f32,
};

struct SamplePoint {
    dx: f32,
    dy: f32,
    dz: f32,
    _pad: f32,
};

struct OctaveParam {
    wrapped_base_x: f32,
    wrapped_base_y: f32,
    wrapped_base_z: f32,
    mult: f32,
    weight: f32,
    perm_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

struct BlendedOctaveParam {
    wrapped_base_x: f32,
    wrapped_base_y: f32,
    wrapped_base_z: f32,
    unwrapped_base_y: f32,
    xz_mult: f32,
    y_mult: f32,
    y_scale: f32,
    inv_o: f32,
    perm_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct FusedUniforms {
    point_count: u32,
    octave_count: u32,
    value_factor: f32,
    extra_count: u32,
    node_offset: u32,
    table_offset: u32,
    spline_node_base: u32,   // router programs only
    spline_table_base: u32,  // router programs only
};

struct SplineNode {
    op_type: u32,   // 0 = PUSH_CONST, 1 = EVAL_MULTIPOINT
    coord_idx: u32, // Index of coordinate variable in spline_coords
    count: u32,     // Number of control points K
    payload: u32,   // op 0: bitcast<u32>(float_val) | op 1: local offset in spline_tables
};

struct GraphNode {
    op: u32,
    arg_u32: u32,
    param0: u32,
    param1: u32,
};

@group(0) @binding(0) var<storage, read> perm: array<u32>;
@group(0) @binding(1) var<storage, read> inputs: array<NoiseInput>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<storage, read> fused_points: array<SamplePoint>;
@group(0) @binding(4) var<storage, read> fused_octaves: array<OctaveParam>;
@group(0) @binding(5) var<uniform> fused_meta: FusedUniforms;
@group(0) @binding(6) var<storage, read> blended_octaves: array<BlendedOctaveParam>;
@group(0) @binding(7) var<storage, read> spline_coords: array<f32>;
@group(0) @binding(8) var<storage, read> spline_nodes: array<SplineNode>;
@group(0) @binding(9) var<storage, read> spline_tables: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read> graph_nodes: array<GraphNode>;

fn fade(t: f32) -> f32 {
    let t2 = t * t;
    return t2 * t * fma(t, fma(t, 6.0, -15.0), 10.0);
}

fn grad_dot(hash: u32, x: f32, y: f32, z: f32) -> f32 {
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

fn sample_improved(
    base: u32,
    ix: u32,
    iy: u32,
    iz: u32,
    fx: f32,
    fy_g: f32,
    fy_f: f32,
    fz: f32
) -> f32 {
    let u = fade(fx);
    let v = fade(fy_f);
    let w = fade(fz);

    let a  = perm[base + ix] + iy;
    let aa = perm[base + a] + iz;
    let ab = perm[base + a + 1u] + iz;
    let b  = perm[base + ix + 1u] + iy;
    let ba = perm[base + b] + iz;
    let bb = perm[base + b + 1u] + iz;

    let v000 = grad_dot(perm[base + aa],      fx,       fy_g,       fz);
    let v100 = grad_dot(perm[base + ba],      fx - 1.0, fy_g,       fz);
    let v010 = grad_dot(perm[base + ab],      fx,       fy_g - 1.0, fz);
    let v110 = grad_dot(perm[base + bb],      fx - 1.0, fy_g - 1.0, fz);
    let v001 = grad_dot(perm[base + aa + 1u], fx,       fy_g,       fz - 1.0);
    let v101 = grad_dot(perm[base + ba + 1u], fx - 1.0, fy_g,       fz - 1.0);
    let v011 = grad_dot(perm[base + ab + 1u], fx,       fy_g - 1.0, fz - 1.0);
    let v111 = grad_dot(perm[base + bb + 1u], fx - 1.0, fy_g - 1.0, fz - 1.0);

    let x00 = mix(v000, v100, u);
    let x10 = mix(v010, v110, u);
    let x01 = mix(v001, v101, u);
    let x11 = mix(v011, v111, u);

    let y0 = mix(x00, x10, v);
    let y1 = mix(x01, x11, v);

    return mix(y0, y1, w);
}

fn eval_blended_octave(oct: BlendedOctaveParam, pt: SamplePoint) -> f32 {
    if (oct.perm_offset == 0xFFFFFFFFu) {
        return 0.0;
    }

    let x = oct.wrapped_base_x + pt.dx * oct.xz_mult;
    let y = oct.wrapped_base_y + pt.dy * oct.y_mult;
    let z = oct.wrapped_base_z + pt.dz * oct.xz_mult;

    let fl_x = floor(x);
    let fl_y = floor(y);
    let fl_z = floor(z);

    let ix = u32(i32(fl_x)) & 255u;
    let iy = u32(i32(fl_y)) & 255u;
    let iz = u32(i32(fl_z)) & 255u;

    let fx = x - fl_x;
    let fy_fade = y - fl_y;
    let fz = z - fl_z;
    var fy_grad = fy_fade;

    if (oct.y_scale != 0.0) {
        let y_max = oct.unwrapped_base_y + pt.dy * oct.y_mult;
        let m = select(fy_fade, y_max, y_max >= 0.0 && y_max < fy_fade);
        fy_grad = fy_fade - floor(m / oct.y_scale + 1e-7) * oct.y_scale;
    }

    return sample_improved(oct.perm_offset, ix, iy, iz, fx, fy_grad, fy_fade, fz) * oct.inv_o;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let in_data = inputs[idx];
    outputs[idx] = sample_improved(
        in_data.perm_offset,
        in_data.ix & 255u,
        in_data.iy & 255u,
        in_data.iz & 255u,
        in_data.fx,
        in_data.fy_grad,
        in_data.fy_fade,
        in_data.fz
    );
}

@compute @workgroup_size(64)
fn main_fused_normal(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let pt = fused_points[idx];
    let oct_count = fused_meta.octave_count;
    var sum: f32 = 0.0;

    for (var o: u32 = 0u; o < oct_count; o = o + 1u) {
        let oct = fused_octaves[o];
        let x = oct.wrapped_base_x + pt.dx * oct.mult;
        let y = oct.wrapped_base_y + pt.dy * oct.mult;
        let z = oct.wrapped_base_z + pt.dz * oct.mult;

        let fl_x = floor(x);
        let fl_y = floor(y);
        let fl_z = floor(z);

        let ix = u32(i32(fl_x)) & 255u;
        let iy = u32(i32(fl_y)) & 255u;
        let iz = u32(i32(fl_z)) & 255u;

        let fx = x - fl_x;
        let fy = y - fl_y;
        let fz = z - fl_z;

        sum = sum + sample_improved(oct.perm_offset, ix, iy, iz, fx, fy, fy, fz) * oct.weight;
    }

    outputs[idx] = sum * fused_meta.value_factor;
}

@compute @workgroup_size(64)
fn main_fused_blended(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let pt = fused_points[idx];

    var n: f32 = 0.0;
    for (var p: u32 = 0u; p < 8u; p = p + 1u) {
        n = n + eval_blended_octave(blended_octaves[p], pt);
    }

    let q = clamp((n / 10.0 + 1.0) * 0.5, 0.0, 1.0);

    var l: f32 = 0.0;
    var m: f32 = 0.0;
    if (q < 1.0) {
        for (var r: u32 = 0u; r < 16u; r = r + 1u) {
            l = l + eval_blended_octave(blended_octaves[8u + r], pt);
        }
    }
    if (q > 0.0) {
        for (var r: u32 = 0u; r < 16u; r = r + 1u) {
            m = m + eval_blended_octave(blended_octaves[24u + r], pt);
        }
    }

    outputs[idx] = mix(l / 512.0, m / 512.0, q) / 128.0;
}

@compute @workgroup_size(64)
fn main_fused_spline(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let node_count = fused_meta.octave_count;
    let coord_stride = fused_meta.extra_count;
    let node_base = fused_meta.node_offset;
    let tbl_global_base = fused_meta.table_offset;
    let coord_base = idx * coord_stride;

    var stack: array<f32, 64>;
    var sp: u32 = 0u;

    for (var pc: u32 = 0u; pc < node_count; pc = pc + 1u) {
        let node = spline_nodes[node_base + pc];
        if (node.op_type == 0u) {
            stack[sp] = bitcast<f32>(node.payload);
            sp = sp + 1u;
        } else {
            let k = node.count;
            let tbl_base = tbl_global_base + node.payload;
            let f = spline_coords[coord_base + node.coord_idx];
            let child_base = sp - k;

            var res: f32 = 0.0;
            if (k < 2u) {
                let e0 = spline_tables[tbl_base];
                res = stack[child_base] + e0.y * (f - e0.x);
            } else {
                let first_entry = spline_tables[tbl_base];
                if (f < first_entry.x) {
                    res = stack[child_base] + first_entry.y * (f - first_entry.x);
                } else {
                    let last_entry = spline_tables[tbl_base + k - 1u];
                    if (f >= last_entry.x) {
                        res = stack[child_base + k - 1u] + last_entry.y * (f - last_entry.x);
                    } else {
                        var lo: u32 = 0u;
                        var hi: u32 = k - 1u;
                        while (hi - lo > 1u) {
                            let mid = (lo + hi) >> 1u;
                            if (f < spline_tables[tbl_base + mid].x) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        lo = min(lo, k - 2u);

                        let e0 = spline_tables[tbl_base + lo];
                        let e1 = spline_tables[tbl_base + lo + 1u];
                        let dt = e1.x - e0.x;
                        if (abs(dt) < 1e-12) {
                            res = stack[child_base + lo];
                        } else {
                            let t = (f - e0.x) / dt;
                            let v0 = stack[child_base + lo];
                            let v1 = stack[child_base + lo + 1u];
                            let d0 = e0.y * dt - (v1 - v0);
                            let d1 = -e1.y * dt + (v1 - v0);
                            res = mix(v0, v1, t) + t * (1.0 - t) * mix(d0, d1, t);
                        }
                    }
                }
            }

            stack[child_base] = res;
            sp = child_base + 1u;
        }
    }

    outputs[idx] = stack[0];
}

@compute @workgroup_size(64)
fn main_fused_graph(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let op_count = fused_meta.octave_count;
    let input_stride = fused_meta.extra_count;
    let node_base = fused_meta.node_offset;
    let y_col = fused_meta.table_offset;
    let input_base = idx * input_stride;

    var y_val: f32 = 0.0;
    if (y_col != 0xFFFFFFFFu) {
        y_val = spline_coords[input_base + y_col];
    }

    var stack: array<f32, 64>;
    var sp: u32 = 0u;

    for (var pc: u32 = 0u; pc < op_count; pc = pc + 1u) {
        let node = graph_nodes[node_base + pc];
        switch (node.op) {
            case 0u: { // PUSH_CONST
                stack[sp] = bitcast<f32>(node.arg_u32);
                sp = sp + 1u;
            }
            case 1u: { // LOAD_INPUT
                stack[sp] = spline_coords[input_base + node.arg_u32];
                sp = sp + 1u;
            }
            case 2u: { // ADD
                sp = sp - 1u;
                stack[sp - 1u] = stack[sp - 1u] + stack[sp];
            }
            case 3u: { // MUL
                sp = sp - 1u;
                stack[sp - 1u] = stack[sp - 1u] * stack[sp];
            }
            case 4u: { // MIN
                sp = sp - 1u;
                stack[sp - 1u] = min(stack[sp - 1u], stack[sp]);
            }
            case 5u: { // MAX
                sp = sp - 1u;
                stack[sp - 1u] = max(stack[sp - 1u], stack[sp]);
            }
            case 6u: { // CLAMP
                let lo = bitcast<f32>(node.param0);
                let hi = bitcast<f32>(node.param1);
                stack[sp - 1u] = clamp(stack[sp - 1u], lo, hi);
            }
            case 7u: { // ABS
                stack[sp - 1u] = abs(stack[sp - 1u]);
            }
            case 8u: { // SQUARE
                let v = stack[sp - 1u];
                stack[sp - 1u] = v * v;
            }
            case 9u: { // CUBE
                let v = stack[sp - 1u];
                stack[sp - 1u] = v * v * v;
            }
            case 10u: { // HALF_NEGATIVE
                let v = stack[sp - 1u];
                stack[sp - 1u] = select(v * 0.5, v, v > 0.0);
            }
            case 11u: { // QUARTER_NEGATIVE
                let v = stack[sp - 1u];
                stack[sp - 1u] = select(v * 0.25, v, v > 0.0);
            }
            case 12u: { // SQUEEZE
                let c = clamp(stack[sp - 1u], -1.0, 1.0);
                stack[sp - 1u] = c * 0.5 - (c * c * c) / 24.0;
            }
            case 13u: { // RANGE_CHOICE
                sp = sp - 2u;
                let v_in = stack[sp - 1u];
                let v_yes = stack[sp];
                let v_no = stack[sp + 1u];
                let min_inc = bitcast<f32>(node.param0);
                let max_exc = bitcast<f32>(node.param1);
                stack[sp - 1u] = select(v_no, v_yes, v_in >= min_inc && v_in < max_exc);
            }
            case 14u: { // Y_NORM
                let from_y = bitcast<f32>(node.param0);
                let inv_dy = bitcast<f32>(node.param1);
                stack[sp] = clamp((y_val - from_y) * inv_dy, 0.0, 1.0);
                sp = sp + 1u;
            }
            default: { // 15u: LERP_CONST
                let from_v = bitcast<f32>(node.param0);
                let delta_v = bitcast<f32>(node.param1);
                stack[sp - 1u] = from_v + stack[sp - 1u] * delta_v;
            }
        }
    }

    outputs[idx] = stack[0];
}

// =====================================================================================
// Router programs: one kernel evaluates a whole density-function subtree
// (noises + shifted noises + splines + arithmetic) per point. Installed at RandomState
// level so it also works when C2ME's DFC compiles the rest of the router.
//
// Op codes 0..15 are identical to main_fused_graph. Extra ops:
//   16 NOISE          arg = noise descriptor index                       push 1
//   17 SHIFTED_NOISE  arg = noise descriptor index, pops shiftX,Y,Z      push 1
//   18 SPLINE         arg = node start (rel), param0 = nodes | coords<<16,
//                     param1 = table start (rel); pops `coords` values    push 1
//
// Noise descriptor (stored in fused_octaves, same 32-byte stride as OctaveParam):
//   wrapped_base_x = bitcast<f32>(first octave entry)   wrapped_base_y = bitcast<f32>(octave count)
//   wrapped_base_z = NormalNoise value factor            mult  = output multiplier
//   weight = scale X   perm_offset = bitcast scale Y   _pad0 = bitcast scale Z   _pad1 = coord mapping
//   mapping 0 = (x,y,z), 1 = (x,0,z) [ShiftA], 2 = (z,x,0) [ShiftB]
// Points hold (dx,dy,dz) relative to the batch origin; octave bases are pre-wrapped on the CPU.
// =====================================================================================

fn router_noise_rel(desc_idx: u32, pt: SamplePoint) -> vec3<f32> {
    let d = fused_octaves[desc_idx];
    let scale = vec3<f32>(d.weight, bitcast<f32>(d.perm_offset), bitcast<f32>(d._pad0));
    var m = vec3<f32>(pt.dx, pt.dy, pt.dz);
    if (d._pad1 == 1u) {
        m = vec3<f32>(pt.dx, 0.0, pt.dz);
    } else if (d._pad1 == 2u) {
        m = vec3<f32>(pt.dz, pt.dx, 0.0);
    }
    return m * scale;
}

fn router_noise(desc_idx: u32, rel: vec3<f32>) -> f32 {
    let d = fused_octaves[desc_idx];
    let first = bitcast<u32>(d.wrapped_base_x);
    let count = bitcast<u32>(d.wrapped_base_y);
    var sum: f32 = 0.0;
    for (var o: u32 = 0u; o < count; o = o + 1u) {
        let oct = fused_octaves[first + o];
        let x = oct.wrapped_base_x + rel.x * oct.mult;
        let y = oct.wrapped_base_y + rel.y * oct.mult;
        let z = oct.wrapped_base_z + rel.z * oct.mult;

        let fl_x = floor(x);
        let fl_y = floor(y);
        let fl_z = floor(z);

        let ix = u32(i32(fl_x)) & 255u;
        let iy = u32(i32(fl_y)) & 255u;
        let iz = u32(i32(fl_z)) & 255u;

        let fx = x - fl_x;
        let fy = y - fl_y;
        let fz = z - fl_z;

        sum = sum + sample_improved(oct.perm_offset, ix, iy, iz, fx, fy, fy, fz) * oct.weight;
    }
    return sum * d.wrapped_base_z * d.mult;
}

fn router_spline(
    node_base: u32,
    node_count: u32,
    tbl_global_base: u32,
    coords: ptr<function, array<f32, 32>>
) -> f32 {
    var stack: array<f32, 64>;
    var sp: u32 = 0u;

    for (var pc: u32 = 0u; pc < node_count; pc = pc + 1u) {
        let node = spline_nodes[node_base + pc];
        if (node.op_type == 0u) {
            stack[sp] = bitcast<f32>(node.payload);
            sp = sp + 1u;
        } else {
            let k = node.count;
            let tbl_base = tbl_global_base + node.payload;
            let f = (*coords)[node.coord_idx];
            let child_base = sp - k;

            var res: f32 = 0.0;
            let first_entry = spline_tables[tbl_base];
            if (k < 2u || f < first_entry.x) {
                res = stack[child_base] + first_entry.y * (f - first_entry.x);
            } else {
                let last_entry = spline_tables[tbl_base + k - 1u];
                if (f >= last_entry.x) {
                    res = stack[child_base + k - 1u] + last_entry.y * (f - last_entry.x);
                } else {
                    var lo: u32 = 0u;
                    var hi: u32 = k - 1u;
                    while (hi - lo > 1u) {
                        let mid = (lo + hi) >> 1u;
                        if (f < spline_tables[tbl_base + mid].x) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    let e0 = spline_tables[tbl_base + lo];
                    let e1 = spline_tables[tbl_base + lo + 1u];
                    let dt = e1.x - e0.x;
                    let v0 = stack[child_base + lo];
                    let v1 = stack[child_base + lo + 1u];
                    if (abs(dt) < 1e-12) {
                        res = v0;
                    } else {
                        let t = (f - e0.x) / dt;
                        let d0 = e0.y * dt - (v1 - v0);
                        let d1 = -e1.y * dt + (v1 - v0);
                        res = mix(v0, v1, t) + t * (1.0 - t) * mix(d0, d1, t);
                    }
                }
            }
            stack[child_base] = res;
            sp = child_base + 1u;
        }
    }
    return stack[0];
}

@compute @workgroup_size(64)
fn main_router(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= fused_meta.point_count) {
        return;
    }

    let pt = fused_points[idx];
    let op_count = fused_meta.octave_count;
    let input_stride = fused_meta.extra_count;
    let node_base = fused_meta.node_offset;
    let input_base = idx * input_stride;
    // value_factor carries the batch origin's absolute block Y for router programs.
    let y_val = fused_meta.value_factor + pt.dy;

    var stack: array<f32, 64>;
    var sp: u32 = 0u;
    var coords: array<f32, 32>;

    for (var pc: u32 = 0u; pc < op_count; pc = pc + 1u) {
        let node = graph_nodes[node_base + pc];
        switch (node.op) {
            case 0u: {
                stack[sp] = bitcast<f32>(node.arg_u32);
                sp = sp + 1u;
            }
            case 1u: {
                stack[sp] = spline_coords[input_base + node.arg_u32];
                sp = sp + 1u;
            }
            case 2u: {
                sp = sp - 1u;
                stack[sp - 1u] = stack[sp - 1u] + stack[sp];
            }
            case 3u: {
                sp = sp - 1u;
                stack[sp - 1u] = stack[sp - 1u] * stack[sp];
            }
            case 4u: {
                sp = sp - 1u;
                stack[sp - 1u] = min(stack[sp - 1u], stack[sp]);
            }
            case 5u: {
                sp = sp - 1u;
                stack[sp - 1u] = max(stack[sp - 1u], stack[sp]);
            }
            case 6u: {
                stack[sp - 1u] = clamp(stack[sp - 1u], bitcast<f32>(node.param0), bitcast<f32>(node.param1));
            }
            case 7u: {
                stack[sp - 1u] = abs(stack[sp - 1u]);
            }
            case 8u: {
                let v = stack[sp - 1u];
                stack[sp - 1u] = v * v;
            }
            case 9u: {
                let v = stack[sp - 1u];
                stack[sp - 1u] = v * v * v;
            }
            case 10u: {
                let v = stack[sp - 1u];
                stack[sp - 1u] = select(v * 0.5, v, v > 0.0);
            }
            case 11u: {
                let v = stack[sp - 1u];
                stack[sp - 1u] = select(v * 0.25, v, v > 0.0);
            }
            case 12u: {
                let c = clamp(stack[sp - 1u], -1.0, 1.0);
                stack[sp - 1u] = c * 0.5 - (c * c * c) / 24.0;
            }
            case 13u: {
                sp = sp - 2u;
                let v_in = stack[sp - 1u];
                let v_yes = stack[sp];
                let v_no = stack[sp + 1u];
                stack[sp - 1u] = select(v_no, v_yes,
                    v_in >= bitcast<f32>(node.param0) && v_in < bitcast<f32>(node.param1));
            }
            case 19u: {
                // BlendedNoise (base_3d_noise), same maths as main_fused_blended.
                var bn: f32 = 0.0;
                for (var p: u32 = 0u; p < 8u; p = p + 1u) {
                    bn = bn + eval_blended_octave(blended_octaves[p], pt);
                }
                let bq = clamp((bn / 10.0 + 1.0) * 0.5, 0.0, 1.0);
                var bl: f32 = 0.0;
                var bm: f32 = 0.0;
                if (bq < 1.0) {
                    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
                        bl = bl + eval_blended_octave(blended_octaves[8u + r], pt);
                    }
                }
                if (bq > 0.0) {
                    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
                        bm = bm + eval_blended_octave(blended_octaves[24u + r], pt);
                    }
                }
                stack[sp] = mix(bl / 512.0, bm / 512.0, bq) / 128.0;
                sp = sp + 1u;
            }
            case 14u: {
                let from_y = bitcast<f32>(node.param0);
                let inv_dy = bitcast<f32>(node.param1);
                stack[sp] = clamp((y_val - from_y) * inv_dy, 0.0, 1.0);
                sp = sp + 1u;
            }
            case 15u: {
                stack[sp - 1u] = bitcast<f32>(node.param0) + stack[sp - 1u] * bitcast<f32>(node.param1);
            }
            case 16u: {
                stack[sp] = router_noise(node.arg_u32, router_noise_rel(node.arg_u32, pt));
                sp = sp + 1u;
            }
            case 17u: {
                sp = sp - 3u;
                let shift = vec3<f32>(stack[sp], stack[sp + 1u], stack[sp + 2u]);
                let rel = router_noise_rel(node.arg_u32, pt) + shift;
                stack[sp] = router_noise(node.arg_u32, rel);
                sp = sp + 1u;
            }
            case 18u: {
                let coord_count = node.param0 >> 16u;
                let spline_nodes_n = node.param0 & 0xFFFFu;
                sp = sp - coord_count;
                for (var c: u32 = 0u; c < coord_count; c = c + 1u) {
                    coords[c] = stack[sp + c];
                }
                stack[sp] = router_spline(
                    fused_meta.spline_node_base + node.arg_u32,
                    spline_nodes_n,
                    fused_meta.spline_table_base + node.param1,
                    &coords
                );
                sp = sp + 1u;
            }
            default: {}
        }
    }

    outputs[idx] = stack[0];
}
