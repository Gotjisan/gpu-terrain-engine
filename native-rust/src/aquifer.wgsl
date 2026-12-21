// Aquifer nearest-cell search (Aquifer.NoiseBasedAquifer.computeSubstance, the part that runs for
// every non-solid block). Integer arithmetic only, so the GPU result is exact.
//
// Per block: the aquifer cells around it (x: 2, y: 3, z: 2 cells) ranked by squared distance.
// Each candidate is packed as dist << 20 | rank << 16 | rank, where rank encodes the tie order:
//   mode 0 (vanilla 1.21.1): iteration x, y, z; on equal distance the LATER cell wins
//   mode 1 (C2ME):           iteration y, z, x; same rule (rank counts down)
// The four smallest are kept with C2ME's insertion (a value is only taken when <= the third), which
// gives the exact top three for vanilla and exactly C2ME's four for mode 1.
//
// Bindings (shared layout in lib.rs):
//   2 out    vec2<u32> per block: the four results compacted to 15 bits each (dist << 4 | rank,
//            0x7FFF = none), two per word: x = c1 | c2 << 15, y = c3 | c4 << 15;
//            x = 0xFFFFFFFF: a cell was outside the table (the CPU redoes that block)
//   3 points vec4<i32> per block: x, y, z, 0 - or, with uniform a = 1, no points buffer: block
//            (c + i) of the chunk layout (ChunkLayout order), d = cellW | cellH << 8 | cellCountY << 16,
//            e/f/g = origin x/y/z (i32 bits)
//   4 cells  [0] = gx0, gy0, gz0, mode   [1] = sx, sy, sz, cell count   [2 + i] = x, y, z, 0

struct Uniforms {
    point_count: u32,
    a: u32,
    b: f32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
};

@group(0) @binding(2) var<storage, read_write> aq_out: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> aq_points: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read> aq_cells: array<vec4<i32>>;
@group(0) @binding(5) var<uniform> um: Uniforms;

const BIG: i32 = 2147483647;

// floor(a / 12) without signed division: on this GPU path a signed % gave the wrong answer for
// exact negative multiples (y + 1 = -36 -> -4 instead of -3). Shifting into positive range and
// using unsigned division is exact for every a > -12 * 4096.
fn floor_div12(a: i32) -> i32 {
    return i32(u32(a + 12 * 4096) / 12u) - 4096;
}

var<private> p1: i32;
var<private> p2: i32;
var<private> p3: i32;
var<private> p4: i32;
var<private> bad: bool;

fn insert(v: i32) {
    if (v <= p3) {
        let t1 = max(p1, v);
        p1 = min(p1, v);
        let t2 = max(p2, t1);
        p2 = min(p2, t1);
        let t3 = max(p3, t2);
        p3 = min(p3, t2);
        p4 = min(p4, t3);
    }
}

fn candidate(gx: i32, gy: i32, gz: i32, rank: i32, x: i32, y: i32, z: i32) {
    let h0 = aq_cells[0];
    let h1 = aq_cells[1];
    let ix = gx - h0.x;
    let iy = gy - h0.y;
    let iz = gz - h0.z;
    if (ix < 0 || iy < 0 || iz < 0 || ix >= h1.x || iy >= h1.y || iz >= h1.z) {
        bad = true;
        return;
    }
    let c = aq_cells[2 + (iy * h1.z + iz) * h1.x + ix];
    let dx = c.x - x;
    let dy = c.y - y;
    let dz = c.z - z;
    let d = dx * dx + dy * dy + dz * dz;
    insert((d << 20u) | (rank << 16u) | rank);
}

fn compact(p: i32) -> u32 {
    if (p == BIG) {
        return 0x7FFFu;
    }
    return (u32(p >> 20u) << 4u) | (u32(p >> 16u) & 15u);
}

// 16 per workgroup: run_batch sizes dispatches with 16 for 8-byte outputs.
@compute @workgroup_size(16)
fn aquifer_nearest(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= um.point_count) {
        return;
    }
    var x: i32;
    var y: i32;
    var z: i32;
    if (um.a == 1u) {
        let cw = um.d & 0xFFu;
        let ch = (um.d >> 8u) & 0xFFu;
        let ncy = um.d >> 16u;
        let cxz = 16u / cw;
        var k = i + um.c;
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
        x = bitcast<i32>(um.e) + i32(cx * cw + ix);
        y = bitcast<i32>(um.f) + i32(cy * ch + iy);
        z = bitcast<i32>(um.g) + i32(cz * cw + iz);
    } else {
        let pt = aq_points[i];
        x = pt.x;
        y = pt.y;
        z = pt.z;
    }
    let l = (x - 5) >> 4u;
    let m = floor_div12(y + 1);
    let n = (z - 5) >> 4u;
    p1 = BIG;
    p2 = BIG;
    p3 = BIG;
    p4 = BIG;
    bad = false;
    if (aq_cells[0].w == 1) {
        var counter = 12;
        for (var yo = -1; yo <= 1; yo = yo + 1) {
            for (var zo = 0; zo <= 1; zo = zo + 1) {
                candidate(l, m + yo, n + zo, counter - 1, x, y, z);
                candidate(l + 1, m + yo, n + zo, counter - 2, x, y, z);
                counter = counter - 2;
            }
        }
    } else {
        var k = 0;
        for (var xo = 0; xo <= 1; xo = xo + 1) {
            for (var yo = -1; yo <= 1; yo = yo + 1) {
                for (var zo = 0; zo <= 1; zo = zo + 1) {
                    candidate(l + xo, m + yo, n + zo, 11 - k, x, y, z);
                    k = k + 1;
                }
            }
        }
    }
    if (bad) {
        aq_out[i] = vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu);
    } else {
        aq_out[i] = vec2<u32>(compact(p1) | (compact(p2) << 15u), compact(p3) | (compact(p4) << 15u));
    }
}
