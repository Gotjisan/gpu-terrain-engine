// Which biome entry is nearest, for every 4x4x4 group ("quart") of a few chunks.
//
// An entry is a box in six dimensions plus an offset; its distance to a point is the sum of the
// squared distances to the box in each dimension plus the offset squared (Climate.ParameterPoint).
// The quarts of one column share five of the six values, only the depth changes. One invocation
// does eight quarts of a column: the shared part is summed once per entry, then the depth is added
// for all eight.
//
// Integers only, so the answers are exact on every GPU. Values are within 16 bits (Java checks),
// so one squared distance fits 32 bits; sums stop at the largest u32, which counts as "too far to
// tell". A quart where two different biomes are equally near, or everything is too far, is left
// UNDECIDED and the game decides it.

struct Params {
    quarts: u32,
    entries: u32,
    unused: u32,
    ny: u32,
    columns_at: u32,
    depths_at: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(2) var<storage, read_write> answers: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;
// entries (8 words each: 6 x (min | max << 16), offset squared, biome), columns (5), depths (1)
@group(0) @binding(7) var<storage, read> words: array<u32>;

const FAR: u32 = 0xffffffffu;
const UNDECIDED: u32 = 0xffffffffu;

fn add(a: u32, b: u32) -> u32 {
    let s = a + b;
    return select(s, FAR, s < a);
}

fn squared_gap(box: u32, v: i32) -> u32 {
    let lo = extractBits(bitcast<i32>(box), 0u, 16u);
    let hi = extractBits(bitcast<i32>(box), 16u, 16u);
    let d = u32(max(max(v - hi, lo - v), 0));
    return d * d;
}

fn squared_gaps(box: u32, v: vec4<i32>) -> vec4<u32> {
    let lo = vec4<i32>(extractBits(bitcast<i32>(box), 0u, 16u));
    let hi = vec4<i32>(extractBits(bitcast<i32>(box), 16u, 16u));
    let d = vec4<u32>(max(max(v - hi, lo - v), vec4<i32>(0)));
    return d * d;
}

struct Nearest {
    distance: vec4<u32>,
    biome: vec4<u32>,
    tie: vec4<bool>,
}

fn take(n: Nearest, shared_part: u32, gaps: vec4<u32>, biome: u32) -> Nearest {
    let sum = gaps + shared_part;
    let d = select(sum, vec4<u32>(FAR), sum < gaps);
    let nearer = d < n.distance;
    let same = (d == n.distance) & (n.biome != vec4<u32>(biome));
    return Nearest(
        min(d, n.distance),
        select(n.biome, vec4<u32>(biome), nearer),
        select(n.tie | same, vec4<bool>(false), nearer),
    );
}

@compute @workgroup_size(64)
fn main_biomes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blocks = (params.ny + 7u) / 8u;
    let column = gid.x / blocks;
    if (column * params.ny >= params.quarts) { return; }
    let first = (gid.x % blocks) * 8u;
    let count = min(8u, params.ny - first);

    let c = params.columns_at + column * 5u;
    let v0 = bitcast<i32>(words[c]);
    let v1 = bitcast<i32>(words[c + 1u]);
    let v2 = bitcast<i32>(words[c + 2u]);
    let v3 = bitcast<i32>(words[c + 3u]);
    let v4 = bitcast<i32>(words[c + 4u]);
    var depth: array<i32, 8>;
    for (var k = 0u; k < 8u; k++) {
        // past the top: repeat the last one (not written below)
        depth[k] = bitcast<i32>(words[params.depths_at + column * params.ny + first + min(k, count - 1u)]);
    }
    let depth_a = vec4<i32>(depth[0], depth[1], depth[2], depth[3]);
    let depth_b = vec4<i32>(depth[4], depth[5], depth[6], depth[7]);

    var a = Nearest(vec4<u32>(FAR), vec4<u32>(UNDECIDED), vec4<bool>(false));
    var b = a;
    var worst = FAR;
    for (var e = 0u; e < params.entries; e++) {
        let w = e * 8u;
        var s = add(words[w + 6u], squared_gap(words[w], v0));
        s = add(s, squared_gap(words[w + 1u], v1));
        s = add(s, squared_gap(words[w + 2u], v2));
        s = add(s, squared_gap(words[w + 3u], v3));
        s = add(s, squared_gap(words[w + 4u], v4));
        if (s > worst) { continue; }
        let box = words[w + 5u];
        let biome = words[w + 7u];
        a = take(a, s, squared_gaps(box, depth_a), biome);
        b = take(b, s, squared_gaps(box, depth_b), biome);
        let m = max(a.distance, b.distance);
        worst = max(max(m.x, m.y), max(m.z, m.w));
    }

    let result_a = select(a.biome, vec4<u32>(UNDECIDED), a.tie | (a.distance == vec4<u32>(FAR)));
    let result_b = select(b.biome, vec4<u32>(UNDECIDED), b.tie | (b.distance == vec4<u32>(FAR)));
    var result = array<u32, 8>(result_a.x, result_a.y, result_a.z, result_a.w,
                               result_b.x, result_b.y, result_b.z, result_b.w);
    let at = column * params.ny + first;
    for (var k = 0u; k < count; k++) {
        answers[at + k] = result[k];
    }
}
