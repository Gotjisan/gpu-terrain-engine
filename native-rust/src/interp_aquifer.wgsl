struct ChunkUniforms {
    chunk_x: i32,
    chunk_z: i32,
    min_y: i32,
    height: i32,
    cell_width: u32,
    cell_height: u32,
    sea_level: i32,
    disable_aquifers: u32,
};

struct NearestCellResult {
    cell1_packed: u32,
    cell2_packed: u32,
    dist1_sq: i32,
    dist2_sq: i32,
};

@group(0) @binding(0) var<uniform> cfg: ChunkUniforms;
@group(0) @binding(1) var<storage, read> corner_densities: array<f32>;
@group(0) @binding(2) var<storage, read> detail_densities: array<f32>;
@group(0) @binding(3) var<storage, read_write> final_densities: array<f32>;

@group(0) @binding(4) var<storage, read> nearest_cells: array<NearestCellResult>;
@group(0) @binding(5) var<storage, read> aquifer_fluid_levels: array<i32>;
@group(0) @binding(6) var<storage, read> aquifer_fluid_types: array<u32>;
@group(0) @binding(7) var<storage, read> barrier_noise: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_block_states: array<u32>;

// แคชจุดมุม Cell ใน On-Chip Shared Memory สำหรับ 16 x 32 x 16 บล็อก (สูงสุด 5 * 9 * 5 = 225 จุด)
var<workgroup> shared_corners: array<f32, 225>;

fn global_corner_index(cx: u32, cy: u32, cz: u32, cells_x: u32, cells_y: u32) -> u32 {
    return (cx * (cells_y + 1u) + cy) * (cells_x + 1u) + cz;
}

fn shared_corner_index(scx: u32, scy: u32, scz: u32) -> u32 {
    return (scy * 5u + scz) * 5u + scx;
}

// Dispatch: (1, ceil(height / 32), 1)
@compute @workgroup_size(4, 32, 4)
fn trilinear_interp_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let cells_x = 16u / cfg.cell_width;
    let cells_y = u32(cfg.height) / cfg.cell_height;
    let sub_cells_y = 32u / cfg.cell_height;
    let total_sub_corners = 25u * (sub_cells_y + 1u);

    let flat_tid = (lid.y * 4u + lid.z) * 4u + lid.x;
    if (flat_tid < total_sub_corners) {
        let scx = flat_tid % 5u;
        let tmp = flat_tid / 5u;
        let scz = tmp % 5u;
        let scy = tmp / 5u;
        let global_cy = wid.y * sub_cells_y + scy;
        if (global_cy <= cells_y) {
            shared_corners[flat_tid] = corner_densities[global_corner_index(scx, global_cy, scz, cells_x, cells_y)];
        } else {
            shared_corners[flat_tid] = 0.0;
        }
    }

    workgroupBarrier();

    let wy = wid.y * 32u + lid.y;
    if (wy >= u32(cfg.height)) {
        return;
    }

    let local_y_in_slice = lid.y;
    let local_cy = local_y_in_slice / cfg.cell_height;
    let ty = f32(wy % cfg.cell_height) / f32(cfg.cell_height);

    for (var step_z = 0u; step_z < 4u; step_z = step_z + 1u) {
        let wz = step_z * 4u + lid.z;
        let cz = wz / cfg.cell_width;
        let tz = f32(wz % cfg.cell_width) / f32(cfg.cell_width);

        for (var step_x = 0u; step_x < 4u; step_x = step_x + 1u) {
            let wx = step_x * 4u + lid.x;
            let cx = wx / cfg.cell_width;
            let tx = f32(wx % cfg.cell_width) / f32(cfg.cell_width);

            let c000 = shared_corners[shared_corner_index(cx,      local_cy,      cz)];
            let c100 = shared_corners[shared_corner_index(cx + 1u, local_cy,      cz)];
            let c010 = shared_corners[shared_corner_index(cx,      local_cy + 1u, cz)];
            let c110 = shared_corners[shared_corner_index(cx + 1u, local_cy + 1u, cz)];
            let c001 = shared_corners[shared_corner_index(cx,      local_cy,      cz + 1u)];
            let c101 = shared_corners[shared_corner_index(cx + 1u, local_cy,      cz + 1u)];
            let c011 = shared_corners[shared_corner_index(cx,      local_cy + 1u, cz + 1u)];
            let c111 = shared_corners[shared_corner_index(cx + 1u, local_cy + 1u, cz + 1u)];

            let y00 = mix(c000, c010, ty);
            let y10 = mix(c100, c110, ty);
            let y01 = mix(c001, c011, ty);
            let y11 = mix(c101, c111, ty);

            let x0 = mix(y00, y10, tx);
            let x1 = mix(y01, y11, tx);
            let interp_val = mix(x0, x1, tz);

            let block_idx = (wy * 16u + wz) * 16u + wx;
            final_densities[block_idx] = interp_val + detail_densities[block_idx];
        }
    }
}

fn aquifer_similarity(dist1_sq: i32, dist2_sq: i32) -> f32 {
    return 1.0 - f32(abs(dist2_sq - dist1_sq)) / 25.0;
}

// Dispatch: (4, ceil(height / 16), 4)
@compute @workgroup_size(4, 16, 4)
fn aquifer_substance_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wx = gid.x;
    let wy = gid.y;
    let wz = gid.z;

    if (wx >= 16u || wy >= u32(cfg.height) || wz >= 16u) {
        return;
    }

    let block_idx = (wy * 16u + wz) * 16u + wx;
    let density = final_densities[block_idx];

    if (density > 0.0) {
        out_block_states[block_idx] = 1u;
        return;
    }

    let world_y = cfg.min_y + i32(wy);

    if (cfg.disable_aquifers != 0u) {
        if (world_y < cfg.sea_level) {
            out_block_states[block_idx] = 2u;
        } else {
            out_block_states[block_idx] = 0u;
        }
        return;
    }

    let cell = nearest_cells[block_idx];
    let level1 = aquifer_fluid_levels[cell.cell1_packed];
    let type1  = aquifer_fluid_types[cell.cell1_packed];

    if (world_y >= level1) {
        out_block_states[block_idx] = 0u;
        return;
    }

    let level2 = aquifer_fluid_levels[cell.cell2_packed];
    let type2  = aquifer_fluid_types[cell.cell2_packed];

    let sim = aquifer_similarity(cell.dist1_sq, cell.dist2_sq);
    if (sim > 0.0) {
        let level_diff = abs(level1 - level2);
        let type_differs = select(0.0, 0.5, type1 != type2);
        let pressure = f32(level_diff) * 0.125 + type_differs;
        let noise_val = barrier_noise[block_idx];

        if (noise_val + pressure < sim * 1.4) {
            out_block_states[block_idx] = 1u;
            return;
        }
    }

    out_block_states[block_idx] = type1;
}