#include <math.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Exact C port of dofus-network/combat/encounter/grid_arenas.py
 * _distance_matrix and _los_matrix.
 *
 * Keeps identical float64 operation order to match battle_solver's numba
 * getLine + CellMap.has_los bit-for-bit.
 */

void distance_matrix(
    int32_t nb_cells,
    const uint8_t *walkable,
    const int32_t *neigh,   /* [nb_cells * 4], -1 padded */
    int16_t *out            /* [nb_cells * nb_cells], pre-initialized to 999 */
) {
    int32_t queue[1024];
    uint8_t visited[1024];

    for (int32_t s = 0; s < nb_cells; ++s) {
        int16_t *row = out + (size_t)s * nb_cells;
        for (int32_t j = 0; j < nb_cells; ++j) {
            row[j] = 999;
        }
        row[s] = 0;
        if (!walkable[s]) {
            continue;
        }
        for (int32_t j = 0; j < nb_cells; ++j) {
            visited[j] = 0;
        }
        int32_t head = 0, tail = 0;
        queue[tail++] = s;
        visited[s] = 1;
        while (head < tail) {
            int32_t u = queue[head++];
            int16_t d = (int16_t)(row[u] + 1);
            const int32_t *nb = neigh + (size_t)u * 4;
            for (int k = 0; k < 4; ++k) {
                int32_t v = nb[k];
                if (v >= 0 && v < nb_cells && walkable[v] && !visited[v]) {
                    visited[v] = 1;
                    row[v] = d;
                    queue[tail++] = v;
                }
            }
        }
    }
}

static inline int32_t lookup_cell(
    int64_t px, int64_t py,
    int64_t min_x, int64_t min_y,
    int64_t point_w, int64_t point_h,
    const int32_t *point_lookup
) {
    int64_t ix = px - min_x;
    int64_t iy = py - min_y;
    if (ix < 0 || ix >= point_w || iy < 0 || iy >= point_h) {
        return -1;
    }
    return point_lookup[(size_t)ix * point_h + iy];
}

static inline int is_blocked(
    int64_t px, int64_t py,
    int32_t nb_cells,
    int64_t min_x, int64_t min_y,
    int64_t point_w, int64_t point_h,
    const int32_t *point_lookup,
    const uint8_t *sees
) {
    int32_t cell = lookup_cell(px, py, min_x, min_y, point_w, point_h, point_lookup);
    return (cell < 0 || cell >= nb_cells || !sees[cell]);
}

void los_matrix(
    int32_t nb_cells,
    const int32_t *points,       /* [nb_cells * 2] int32 */
    int64_t min_x, int64_t min_y,
    int64_t point_w, int64_t point_h,
    const int32_t *point_lookup, /* [point_w * point_h] int32 */
    const uint8_t *sees,         /* [nb_cells] uint8 (bool) */
    uint8_t *out                 /* [nb_cells * nb_cells] uint8 (bool) */
) {
    for (int32_t a = 0; a < nb_cells; ++a) {
        double sx = (double)points[a * 2] + 0.5;
        double sy = (double)points[a * 2 + 1] + 0.5;
        uint8_t *row = out + (size_t)a * nb_cells;

        for (int32_t b = 0; b < nb_cells; ++b) {
            if (a == b) {
                row[b] = 1;
                continue;
            }
            double cx = (double)points[b * 2] + 0.5;
            double cy = (double)points[b * 2 + 1] + 0.5;
            double dx_total = cx - sx;
            double dy_total = cy - sy;
            double adx = fabs(dx_total);
            double ady = fabs(dy_total);

            if (adx == ady) {
                double stepx = (cx > sx) ? 1.0 : -1.0;
                double stepy = (cy > sy) ? 1.0 : -1.0;
                int32_t steps = (int32_t)adx;
                double ox = sx, oy = sy;
                uint8_t vis = 1;
                for (int32_t k = 0; k < steps; ++k) {
                    int64_t px = (int64_t)floor(ox + stepx);
                    int64_t py = (int64_t)floor(oy + stepy);
                    if (is_blocked(px, py, nb_cells, min_x, min_y, point_w, point_h, point_lookup, sees)) {
                        vis = 0;
                        break;
                    }
                    ox += stepx;
                    oy += stepy;
                }
                row[b] = vis;
                continue;
            }

            int along_x = (adx > ady);
            double pos_x = sx, pos_y = sy;
            int32_t steps = (int32_t)(along_x ? fabs(cx - pos_x) : fabs(cy - pos_y));
            double step_x, step_y;
            if (along_x) {
                step_x = (cx >= pos_x) ? 1.0 : -1.0;
                step_y = (cy > pos_y) ? (fabs(cy - pos_y) / (double)steps)
                                      : (-fabs(cy - pos_y) / (double)steps);
            } else {
                step_y = (cy >= pos_y) ? 1.0 : -1.0;
                step_x = (cx > pos_x) ? (fabs(cx - pos_x) / (double)steps)
                                      : (-fabs(cx - pos_x) / (double)steps);
            }

            uint8_t vis = 1;
            for (int32_t k = 0; k < steps; ++k) {
                double pos_across = along_x ? pos_y : pos_x;
                double step_across = along_x ? step_y : step_x;
                double low = floor(1e4 * pos_across + 5e3 * step_across + 0.5) / 1e4;
                double high = floor(1e4 * pos_across + 1.5e4 * step_across + 0.5) / 1e4;
                int64_t crossed = (int64_t)floor(pos_across + step_across);
                int64_t crossed_up = (int64_t)ceil(pos_across + step_across);
                int64_t f_low = (int64_t)floor(low);
                int64_t f_high = (int64_t)floor(high);
                int64_t c_low = (int64_t)ceil(low);
                int64_t c_high = (int64_t)ceil(high);

                int64_t cell1, cell2 = 0;
                int count2 = 0;
                if (f_low == f_high) {
                    cell1 = crossed;
                    if (low == (double)cell1 && high < (double)cell1) {
                        cell1 = crossed_up;
                    }
                    if (high == (double)cell1 && low < (double)cell1) {
                        cell1 = crossed_up;
                    }
                } else if (c_low == c_high) {
                    cell1 = crossed_up;
                    if (low == (double)cell1 && high < (double)cell1) {
                        cell1 = crossed;
                    }
                    if (high == (double)cell1 && low < (double)cell1) {
                        cell1 = crossed;
                    }
                } else {
                    cell1 = f_low;
                    cell2 = f_high;
                    count2 = 1;
                }

                int64_t x_next = (int64_t)floor(pos_x + step_x);
                int64_t y_next = (int64_t)floor(pos_y + step_y);
                int64_t p1x = along_x ? x_next : cell1;
                int64_t p1y = along_x ? cell1 : y_next;
                if (is_blocked(p1x, p1y, nb_cells, min_x, min_y, point_w, point_h, point_lookup, sees)) {
                    vis = 0;
                    break;
                }
                if (count2) {
                    int64_t p2x = along_x ? x_next : cell2;
                    int64_t p2y = along_x ? cell2 : y_next;
                    if (is_blocked(p2x, p2y, nb_cells, min_x, min_y, point_w, point_h, point_lookup, sees)) {
                        vis = 0;
                        break;
                    }
                }
                pos_x += step_x;
                pos_y += step_y;
            }
            row[b] = vis;
        }
    }
}
