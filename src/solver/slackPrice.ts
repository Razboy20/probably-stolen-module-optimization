import type { ScoringParams } from './scoring';
import type { PoolTables } from './tables';

const BISECTION_STEPS = 40;

/* A point above a met minimum earns the machine nothing, but it is what lets the board carry modules that pay in other stats at that stat's expense
 * Scored at nothing, the fill never places a module whose only contribution is that headroom, and so it never gets to place the modules that would spend it
 *
 * Each stat held to a minimum and not maximized gets a price per point of headroom: the minimum's shadow price on a relaxed board,
 * where modules may be taken in part, only the open cells limit them, and nodes add nothing
 * At that price the best relaxed board just meets the minimum, so it is zero when the board meets the minimum anyway
 * Headroom is only worth that price up to the most one module could spend of it; past that, the next module that spends it is already paid for
 */
export const priceSlack = (tables: PoolTables, items: Int32Array, params: ScoringParams, cells: number) => {
    for (let s = 0; s < 3; s++) {
        if (params.hasTarget[s] === 0 || params.maximize[s] !== 0 || params.w[s] === 0) continue;
        const { price, reach } = shadowPrice(tables, items, params, s, cells);
        params.slack[s] = price > 0 ? Math.max(1, Math.round(price)) : 0;
        params.slackReach[s] = reach;
    }
};

const shadowPrice = (tables: PoolTables, items: Int32Array, params: ScoringParams, stat: number, cells: number) => {
    const statOf = [tables.p, tables.q, tables.e];
    const candidates = Array.from(items, item => {
        let value = 0;
        for (let s = 0; s < 3; s++) if (params.maximize[s] !== 0) value += params.w[s] * statOf[s][item];
        return { value, amount: statOf[stat][item], size: tables.size[item] };
    }).filter(c => c.size > 0);

    let reach = 0;
    for (const c of candidates) if (c.value > 0 && c.amount < 0) reach = Math.max(reach, -c.amount);
    const target = params.target[stat];
    if (reach === 0 || relaxedTotal(candidates, cells, 0) >= target) return { price: 0, reach: 0 };

    let low = 0;
    let high = 1 + Math.max(...candidates.map(c => Math.abs(c.value)));
    if (relaxedTotal(candidates, cells, high) < target) return { price: high, reach };
    for (let step = 0; step < BISECTION_STEPS; step++) {
        const mid = (low + high) / 2;
        if (relaxedTotal(candidates, cells, mid) >= target) high = mid;
        else low = mid;
    }
    return { price: high, reach };
};

// The stat the best relaxed board reaches when each point of it is worth `price`: the best value per cell first, the last module taken in part
const relaxedTotal = (candidates: { value: number; amount: number; size: number }[], cells: number, price: number) => {
    const worth = (c: { value: number; amount: number; size: number }) => (c.value + price * c.amount) / c.size;
    const taken = candidates.filter(c => worth(c) > 0).sort((a, b) => worth(b) - worth(a));
    let room = cells;
    let total = 0;
    for (const c of taken) {
        if (room <= 0) break;
        const share = Math.min(1, room / c.size);
        total += share * c.amount;
        room -= share * c.size;
    }
    return total;
};
