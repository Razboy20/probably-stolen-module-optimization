import { expect, test } from 'bun:test';
import { runOptimizationEngine } from '../src/solver/engine';
import type { MachineConfig } from '../src/solver/objective';
import { prepareSolve } from '../src/solver/setup';
import { buildBenchCase } from './benchCase';

/* A Performance floor of 0 with Quality maximized above Efficiency, on a pool whose only Performance comes from Overclock modules, which cost Efficiency
 * The best boards spend an Overclock's Performance on Refinement modules, which pay in Quality and cost Performance
 */
const floorCase = (floor: number) => {
    const { machines, inv } = buildBenchCase(1, 200, 0, 1);
    const pool = inv.filter(item => !(item.color === 'Red' && item.displayName === 'Performance'));
    const machine: MachineConfig = {
        id: 'm', tier: 3, kind: null,
        targetStats: { Performance: floor, Quality: null, Efficiency: null },
        maximizeStats: { Performance: false, Quality: true, Efficiency: true },
        statPriority: { Performance: 1, Quality: 1, Efficiency: 2 },
    };
    return { machines: [{ machine, initialBoard: machines[0].board }], searchPoolInventory: pool, fullInventory: pool, seed: 1 };
};

test('headroom above a floor is priced only while the floor binds', () => {
    expect(prepareSolve(floorCase(0)).machines[0].params.slack[0]).toBeGreaterThan(0);
    expect(prepareSolve(floorCase(-1000)).machines[0].params.slack[0]).toBe(0);
});

test('the fill buys Performance to spend on Quality modules when the floor binds', async () => {
    let totals = { Performance: 0, Quality: 0, Efficiency: 0 };
    await runOptimizationEngine({ ...floorCase(0), maxIterations: 50_000 }, { running: true }, update => { totals = update.boards[0].totals; });
    expect(totals.Performance).toBeGreaterThanOrEqual(0);
    // Without a price on headroom the search stops at the Quality modules that cost no Performance, Quality 200
    expect(totals.Quality).toBeGreaterThan(250);
});
