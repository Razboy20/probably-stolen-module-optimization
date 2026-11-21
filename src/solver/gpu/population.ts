import tgpu, { type TgpuRoot } from 'typegpu';
import type { SolverHandle, UpdateHandler } from '../handle';
import { toIndexBoard } from '../indexBoard';
import { compareTiers, TIER_VECTOR_LENGTH } from '../objective';
import { buildUpdate, type SolveUpdate } from '../report';
import { randomSeed } from '../rng';
import { prepareSolve, type SolveRequest } from '../setup';
import { createSearchKernel, type SearchKernel } from './kernel';
import { DEFAULT_THREADS, NO_RECORD, WORKGROUP_SIZE } from './layout';
import { fitsGpu } from './upload';

// Dispatches are sized to take about this long, so the page stays responsive while the GPU is kept busy
const TARGET_DISPATCH_MS = 30;
const MAX_ITERS_PER_DISPATCH = 512;
const SLOW_DISPATCH_MS = 250;
// Firefox settles every queue promise on a polling tick, about 100 ms however little was submitted
// Each batch queues enough dispatches that the GPU is still working on it when the wait for the one before ends
const LATENCY_SAMPLES = 3;
const LATENCY_COVER = 2;
// Every so many dispatches the threads in the worst quarter by record adopt the champion
const MIGRATE_EVERY = 16;
const MIGRATE_FRACTION = 4;

/* The device or the kernel on it cannot work here, which a retry would only run into again
 * Anything else (a solve too large for the tables, a failing update handler, a lost device) says nothing about the next solve
 */
export class GpuUnusableError extends Error {}

const unusable = async <T>(what: string, work: () => T | Promise<T>) => {
    try {
        return await work();
    } catch (error) {
        throw new GpuUnusableError(`${what}: ${error instanceof Error ? error.message : String(error)}`, { cause: error });
    }
};

// A lost device is dropped, so the next solve starts on a fresh one instead of failing against the dead one
let rootPromise: Promise<TgpuRoot> | null = null;
const acquireRoot = () => {
    rootPromise ??= unusable('WebGPU unavailable', () => tgpu.init()).then(root => {
        void root.device.lost.then(() => { rootPromise = null; });
        return root;
    }, error => {
        rootPromise = null;
        throw error;
    });
    return rootPromise;
};

const tuneIters = (iters: number, dt: number) => {
    if (dt > SLOW_DISPATCH_MS) return Math.max(1, iters >> 2);
    const factor = Math.min(2, Math.max(0.5, TARGET_DISPATCH_MS / Math.max(dt, 0.1)));
    return Math.min(MAX_ITERS_PER_DISPATCH, Math.max(1, Math.round(iters * factor)));
};

// The thread whose record beats every other, or -1 when none has one
const bestThread = (scores: number[], threads: number, tierLength: number) => {
    let best = -1;
    for (let t = 0; t < threads; t++) {
        const at = t * TIER_VECTOR_LENGTH;
        if (scores[at] === NO_RECORD) continue;
        if (best === -1 || tiersBeat(scores, at, best * TIER_VECTOR_LENGTH, tierLength)) best = t;
    }
    return best;
};

const tiersBeat = (scores: number[], a: number, b: number, tierLength: number) => {
    for (let i = 0; i < tierLength; i++) {
        if (scores[a + i] !== scores[b + i]) return scores[a + i] > scores[b + i];
    }
    return false;
};

// A thread with no record, or failing that the one whose record every other beats
const worstThread = (scores: number[], threads: number, tierLength: number) => {
    let worst = 0;
    for (let t = 0; t < threads; t++) {
        const at = t * TIER_VECTOR_LENGTH;
        if (scores[at] === NO_RECORD) return t;
        if (tiersBeat(scores, worst * TIER_VECTOR_LENGTH, at, tierLength)) worst = t;
    }
    return worst;
};

// The record tiers a thread must be below to be in the worst MIGRATE_FRACTION-th of the threads that have a record
const migrationThreshold = (scores: number[], threads: number, tierLength: number) => {
    const ranked: number[] = [];
    for (let t = 0; t < threads; t++) if (scores[t * TIER_VECTOR_LENGTH] !== NO_RECORD) ranked.push(t);
    ranked.sort((a, b) => tiersBeat(scores, a * TIER_VECTOR_LENGTH, b * TIER_VECTOR_LENGTH, tierLength) ? 1 : tiersBeat(scores, b * TIER_VECTOR_LENGTH, a * TIER_VECTOR_LENGTH, tierLength) ? -1 : 0);
    const at = ranked[Math.trunc(ranked.length / MIGRATE_FRACTION)] * TIER_VECTOR_LENGTH;
    return scores.slice(at, at + TIER_VECTOR_LENGTH);
};

// The least time a read takes with nothing queued ahead of it
const measureLatency = async (read: () => Promise<unknown>) => {
    let least = Infinity;
    for (let i = 0; i < LATENCY_SAMPLES; i++) {
        const t0 = performance.now();
        await read();
        least = Math.min(least, performance.now() - t0);
    }
    return least;
};

const validated = async <T>(device: GPUDevice, work: () => Promise<T>) => {
    device.pushErrorScope('validation');
    const result = await work();
    const error = await device.popErrorScope();
    if (error) throw new GpuUnusableError(`WebGPU validation failed: ${error.message}`);
    return result;
};

/* Thousands of independent trajectories of the same solve, one per GPU thread
 * The host only ever reads the per-thread scores; a record board is copied out by a second tiny pass when one of them beats the best so far
 */
export const runGpuPopulation = (request: SolveRequest, onUpdate: UpdateHandler, threads = DEFAULT_THREADS): SolverHandle => {
    let running = true;
    let offered: SolveUpdate | null = null;
    const maxIterations = request.maxIterations ?? Infinity;

    const solve = async () => {
        const root = await acquireRoot();
        const setup = prepareSolve(request);
        if (!fitsGpu(setup)) throw new Error(`Solve does not fit the GPU tables: ${setup.machines.length} machines, ${setup.tables.count} modules`);
        const seed = request.seed ?? randomSeed();
        const { kernel, search, extract, migrate } = await unusable('GPU kernel failed to build', () => {
            const kernel: SearchKernel = createSearchKernel(root, setup, seed, threads);
            return {
                kernel,
                search: root.createComputePipeline({ compute: kernel.searchStep }),
                extract: root.createComputePipeline({ compute: kernel.extractChampion }),
                migrate: root.createComputePipeline({ compute: kernel.migrate })
            };
        });
        const params = { ...kernel.tables.params, threadCount: threads, itersPerDispatch: 1 };
        const workgroups = Math.ceil(threads / WORKGROUP_SIZE);

        const latency = await measureLatency(() => kernel.scores.read());
        const dispatchesPerStep = Math.max(1, Math.ceil(latency * LATENCY_COVER / TARGET_DISPATCH_MS));

        let iterations = 0;
        const queueSearch = () => {
            kernel.params.write(params);
            for (let i = 0; i < dispatchesPerStep; i++) search.dispatchWorkgroups(workgroups);
            iterations += threads * params.itersPerDispatch * dispatchesPerStep;
        };

        let lost = false;
        root.device.lost.then(() => { lost = true; });
        const readScores = async () => {
            const scores = await kernel.scores.read();
            if (lost) throw new Error('GPU device lost');
            return scores;
        };

        // The champion's board and the scores are copied after the same work, so the tiers reported are the board's own
        const readChampion = async (thread: number) => {
            kernel.params.write(params);
            extract.dispatchWorkgroups(Math.ceil(kernel.setCells / WORKGROUP_SIZE));
            const [board, scores] = await Promise.all([kernel.champion.read(), readScores()]);
            const at = thread * TIER_VECTOR_LENGTH;
            return { board: Int32Array.from(board), tiers: Int32Array.from(scores.slice(at, at + TIER_VECTOR_LENGTH)) };
        };

        let bestTiers: Int32Array | null = null;

        // An offered record that beats the leader's is written over the worst thread, as its record and the board it climbs from
        // That thread is the champion from then on, so a migration right away hands the record to the worst quarter as well
        const plantOffered = (scores: number[], leaderTiers: Int32Array) => {
            const record = offered;
            offered = null;
            if (record === null) return -1;
            const tiers = new Int32Array(TIER_VECTOR_LENGTH);
            tiers.set(record.tiers);
            if (compareTiers(tiers, leaderTiers, setup.tierLength) <= 0) return -1;
            bestTiers = tiers;

            const thread = worstThread(scores, threads, setup.tierLength);
            const set = record.boards.flatMap(({ board }) => Array.from(toIndexBoard(board, setup.tables.indexOf)));
            kernel.state.patch({
                [thread]: { cur: set, best: set, bestTiers: Array.from(tiers), hasRecord: 1, hasEpoch: 0, stagnation: 0, stagnations: 0, curPieces: { 0: -1 } }
            });
            return thread;
        };

        await validated(root.device, async () => { queueSearch(); await readScores(); });

        // The next batch is queued behind each scores copy, so the GPU works through the wait for it
        // Those scores are one batch stale by the time they are acted on, which the migration and the planting tolerate
        let dispatches = 0;
        while (running && iterations < maxIterations) {
            const t0 = performance.now();
            const reading = readScores();
            queueSearch();
            const scores = await reading;
            params.itersPerDispatch = tuneIters(params.itersPerDispatch, (performance.now() - t0) / dispatchesPerStep);

            const leader = bestThread(scores, threads, setup.tierLength);
            if (leader === -1) continue;
            const leaderTiers = Int32Array.from(scores.slice(leader * TIER_VECTOR_LENGTH, (leader + 1) * TIER_VECTOR_LENGTH));
            const planted = plantOffered(scores, leaderTiers);
            params.championIdx = planted === -1 ? leader : planted;

            if (planted !== -1 || ++dispatches % MIGRATE_EVERY === 0) {
                const [b0, b1, b2, b3] = migrationThreshold(scores, threads, setup.tierLength);
                Object.assign(params, { migrateBelow0: b0, migrateBelow1: b1, migrateBelow2: b2, migrateBelow3: b3 });
                kernel.params.write(params);
                migrate.dispatchWorkgroups(workgroups);
            }
            if (planted !== -1) continue;

            if (bestTiers !== null && compareTiers(leaderTiers, bestTiers, setup.tierLength) <= 0) continue;

            const champion = await readChampion(leader);
            bestTiers = champion.tiers;
            onUpdate(buildUpdate(request, setup, champion.board, champion.tiers));
        }
        return { iterations };
    };

    return { stop: () => { running = false; }, adopt: update => { offered = update; }, done: solve() };
};
