import { type BoardTotals, boardTotals } from './boardTotals';
import { DRAW_TOURNAMENT, MAX_DRAWS } from './draw';
import { evalPlacement, type PlaceScore } from './evalPlacement';
import {
    BOARD_CELLS, cellMaskHi, cellMaskLo, MAX_PIECE_CELLS, ORIENT_CELL_COUNT, ORIENT_OFFSETS, ORIENT_START, PLACE_CELL_COUNT, PLACE_CELLS, PLACE_MASK_HI,
    PLACE_MASK_LO, PLACE_META, PLACE_VALID, placeEntry, SCAN_STRIDES, SHAPE_COUNT, shapeFitsFree
} from './geometry';
import { EMPTY, toIndexBoard } from './indexBoard';
import { addMachineTiers, compareTiers, objectiveTiers, TIER_VECTOR_LENGTH } from './objective';
import { MAX_PIECES_PER_BOARD } from './pool';
import { buildUpdate, type SolveUpdate } from './report';
import { randomSeed, type Rng, rngBelow, rngCoinFlip, seedRng } from './rng';
import { boardOfSet, prepareSolve, type SolveRequest } from './setup';
import { FLAG_FIXED, FLAG_STUCK } from './tables';
import { createFramePacer } from './yielder';

// How many perturbations in a row the search rides out without a new record before it goes back to the record board
export const RESTART_AFTER_STAGNATIONS = 8;
/* Every so many restarts the search puts one board back to its initial state instead, so it does not spend all its time around one record
 * In a set that also hands the board's modules back to the pool for the other boards to pick up, which is a redistribution no single move makes
 */
export const FRESH_START_EVERY = 4;

export const STAGNATION_LIMIT = 150;

/* One iteration in so many offers a module off another board of the set to the draw, chosen uniformly among the ones this board could use
 * If the draw picks it and the fill places it, it is lifted from its owner, so the step is judged on what this board gains against what that board loses
 * Rebuilding one board at a time never moves a module otherwise: the owner would have to drop it and this board pick it up in the same accepted step
 * Offering every foreign module at once let the best-ranked ones win almost every steal iteration, and those swaps were nearly always rejected
 */
export const STEAL_ONE_IN = 4;

// How many choices the repack of lifted fixed pieces may try before it gives up and puts them back where they were
// Every open cell is one decision, so a search that finds a layout at all finds it well inside this
export const REPACK_STEP_LIMIT = 1024;
// Where a repack decision tries leaving its cell empty: not at all, after every placement, or before them
export const SKIP_NONE = 0;
export const SKIP_LAST = 1;
export const SKIP_FIRST = 2;

// Unbiased Fisher-Yates over the first `count` entries
// `sort(() => Math.random() - 0.5)` is not a shuffle: it leaves the ordering strongly correlated with the input, which narrows the range of layouts the solver actually explores
const shuffleInPlace = (rng: Rng, arr: Int32Array, count: number) => {
    for (let i = count - 1; i > 0; i--) {
        const j = rngBelow(rng, i + 1);
        const tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
};

const bitIsSet = (bits: Uint32Array, i: number) => (bits[i >>> 5] & (1 << (i & 31))) !== 0;
const setBit = (bits: Uint32Array, i: number) => { bits[i >>> 5] |= 1 << (i & 31); };
const clearBit = (bits: Uint32Array, i: number) => { bits[i >>> 5] &= ~(1 << (i & 31)); };

const copyTotals = (from: BoardTotals, to: BoardTotals) => {
    to.p = from.p; to.q = from.q; to.e = from.e; to.pieces = from.pieces;
};

export interface SolveControl {
    running: boolean;
    // A record found outside the search, the arranger's for one, which the search takes as its own if it is the better of the two
    offered?: SolveUpdate | null;
}

export type { SolveRequest } from './setup';
export type { SolveUpdate } from './report';

export const runOptimizationEngine = async (
    request: SolveRequest,
    control: SolveControl,
    onUpdate: (update: SolveUpdate) => void
): Promise<{ iterations: number }> => {
    const maxIterations = request.maxIterations ?? Infinity;
    const rng = seedRng(request.seed ?? randomSeed(), request.thread ?? 0);

    const setup = prepareSolve(request);
    const { tables, tierLength, densityIndex, initialSet, machines } = setup;
    const machineCount = machines.length;
    // An iteration rebuilds one board, so a set gets as many tries per board before the big ruin as one board alone would
    const stagnationLimit = STAGNATION_LIMIT * machineCount;

    /* Each iteration rebuilds one board of the set, so what the fill reads about its machine is rebound when the board is picked
     * A set of one machine never picks and never touches the random stream for it
     */
    let { draw, plan, params, targeted, drawRanks, needsTotals, openCellCount } = machines[0];
    let { drawList, shapeStart, drawable } = draw;
    const bindMachine = (k: number) => {
        ({ draw, plan, params, targeted, drawRanks, needsTotals, openCellCount } = machines[k]);
        ({ drawList, shapeStart, drawable } = draw);
    };

    // The boards of the set laid end to end, worked on through one view per board
    const currentSet = new Int32Array(initialSet);
    // Reused across iterations so the search does not allocate a fresh board per attempt
    const testSet = new Int32Array(initialSet);
    // The best set ever seen, which is what gets reported
    // Once the search can restart, the set it is working on is no longer guaranteed to be the best one found,
    // so the record is kept separately. A restart must never be able to lose a result that has already been shown
    const bestSet = new Int32Array(initialSet);
    const currentViews = machines.map((_, k) => boardOfSet(currentSet, k));
    const testViews = machines.map((_, k) => boardOfSet(testSet, k));
    let testBoard = testViews[0];

    // The accepted totals and tier vector of every board, so only the rebuilt board is rescored per iteration
    const currentTotals = machines.map((): BoardTotals => ({ p: 0, q: 0, e: 0, pieces: 0 }));
    const boardTiers = machines.map(() => new Int32Array(TIER_VECTOR_LENGTH));
    const fillTotals: BoardTotals = { p: 0, q: 0, e: 0, pieces: 0 };
    const fillTiers = new Int32Array(TIER_VECTOR_LENGTH);
    const rescoreCurrent = () => {
        for (let k = 0; k < machineCount; k++) {
            boardTotals(tables, currentViews[k], currentTotals[k]);
            objectiveTiers(currentTotals[k], machines[k].plan, machines[k].params, boardTiers[k]);
        }
    };
    rescoreCurrent();

    // The board a steal took a module from this iteration, rescored alongside the rebuilt board
    let robbed = -1;
    const robbedTotals: BoardTotals = { p: 0, q: 0, e: 0, pieces: 0 };
    const robbedTiers = new Int32Array(TIER_VECTOR_LENGTH);

    // The set's objective is the sum of its boards' tier vectors
    const combineTiers = (rebuilt: number, out: Int32Array) => {
        out.fill(0);
        for (let k = 0; k < machineCount; k++) {
            const tiers = k === rebuilt ? fillTiers : k === robbed ? robbedTiers : boardTiers[k];
            addMachineTiers(out, tiers, machines[k].plan.tierCount, densityIndex);
        }
    };

    const currentTiers = new Int32Array(TIER_VECTOR_LENGTH);
    // epochTiers is the best this attempt has reached, bestTiers the best ever reached
    // They are the same thing until the search restarts; (see RESTART_AFTER_STAGNATIONS)
    const epochTiers = new Int32Array(TIER_VECTOR_LENGTH);
    const bestTiers = new Int32Array(TIER_VECTOR_LENGTH);
    let hasEpoch = false;
    let hasRecord = false;

    let stagnationCounter = 0;
    let stagnationRuns = 0;
    let restarts = 0;

    // Scratch, cleared per iteration rather than reallocated
    // blocked: items sitting on the board this iteration, so the draw skips them
    const blocked = new Uint32Array((tables.count + 31) >>> 5);
    // Movable pieces on the board, in the order they are first met
    const removable = new Int32Array(MAX_PIECES_PER_BOARD);
    // Movable pieces on the other boards that this board's layout can draw, with the board each one stands on
    const stealable = new Int32Array(MAX_PIECES_PER_BOARD * machineCount);
    const stealableOwner = new Int8Array(MAX_PIECES_PER_BOARD * machineCount);
    // Every special or locked piece sitting on the rebuilt board, with the cells it is standing on, which is where a failed repack puts it back
    const fixedItem = new Int32Array(MAX_PIECES_PER_BOARD);
    const fixedCellCount = new Int32Array(MAX_PIECES_PER_BOARD);
    const fixedCells = new Int32Array(MAX_PIECES_PER_BOARD * MAX_PIECE_CELLS);
    // Every orientation is normalised so its first cell is the anchor, so only empty cells can anchor a placement
    // Tracking them prunes the scan as the board fills up
    const freeCells = new Int32Array(BOARD_CELLS);
    let freeCount = 0;
    // The occupied cells of the board being built, as the two-word mask the placement tables are matched against
    let occupiedLo = 0;
    let occupiedHi = 0;
    const score: PlaceScore = { ok: false, major: 0, minor: 0 };

    // Drops the cells that are no longer free, keeping the rest in scan order
    const compactFreeCells = () => {
        let write = 0;
        for (let c = 0; c < freeCount; c++) {
            if (testBoard[freeCells[c]] === EMPTY) freeCells[write++] = freeCells[c];
        }
        freeCount = write;
    };

    /* The draw offers modules of the shapes that still fit and still have a module off the board, and nothing else
     * A candidate is a uniform position across those shapes' runs of the draw list, so every offered module is as likely as any other,
     * and one that turns out to be on the board already just sits out the tournament
     */
    const shapeBlocked = new Int32Array(SHAPE_COUNT);
    const shapeOffered = (shape: number, infeasible: number) =>
        (infeasible & (1 << shape)) === 0 && shapeBlocked[shape] < shapeStart[shape + 1] - shapeStart[shape];

    // Whether a shape fits is a property of the shape and the free cells, never of the individual module, and filling a board only ever removes free cells
    // So a shape with nowhere left to go is settled here from the masks, without waiting for the draw to offer a module of it and fail
    // Only the shapes the draw could still offer are worth settling, and one with more cells than are free is settled without looking at the masks
    const infeasibleShapesNow = (known: number) => {
        let infeasible = known;
        for (let shape = 0; shape < SHAPE_COUNT; shape++) {
            if (!shapeOffered(shape, infeasible)) continue;
            const tooBig = ORIENT_CELL_COUNT[ORIENT_START[shape]] > freeCount;
            if (tooBig || !shapeFitsFree(shape, ~occupiedLo, ~occupiedHi)) infeasible |= 1 << shape;
        }
        return infeasible;
    };

    const drawWeight = (infeasible: number) => {
        let weight = 0;
        for (let shape = 0; shape < SHAPE_COUNT; shape++) {
            if (shapeOffered(shape, infeasible)) weight += shapeStart[shape + 1] - shapeStart[shape];
        }
        return weight;
    };

    const drawPosition = (infeasible: number, r: number) => {
        let rest = r;
        for (let shape = 0; shape < SHAPE_COUNT; shape++) {
            if (!shapeOffered(shape, infeasible)) continue;
            const run = shapeStart[shape + 1] - shapeStart[shape];
            if (rest < run) return shapeStart[shape] + rest;
            rest -= run;
        }
        return -1;
    };

    // Best of DRAW_TOURNAMENT candidates by rank; -1 when every candidate is already on the board
    const drawTournament = (infeasible: number, weight: number, ranks: Int32Array) => {
        let pick = -1;
        for (let t = 0; t < DRAW_TOURNAMENT; t++) {
            const pos = drawPosition(infeasible, rngBelow(rng, weight));
            if (bitIsSet(blocked, drawList[pos])) continue;
            if (pick === -1 || ranks[pos] > ranks[pick]) pick = pos;
        }
        return pick;
    };

    // Commits one piece at its best-scoring placement among the free cells, and reports whether it found one
    const placeBestFit = (item: number, boardIsEmpty: boolean) => {
        let bestEntry = -1;
        let bestMajor = 0, bestMinor = 0;

        const orientStart = tables.orientStart[item];
        const orientEnd = orientStart + tables.orientCount[item];
        for (let c = 0; c < freeCount; c++) {
            const anchor = freeCells[c];
            for (let g = orientStart; g < orientEnd; g++) {
                const entry = placeEntry(g, anchor);
                // Most anchors on a 7x5 board are out of bounds for a given orientation, and the table settles it without the scoring call
                if ((PLACE_META[entry] & PLACE_VALID) === 0) continue;

                evalPlacement(tables, entry, item, testBoard, occupiedLo, occupiedHi, boardIsEmpty, params, fillTotals.p, fillTotals.q, fillTotals.e, score);
                if (!score.ok) continue;
                if (score.major > bestMajor || (score.major === bestMajor && score.minor > bestMinor)) {
                    bestMajor = score.major; bestMinor = score.minor;
                    bestEntry = entry;
                }
            }
        }

        if (bestEntry === -1) return false;
        commitPlacement(bestEntry, item);
        return true;
    };

    const commitPlacement = (entry: number, item: number) => {
        const cellCount = PLACE_CELL_COUNT[entry];
        for (let i = 0; i < cellCount; i++) testBoard[PLACE_CELLS[entry * MAX_PIECE_CELLS + i]] = item;
        occupiedLo |= PLACE_MASK_LO[entry];
        occupiedHi |= PLACE_MASK_HI[entry];
        compactFreeCells();
    };

    /* The fixed pieces the ruin lifted go back down before anything is drawn, all of them, and never anywhere they would leave another without room
     * A search over the open cells in scan order decides each in turn: covered by a placement of a lifted piece that has not gone down yet, or left empty
     * Leaving a cell empty is only allowed while there are more open cells than the pieces still to place need, and is tried first as often as cells will end up empty,
     * so the pieces land anywhere in the ruined area rather than packed into the first cells of the scan
     * The layout they were lifted from is always among the answers, so a search that runs out of steps puts them back there
     *
     * Lifting and repacking together is what lets fixed pieces trade places: one at a time, a piece on a full board only ever sees its own cells
     */
    const lifted = new Int32Array(MAX_PIECES_PER_BOARD);
    const liftedDown = new Uint8Array(MAX_PIECES_PER_BOARD);
    let liftedCount = 0;
    // One frame per decided cell: the cell, how many placements cover it, where leaving it empty sits among its choices (SKIP_*),
    // which choice to try next, the random rotation the placements are tried in, and what was done there (a lifted index and its placement, or -1 for left empty)
    const frameCell = new Int32Array(BOARD_CELLS + 1);
    const framePlacements = new Int32Array(BOARD_CELLS + 1);
    const frameSkip = new Uint8Array(BOARD_CELLS + 1);
    const frameNext = new Int32Array(BOARD_CELLS + 1);
    const frameRotate = new Int32Array(BOARD_CELLS + 1);
    const frameLifted = new Int32Array(BOARD_CELLS + 1);
    const frameEntry = new Int32Array(BOARD_CELLS + 1);
    let repackNeed = 0;
    let repackDown = 0;
    // Which lifted piece the placement coveringPlacement last returned belongs to
    let coveringLifted = 0;

    const cellTaken = (cell: number) => ((occupiedLo & cellMaskLo(cell)) | (occupiedHi & cellMaskHi(cell))) !== 0;

    // The placement of orientation g whose i-th cell is `cell`, or -1 when it is off the board or runs into something
    const coveringEntry = (g: number, i: number, cell: number) => {
        const anchor = cell - ORIENT_OFFSETS[g * MAX_PIECE_CELLS + i] + ORIENT_OFFSETS[g * MAX_PIECE_CELLS];
        if (anchor < 0) return -1;
        const entry = placeEntry(g, anchor);
        if ((PLACE_META[entry] & PLACE_VALID) === 0 || PLACE_CELLS[entry * MAX_PIECE_CELLS + i] !== cell) return -1;
        if (((PLACE_MASK_LO[entry] & occupiedLo) | (PLACE_MASK_HI[entry] & occupiedHi)) !== 0) return -1;
        return entry;
    };

    // The n-th placement covering `cell` among the lifted pieces still up, its piece left in coveringLifted; with n = -1, how many there are
    const coveringPlacement = (cell: number, n: number) => {
        let count = 0;
        for (let j = 0; j < liftedCount; j++) {
            if (liftedDown[j] !== 0) continue;
            const item = fixedItem[lifted[j]];
            const orientEnd = tables.orientStart[item] + tables.orientCount[item];
            for (let g = tables.orientStart[item]; g < orientEnd; g++) {
                for (let i = 0; i < ORIENT_CELL_COUNT[g]; i++) {
                    const entry = coveringEntry(g, i, cell);
                    if (entry === -1) continue;
                    if (count === n) {
                        coveringLifted = j;
                        return entry;
                    }
                    count++;
                }
            }
        }
        return n === -1 ? count : -1;
    };

    // The first open cell in scan order becomes frame d's decision; a frame with no choices is a dead end
    const openFrame = (d: number) => {
        let open = 0;
        frameCell[d] = -1;
        for (let c = 0; c < freeCount; c++) {
            if (cellTaken(freeCells[c])) continue;
            if (open === 0) frameCell[d] = freeCells[c];
            open++;
        }
        const slack = open - repackNeed;
        frameNext[d] = 0;
        framePlacements[d] = 0;
        frameSkip[d] = SKIP_NONE;
        if (frameCell[d] === -1 || slack < 0) return;
        framePlacements[d] = coveringPlacement(frameCell[d], -1);
        frameRotate[d] = framePlacements[d] > 0 ? rngBelow(rng, framePlacements[d]) : 0;
        if (slack > 0) frameSkip[d] = rngBelow(rng, open) < slack ? SKIP_FIRST : SKIP_LAST;
    };

    const frameChoices = (d: number) => framePlacements[d] + (frameSkip[d] === SKIP_NONE ? 0 : 1);

    const applyChoice = (d: number, choice: number) => {
        const skipAt = frameSkip[d] === SKIP_FIRST ? 0 : frameSkip[d] === SKIP_LAST ? framePlacements[d] : -1;
        if (choice === skipAt) {
            occupiedLo |= cellMaskLo(frameCell[d]);
            occupiedHi |= cellMaskHi(frameCell[d]);
            frameLifted[d] = -1;
            return;
        }
        const n = (frameRotate[d] + choice - (frameSkip[d] === SKIP_FIRST ? 1 : 0)) % framePlacements[d];
        const entry = coveringPlacement(frameCell[d], n);
        const j = coveringLifted;
        const item = fixedItem[lifted[j]];
        for (let i = 0; i < PLACE_CELL_COUNT[entry]; i++) testBoard[PLACE_CELLS[entry * MAX_PIECE_CELLS + i]] = item;
        occupiedLo |= PLACE_MASK_LO[entry];
        occupiedHi |= PLACE_MASK_HI[entry];
        liftedDown[j] = 1;
        repackDown++;
        repackNeed -= PLACE_CELL_COUNT[entry];
        frameLifted[d] = j;
        frameEntry[d] = entry;
    };

    const undoChoice = (d: number) => {
        const j = frameLifted[d];
        if (j === -1) {
            occupiedLo &= ~cellMaskLo(frameCell[d]);
            occupiedHi &= ~cellMaskHi(frameCell[d]);
            return;
        }
        const entry = frameEntry[d];
        for (let i = 0; i < PLACE_CELL_COUNT[entry]; i++) testBoard[PLACE_CELLS[entry * MAX_PIECE_CELLS + i]] = EMPTY;
        occupiedLo &= ~PLACE_MASK_LO[entry];
        occupiedHi &= ~PLACE_MASK_HI[entry];
        liftedDown[j] = 0;
        repackDown--;
        repackNeed += PLACE_CELL_COUNT[entry];
    };

    // Cells left empty were only marked taken for the search; they are free for the fill again
    const repackLifted = () => {
        repackNeed = 0;
        repackDown = 0;
        for (let j = 0; j < liftedCount; j++) {
            liftedDown[j] = 0;
            repackNeed += fixedCellCount[lifted[j]];
        }
        let depth = 0;
        let steps = 0;
        openFrame(0);
        while (repackDown < liftedCount && depth >= 0 && steps < REPACK_STEP_LIMIT) {
            if (frameNext[depth] >= frameChoices(depth)) {
                depth--;
                if (depth >= 0) undoChoice(depth);
                continue;
            }
            applyChoice(depth, frameNext[depth]++);
            steps++;
            depth++;
            if (repackDown < liftedCount) openFrame(depth);
        }
        const found = repackDown === liftedCount;
        for (let d = depth - 1; d >= 0; d--) {
            if (!found || frameLifted[d] === -1) undoChoice(d);
        }
        if (!found) {
            for (let j = 0; j < liftedCount; j++) {
                const f = lifted[j];
                for (let c = 0; c < fixedCellCount[f]; c++) {
                    const idx = fixedCells[f * MAX_PIECE_CELLS + c];
                    testBoard[idx] = fixedItem[f];
                    occupiedLo |= cellMaskLo(idx);
                    occupiedHi |= cellMaskHi(idx);
                }
            }
        }
        compactFreeCells();
    };

    // Every module on another board of the set is out of this board's reach, and counts against its shape like a kept piece here would
    // The movable ones this board's layout can draw are noted, since a steal may offer them after all
    const blockOtherBoards = (board: number) => {
        let stealableCount = 0;
        for (let k = 0; k < machineCount; k++) {
            if (k === board) continue;
            const other = testViews[k];
            for (let i = 0; i < BOARD_CELLS; i++) {
                const item = other[i];
                if (item < 0 || bitIsSet(blocked, item)) continue;
                setBit(blocked, item);
                if (drawable[item] === 0) continue;
                shapeBlocked[tables.shape[item]]++;
                if ((tables.flags[item] & FLAG_FIXED) !== 0) continue;
                stealable[stealableCount] = item;
                stealableOwner[stealableCount++] = k;
            }
        }
        return stealableCount;
    };

    // One of the other boards' modules, chosen uniformly, joins the draw for this iteration; it moves only if the draw picks it and the fill places it
    let offered = -1;
    let offeredOwner = -1;
    const offerForSteal = (offerCount: number) => {
        const s = rngBelow(rng, offerCount);
        offered = stealable[s];
        offeredOwner = stealableOwner[s];
        clearBit(blocked, offered);
        shapeBlocked[tables.shape[offered]]--;
    };

    const takeFromOwner = () => {
        robbed = offeredOwner;
        const source = testViews[robbed];
        for (let i = 0; i < BOARD_CELLS; i++) if (source[i] === offered) source[i] = EMPTY;
    };

    // A board goes back to its initial state minus the modules the other boards have since taken from it, since they keep theirs
    const freshStart = (k: number) => {
        const view = currentViews[k];
        view.set(boardOfSet(initialSet, k));
        if (machineCount === 1) return;
        blocked.fill(0);
        for (let other = 0; other < machineCount; other++) {
            if (other === k) continue;
            for (let i = 0; i < BOARD_CELLS; i++) if (currentViews[other][i] >= 0) setBit(blocked, currentViews[other][i]);
        }
        for (let i = 0; i < BOARD_CELLS; i++) if (view[i] >= 0 && bitIsSet(blocked, view[i])) view[i] = EMPTY;
    };

    let pendingUpdate = false;
    const flushUpdate = () => {
        if (!pendingUpdate) return;
        pendingUpdate = false;
        onUpdate(buildUpdate(request, setup, bestSet, bestTiers));
    };

    // An offered record that beats the search's own becomes the record, which is the board the next restart goes back to
    // The climb in hand is left alone, since it may yet lead somewhere the offered board does not
    const adoptOffered = () => {
        const offered = control.offered;
        if (!offered) return;
        control.offered = null;
        const offeredTiers = new Int32Array(TIER_VECTOR_LENGTH);
        offeredTiers.set(offered.tiers);
        if (hasRecord && compareTiers(offeredTiers, bestTiers, tierLength) <= 0) return;
        bestTiers.set(offeredTiers);
        offered.boards.forEach(({ board }, k) => boardOfSet(bestSet, k).set(toIndexBoard(board, tables.indexOf)));
        hasRecord = true;
    };

    const pacer = createFramePacer();
    let iterations = 0;

    try {
        adoptOffered();
        while (control.running && iterations < maxIterations) {
            iterations++;
            const isStagnant = stagnationCounter >= stagnationLimit;

            let board = 0;
            if (machineCount > 1) {
                board = rngBelow(rng, machineCount);
                bindMachine(board);
                testBoard = testViews[board];
            }

            testSet.set(currentSet);
            blocked.fill(0);
            shapeBlocked.fill(0);
            robbed = -1;

            const stealableCount = blockOtherBoards(board);
            offered = -1;
            if (stealableCount > 0 && !isStagnant && rngBelow(rng, STEAL_ONE_IN) === 0) offerForSteal(stealableCount);

            // Fixed pieces take their share of the ruin like any other, and the ones it lifts are repacked instead of left to the draw; stuck pieces are kept out of it
            let removableCount = 0;
            let fixedCount = 0;
            for (let i = 0; i < BOARD_CELLS; i++) {
                const item = testBoard[i];
                if (item < 0) continue;
                if ((tables.flags[item] & FLAG_STUCK) !== 0) {
                    setBit(blocked, item);
                    continue;
                }

                if ((tables.flags[item] & FLAG_FIXED) !== 0) {
                    let f = 0;
                    while (f < fixedCount && fixedItem[f] !== item) f++;
                    if (f === fixedCount) {
                        fixedItem[fixedCount] = item;
                        fixedCellCount[fixedCount] = 0;
                        fixedCount++;
                    }
                    fixedCells[f * MAX_PIECE_CELLS + fixedCellCount[f]++] = i;
                }

                if (!bitIsSet(blocked, item)) {
                    setBit(blocked, item);
                    removable[removableCount++] = item;
                }
            }

            let removeCount = 0;
            if (removableCount > 0) {
                // A stagnant board loses half to nine tenths of its pieces, an ordinary iteration one to three
                removeCount = isStagnant
                    ? Math.max(1, Math.trunc(removableCount * (50 + rngBelow(rng, 40)) / 100))
                    : rngBelow(rng, Math.min(3, removableCount)) + 1;

                shuffleInPlace(rng, removable, removableCount);
                for (let i = 0; i < removeCount; i++) clearBit(blocked, removable[i]);

                for (let i = 0; i < BOARD_CELLS; i++) {
                    const item = testBoard[i];
                    if (item >= 0 && !bitIsSet(blocked, item)) testBoard[i] = EMPTY;
                }
            }

            for (let i = removeCount; i < removableCount; i++) {
                const item = removable[i];
                if (drawable[item] !== 0) shapeBlocked[tables.shape[item]]++;
            }

            freeCount = 0;
            occupiedLo = 0;
            occupiedHi = 0;
            // The free cells are visited from a random cell with a random stride coprime to the board size, which is what breaks ties between equally scored placements
            // A full shuffle did the same job for a draw per cell
            const scanStart = rngBelow(rng, BOARD_CELLS);
            const scanStride = SCAN_STRIDES[rngBelow(rng, SCAN_STRIDES.length)];
            for (let k = 0; k < BOARD_CELLS; k++) {
                const i = (scanStart + k * scanStride) % BOARD_CELLS;
                if (testBoard[i] === EMPTY) {
                    freeCells[freeCount++] = i;
                } else {
                    occupiedLo |= cellMaskLo(i);
                    occupiedHi |= cellMaskHi(i);
                }
            }
            liftedCount = 0;
            for (let f = 0; f < fixedCount; f++) if (!bitIsSet(blocked, fixedItem[f])) lifted[liftedCount++] = f;
            if (liftedCount > 0) repackLifted();
            let boardIsEmpty = freeCount === openCellCount;

            if (needsTotals) boardTotals(tables, testBoard, fillTotals);
            else fillTotals.p = fillTotals.q = fillTotals.e = 0;

            let infeasibleShapes = infeasibleShapesNow(0);

            // Which of the machine's targets the accepted board already meets picks the draw table, so the fill stops being offered more of a stat it has enough of
            let metMask = 0;
            for (let i = 0; i < targeted.length; i++) {
                const s = targeted[i];
                const accepted = currentTotals[board];
                const t = s === 0 ? accepted.p : s === 1 ? accepted.q : accepted.e;
                if (t >= params.target[s]) metMask |= 1 << i;
            }
            const ranks = drawRanks[metMask];

            // Stops once nothing off the board has a shape that fits, which cannot change while the board is only losing free cells
            let weight = drawWeight(infeasibleShapes);
            for (let drawn = 0; drawn < MAX_DRAWS && weight > 0; drawn++) {
                const pos = drawTournament(infeasibleShapes, weight, ranks);
                if (pos === -1) continue;
                const item = drawList[pos];
                const shape = tables.shape[item];

                if (!placeBestFit(item, boardIsEmpty)) {
                    infeasibleShapes |= 1 << shape;
                } else {
                    setBit(blocked, item);
                    shapeBlocked[shape]++;
                    boardIsEmpty = false;
                    if (needsTotals) boardTotals(tables, testBoard, fillTotals);
                    infeasibleShapes = infeasibleShapesNow(infeasibleShapes);
                    if (item === offered) takeFromOwner();
                }
                weight = drawWeight(infeasibleShapes);
            }

            // Totals kept through the fill are already those of the finished board, since nothing touches it after its last placement
            if (!needsTotals) boardTotals(tables, testBoard, fillTotals);
            objectiveTiers(fillTotals, plan, params, fillTiers);
            if (robbed !== -1) {
                boardTotals(tables, testViews[robbed], robbedTotals);
                objectiveTiers(robbedTotals, machines[robbed].plan, machines[robbed].params, robbedTiers);
            }
            combineTiers(board, currentTiers);

            if (!control.running) break;

            /* Judged against the best of THIS attempt, not the best ever
             * After a restart the board is deliberately worse than the record, and comparing it to the record would reject every move and leave the restart unable to climb at all
             *
             * The big ruin of a stagnant board is a perturbation, not a move, and is kept whatever it scores: judged like a move it would almost never survive on a board that
             * has been climbed for hundreds of iterations, and the search would only ever leave a local optimum by starting over. Keeping it lets the climb resume from a
             * board that still has most of a good packing, which is a different place to look than a fresh greedy build. The record is banked in bestBoard either way
             */
            const ordering = hasEpoch ? compareTiers(currentTiers, epochTiers, tierLength) : 1;
            const improved = ordering > 0;
            if (isStagnant || improved || (ordering === 0 && rngCoinFlip(rng))) {
                if (isStagnant || improved) {
                    epochTiers.set(currentTiers);
                    hasEpoch = true;
                }
                currentSet.set(testSet);
                copyTotals(fillTotals, currentTotals[board]);
                boardTiers[board].set(fillTiers);
                if (robbed !== -1) {
                    copyTotals(robbedTotals, currentTotals[robbed]);
                    boardTiers[robbed].set(robbedTiers);
                }

                // Any step up from the epoch's best is progress worth riding out; a new record is additionally the only thing worth reporting
                if (improved) {
                    stagnationCounter = 0;
                    if (!hasRecord || compareTiers(currentTiers, bestTiers, tierLength) > 0) {
                        bestTiers.set(currentTiers);
                        hasRecord = true;
                        bestSet.set(currentSet);
                        pendingUpdate = true;
                    }
                } else {
                    stagnationCounter++;
                }
            } else {
                stagnationCounter++;
            }

            if (isStagnant) {
                stagnationCounter = 0;
                // Perturbing the same neighbourhood for long without a new record means the record is probably as good as this region gets
                // The next perturbations go back to the record itself, and now and then to the initial board so the search also sees other regions
                if (++stagnationRuns >= RESTART_AFTER_STAGNATIONS) {
                    stagnationRuns = 0;
                    hasEpoch = false;
                    currentSet.set(bestSet);
                    if (++restarts % FRESH_START_EVERY === 0) freshStart(machineCount > 1 ? rngBelow(rng, machineCount) : 0);
                    rescoreCurrent();
                }
            }

            if (pacer.due()) {
                flushUpdate();
                await pacer.pause();
                adoptOffered();
            }
        }
    } finally {
        flushUpdate();
        pacer.dispose();
    }

    return { iterations };
};
