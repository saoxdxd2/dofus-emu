// Map details must still expose exits when the picked live map object
// names no neighbours.
//
// Live 2026-12-16 (R4-stuck): on map 150736385 the bridge reported
// exits=[] neighbours={} while manual edge walks crossed fine, so every
// nav.goto form was inert and the character was stranded. The offline
// graph (dofus-network/data/game_graph/map_graph.jsonl) does carry
// 150736385 with four neighbours; the failure was in the page-side
// reader, which took neighbour ids from one object only. These cases
// run the real `_agentMapDetails` (and, for the crossing cases, the real
// `nav.goto`) against stubbed page fixtures: neighbour ids only on a
// secondary live object, ids only on the fight manager's map, flagged
// exit cells with no destination anywhere, and the authoritative path
// unchanged. Border geometry alone must never fabricate an exit.

const fs = require('fs');
const path = require('path');
const vm = require('vm');

let pass = 0, fail = 0;
function check(name, ok, detail) {
    if (ok) { console.log('  [PASS] ' + name); pass++; }
    else { console.error('  [FAIL] ' + name + (detail ? ': ' + detail : '')); fail++; }
}

const src = fs.readFileSync(path.join(__dirname, '..', 'scripts', 'mobile-disguise.js'), 'utf8');

function block(marker) {
    const at = src.indexOf(marker);
    if (at < 0) return null;
    const open = src.indexOf('{', at);
    let depth = 0;
    for (let i = open; i < src.length; i++) {
        if (src[i] === '{') depth++;
        else if (src[i] === '}') {
            depth--;
            if (depth === 0) return src.slice(open, i + 1);
        }
    }
    return null;
}

const borderBody = block('const _agentBorderCells = function (dir, cells, isWalkable) {');
const detailsBody = block('const _agentMapDetails = function () {');
const navBody = block("'nav.goto': function(args) {");
check('the border, map-details and nav.goto bodies are present',
      !!borderBody && !!detailsBody && !!navBody);

global.window = global;
global._agentBorderCells = vm.runInThisContext(
    '(function(dir, cells, isWalkable)' + borderBody + ')');
global._agentTutorial = function () { return null; };
global._listNpcActors = function () { return []; };
global._interactives = function () { return []; };
global._agentDoorList = function () { return []; };
global._listMonsterGroups = function () { return []; };
global._agentIncomingDeduped = function () { return []; };

const mapDetails = vm.runInThisContext('(function()' + detailsBody + ')');
const navGoto = vm.runInThisContext('(function(args)' + navBody + ')');

function cells560() {
    const out = [];
    for (let i = 0; i < 560; i++) out.push({ l: 67 });
    return out;
}

function page(opts) {
    const cells = cells560();
    const mrMap = Object.assign({ id: 150736385, cells: cells }, opts.mrMap || {});
    const renderer = {
        map: mrMap,
        getChangeMapFlags: opts.flags || function () { return {}; },
        isWalkable: function () { return true; },
    };
    const iso = {
        mapRenderer: renderer,
        actorManager: { userActor: { cellId: 537 } },
    };
    if (opts.mapData !== null) {
        iso.mapData = Object.assign({ id: 150736385, cells: cells }, opts.mapData || {});
    }
    global.isoEngine = iso;
    global.gui = {
        playerData: { position: { mapId: 150736385, coordinates: { posX: 4, posY: -15 } } },
        fightManager: opts.fightManager || null,
    };
    global.window.__agentTerrainCache = undefined;
    global.window.__agentOutgoingRing = [];
    global.window.__agentLastMapInfo = null;
    global.window.__agentLastMapNoMove = null;
    global.window.__agentGroupScan = null;
    return mapDetails();
}

const GRAPH_NEIGHBOURS = { left: 150735873, right: 150736897, top: 148375561, bottom: 150736386 };
function graphIds() {
    return {
        leftNeighbourId: GRAPH_NEIGHBOURS.left, rightNeighbourId: GRAPH_NEIGHBOURS.right,
        topNeighbourId: GRAPH_NEIGHBOURS.top, bottomNeighbourId: GRAPH_NEIGHBOURS.bottom,
    };
}

// 1. The R4 shape: the picked object (mapRenderer.map) carries cells but
//    no neighbour ids; isoEngine.mapData on the same page names all four.
let d = page({ mapData: graphIds() });
check('graph-missing picked object: neighbours come from iso.mapData',
      d.neighbours.left === GRAPH_NEIGHBOURS.left
      && d.neighbours.right === GRAPH_NEIGHBOURS.right
      && d.neighbours.top === GRAPH_NEIGHBOURS.top
      && d.neighbours.bottom === GRAPH_NEIGHBOURS.bottom,
      JSON.stringify(d.neighbours));
check('graph-missing picked object: exits are non-empty and inferred',
      d.exits.length === 4 && d.exits.every(function (e) { return e.inferred === true; })
      && d.exits.every(function (e) { return e.cells && e.cells.length > 0; }),
      JSON.stringify(d.exits));
check('graph-missing picked object: exits_source annotates the fallback',
      d.exits_source === 'live-page-fallback', String(d.exits_source));

// 2. Ids only on the fight manager's map object.
d = page({ mapData: {}, fightManager: { map: graphIds() } });
check('ids only on fightManager.map: exits non-empty and inferred',
      d.exits.length === 4 && d.exits.every(function (e) { return e.inferred === true; })
      && d.neighbours.top === GRAPH_NEIGHBOURS.top,
      JSON.stringify([d.neighbours, d.exits]));

// 3. No neighbour id anywhere, but the client's change-map flags mark
//    exit cells: the exit is real, the destination stays unknown.
d = page({
    mapData: {},
    flags: function (c) {
        if (c === 0 || c === 14) return { left: true };
        if (c === 537) return { bottom: true };
        return {};
    },
});
const flaggedLeft = d.exits.filter(function (e) { return e.direction === 'left'; })[0];
const flaggedBottom = d.exits.filter(function (e) { return e.direction === 'bottom'; })[0];
check('flagged cells without any neighbour id: exit with map_id null, inferred',
      !!flaggedLeft && flaggedLeft.map_id === null && flaggedLeft.inferred === true
      && flaggedLeft.cells.indexOf(0) >= 0 && flaggedLeft.cells.indexOf(14) >= 0
      && !!flaggedBottom && flaggedBottom.map_id === null && flaggedBottom.inferred === true
      && d.exits.length === 2 && Object.keys(d.neighbours).length === 0
      && d.exits_source === 'live-page-fallback',
      JSON.stringify(d.exits));

// 4. Authoritative path unchanged: the picked object names the neighbour
//    and its cells are flagged, so nothing is inferred.
d = page({
    mapData: {},
    mrMap: { leftNeighbourId: 200 },
    flags: function (c) { return c === 28 ? { left: true } : {}; },
});
check('authoritative map object: exit not inferred, source is the map',
      d.exits.length === 1 && d.exits[0].map_id === 200 && d.exits[0].inferred === false
      && d.exits_source === 'map' && d.neighbours.left === 200,
      JSON.stringify([d.exits, d.exits_source]));

// 5. No ids and no flags: border geometry alone fabricates nothing.
d = page({ mapData: {} });
check('no neighbour id and no flagged cells: no exits, no neighbours',
      d.exits.length === 0 && Object.keys(d.neighbours).length === 0
      && d.exits_source === 'map',
      JSON.stringify([d.neighbours, d.exits]));

// Crossing a fallback exit through the real nav.goto.
global._agentResult = function (ok, data, error) {
    const out = { ok: !!ok };
    if (data !== undefined) out.data = data;
    if (error) out.error = error;
    return out;
};
global._findNpcActor = function () { return null; };
global._agentDoorFor = function () { return null; };
global._agentStepOffCell = function () { return null; };
global._agentWalkCell = function () { return 'unavailable'; };
global._agentWalkBeside = function () { return null; };
global._agentEdgeTry = {};

function runNav(details, args) {
    const calls = [];
    global._agentMapDetails = function () { return details; };
    global.isoEngine = {
        _requestMapChange: function (id, dir) { calls.push(['request', id, dir]); },
        gotoNeighbourMap: function (dir, cell, x, y) { calls.push(['walk', dir, cell]); },
        _movePlayerOnMap: function (cell, adjacent, cb) {
            calls.push(['move', cell]);
            if (cb) cb(null, cell);
            return cell;
        },
    };
    global.__agentLastNav = null;
    return { out: navGoto(args), calls: calls };
}

const flaggedDetails = function (cell) {
    return {
        map_id: 150736385, cell: cell, x: 4, y: -15,
        exits: [{ direction: 'left', map_id: null, inferred: true, cells: [532] }],
        neighbours: {}, exits_source: 'live-page-fallback',
        doors: [], npcs: [], interactives: [], groups: [], transition: {},
    };
};

// 6. By direction, from off the edge: the client's own transition is
//    asked, and no change request is sent with a null/0 destination.
let r = runNav(flaggedDetails(537), { direction: 'left' });
check('nav.goto by direction crosses a flagged fallback exit',
      r.out.ok === true && r.calls.length === 1
      && r.calls[0][0] === 'walk' && r.calls[0][1] === 'left' && r.calls[0][2] === 532
      && r.out.data.to_map === null,
      JSON.stringify([r.out, r.calls]));

// 7. By direction, already standing on the exit cell: same, via the
//    at-edge branch (step-off unavailable in this fixture).
r = runNav(flaggedDetails(532), { direction: 'left' });
check('nav.goto by direction from the exit cell never requests map 0/null',
      r.out.ok === true && r.calls.length === 1
      && r.calls[0][0] === 'walk' && r.calls[0][1] === 'left' && r.calls[0][2] === 532,
      JSON.stringify([r.out, r.calls]));

// 8. By map id against a destination-less exit: refused locally, naming
//    the exit with its unknown destination, instead of a bogus request.
r = runNav(flaggedDetails(537), { map_id: 150735873 });
check('nav.goto by map id refuses a destination-less exit honestly',
      r.out.ok === false && r.calls.length === 0
      && String(r.out.error).indexOf('left->?') >= 0,
      JSON.stringify([r.out, r.calls]));

console.log('test_map_details: ' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
