import assert from 'node:assert/strict'
import { test } from 'node:test'
import { mkdtemp, readdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { egoTools } from '@steward/dsh-tool-ego'
import { Context } from '@deepseek-ai/cordis'
import { EgoRuntimeClient } from '@steward/dsh-ego-runtime-client'
import { CapabilityRunLedger, CapabilityStore, capabilityTools, taskSpecifics } from '@steward/dsh-tool-ego-capabilities'
import { worldTools } from '@steward/dsh-tool-world'
import { receiptDenial, reviewExecution } from '@steward/dsh-robot-safety'

function fakeEgo(receipts = {}) {
  const calls = []
  const job = (state) => ({ id: 'job-1', skill: 'pick', receipt: 'rcpt-1', state, message: '', log: [] })
  return {
    calls,
    supportsPerceptionPython: () => true,
    summary: async () => ({ objects: [] }),
    query: async (q) => { calls.push(['query', q]); return [] },
    observe: async () => ({ visible: [] }),
    explore: async () => job('running'),
    predict: async (skill, params) => {
      calls.push(['predict', skill, params])
      return { id: 'rcpt-1', skill, params, risk: 0.1, feasible: true, withinRiskLimit: true, maxRisk: 0.35, issues: [],
        expiresAt: 60, plan: { target: params.target, path: [[0, 0], [1, 1]], reach: 0.3 } }
    },
    receipt: async (id) => {
      if (!(id in receipts)) throw new Error(`unknown receipt '${id}'`)
      return receipts[id]
    },
    run: async (id) => { calls.push(['run', id]); return job('running') },
    job: async () => job('succeeded'),
    wait: async (id, timeoutS) => { calls.push(['wait', id, timeoutS]); return job('succeeded') },
    stop: async () => ({ stopped: null }),
    reportProblem: async (report) => { calls.push(['report', report]); return { id: 1, ...report } },
    inspect: async (entity, px) => { calls.push(['inspect', entity, px]); return { entity, px, rows: [], coverage: 0 } },
    screwHoles: async (entity) => { calls.push(['screwHoles', entity]); return { entity, holesFaceUp: true, holes: [] } },
    matchFace: async (entities, reference, px) => { calls.push(['matchFace', entities, reference, px]); return { reference, results: [] } },
    annotate: async (a) => { calls.push(['annotate', a]); return { id: a.entity, category: a.label } },
    candidates: async (q) => { calls.push(['candidates', q]); return [] },
    forget: async (f) => { calls.push(['forget', f]); return { id: f.entity, reason: `forgotten by the agent: ${f.reason}` } },
  }
}

const exec = (name, args) => ({ name, arguments: args, signal: new AbortController().signal, callId: 'c1' })

function tool(tools, name) {
  const found = tools.find(t => t.name === name)
  assert.ok(found, `tool ${name} is registered`)
  return found
}

test('Python attaches its diagnostic without embedding image bytes in the model text', async () => {
  const signal = new AbortController().signal
  const image = { attachmentId: 'image-1', mediaType: 'image/jpeg', width: 8, height: 6, bytes: 3 }
  const store = { async saveImage(input) {
    assert.equal(input.data.toString(), 'abc')
    return image
  } }
  const ego = { ...fakeEgo(), async runPerceptionPython(request, received) {
    assert.equal(received, signal)
    assert.equal(request.source, 'result=3')
    return { ok: true, result: 3, frame_id: 'obs_a', jpeg: 'YWJj' }
  } }
  for (const profile of ['off', 'toy']) {
    const python = tool(egoTools(ego, profile, store), 'ego_run_python')
    const args = { source: 'result=3' }
    const value = await python.execute(args, { signal })
    const blocks = python.output.render(args, value)
    assert.deepEqual(JSON.parse(blocks[0].text), { ok: true, result: 3, frame_id: 'obs_a' })
    assert.deepEqual(blocks[1], { type: 'image', attachment: image })
  }
  assert.equal(egoTools({ ...ego, supportsPerceptionPython: () => false }).some(t => t.name === 'ego_run_python'), false)
})

test('ego tools expose the robot vocabulary without World State concepts', () => {
  const names = egoTools(fakeEgo()).map(t => t.name)
  assert.deepEqual(names, ['ego_state', 'ego_query', 'ego_observe', 'ego_capture_cameras', 'ego_rgb_recording_start',
    'ego_rgb_recording_status', 'ego_rgb_recording_stop', 'ego_camera_calibration', 'ego_gripper_pose', 'ego_explore', 'ego_predict', 'ego_screw_holes', 'ego_inspect',
    'ego_match_face', 'ego_annotate', 'ego_forget', 'ego_candidates', 'skill_run', 'skill_status', 'body_stop', 'report_problem', 'ego_run_python'])
  for (const t of egoTools(fakeEgo())) assert.doesNotMatch(t.description, /ground truth|world state/i)
})

test('both profiles expose source reuse, per-entity evidence and the forecast on a prediction receipt', async () => {
  const forecast = { affected: ['e:4'], reason: 'target position affects reach' }
  for (const profile of ['off', 'toy']) {
    const base = fakeEgo()
    const ego = { ...base, async predict(...args) { return { ...await base.predict(...args), beliefForecast: forecast } },
      async summary(_signal, entity) { return { fieldTrust: { entity } } },
      async runPerceptionPython(args) { return { program_id: args.reuse, camera: args.camera, previous: args.previous } } }
    const tools = egoTools(ego, profile)
    const state = await tool(tools, 'ego_state').execute({ entity: 'e:4' }, exec('ego_state'))
    assert.equal(state.fieldTrust.entity, 'e:4')
    const predicted = await tool(tools, 'ego_predict').execute({ skill: 'pick', target: 'e:4' }, exec('ego_predict'))
    assert.deepEqual(predicted.beliefForecast, forecast)
    const python = tool(tools, 'ego_run_python')
    const reused = await python.execute({ reuse: 'prog_a', camera: 'wrist', previous: ['obs_a'] }, exec('ego_run_python'))
    assert.deepEqual(reused, { program_id: 'prog_a', camera: 'wrist', previous: ['obs_a'] })
    for (const bad of [{}, { source: 'result=1', reuse: 'prog_a' }]) {
      await assert.rejects(python.execute(bad, exec('ego_run_python')), /exactly one/)
    }
  }
})

test('ego_state forwards only requested field tolerances and rejects invalid values in both profiles', async () => {
  for (const profile of ['off', 'toy']) {
    const calls = []
    const state = tool(egoTools({ ...fakeEgo(), async summary(_signal, entity, limits) {
      calls.push([entity, limits]); return {}
    } }, profile), 'ego_state')
    await state.execute({}, exec('ego_state'))
    await state.execute({ entity: 'e:4', position_tolerance_mm: 2.5 }, exec('ego_state'))
    assert.deepEqual(calls, [[undefined, undefined], ['e:4', { position_tolerance_mm: 2.5 }]])
    for (const key of ['position_tolerance_mm', 'size_tolerance_mm', 'max_age_s']) {
      assert.equal(state.parameters.properties[key].type, 'number')
      await assert.rejects(state.execute({ [key]: 1 }, exec('ego_state')), /require an entity/)
      for (const value of [0, -1, NaN, Infinity, '3', null]) {
        await assert.rejects(state.execute({ entity: 'e:4', [key]: value }, exec('ego_state')), new RegExp(key))
      }
    }
    assert.equal(calls.length, 2)
  }
})

test('summary client encodes supplied tolerances and omits defaults on untargeted requests', async t => {
  const requests = []
  t.mock.method(globalThis, 'fetch', async url => { requests.push(new URL(url)); return Response.json({}) })
  const ctx = new Context()
  t.after(() => ctx.fiber.dispose())
  const client = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000 })
  await client.summary()
  await client.summary(undefined, 'e:1', { position_tolerance_mm: 3, size_tolerance_mm: 2, max_age_s: 0.5 })
  await client.summary(undefined, 'e:2', { size_tolerance_mm: 4 })
  assert.equal(requests[0].pathname, '/ego/summary')
  assert.equal(requests[0].search, '')
  assert.deepEqual(Object.fromEntries(requests[1].searchParams),
    {entity: 'e:1', position_tolerance_mm: '3', size_tolerance_mm: '2', max_age_s: '0.5'})
  assert.deepEqual(Object.fromEntries(requests[2].searchParams), {entity: 'e:2', size_tolerance_mm: '4'})
  await assert.rejects(client.summary(undefined, undefined, { max_age_s: 2 }), /require an entity/)
  await assert.rejects(client.summary(undefined, 'e:2', { max_age_s: -1 }), /finite positive/)
  assert.equal(requests.length, 3)
})

test('ego_predict forwards only the given parameters and hides the raw path', async () => {
  const ego = fakeEgo()
  const result = await tool(egoTools(ego), 'ego_predict').execute({ skill: 'pick', target: 'e:4' }, exec('ego_predict'))
  assert.deepEqual(ego.calls[0], ['predict', 'pick', { target: 'e:4' }])
  assert.equal(result.receipt, 'rcpt-1')
  assert.equal(result.plan.path, undefined)
  assert.equal(result.plan.reach, 0.3)
})

test('ego_predict retains the selected arm in the service request and model receipt', async () => {
  const ego = fakeEgo()
  const predict = tool(egoTools(ego), 'ego_predict')
  for (const arm of ['L', 'R']) {
    const result = await predict.execute({ skill: 'pick', target: 'e:4', arm }, exec('ego_predict'))
    assert.deepEqual(ego.calls.at(-1), ['predict', 'pick', { target: 'e:4', arm }])
    assert.equal(result.arm, arm)
  }
})

test('skill_run waits for completion by default', async () => {
  const ego = fakeEgo()
  const result = await tool(egoTools(ego), 'skill_run').execute({ receipt: 'rcpt-1' }, exec('skill_run'))
  assert.deepEqual(ego.calls.map(c => c[0]), ['run', 'wait'])
  assert.equal(result.state, 'succeeded')
})

test('world_edit maps floor and support placements to World Control API edits', async () => {
  const edits = []
  const world = { edit: async (request) => { edits.push(request); return { ok: true, ...request } } }
  const edit = tool(worldTools(world), 'world_edit')
  await edit.execute({ action: 'move', entity: 'w:cup-1', on: 'w:sideboard', offset_x: 0.1 }, exec('world_edit'))
  await edit.execute({ action: 'spawn', entity: 'w:bowl-2', asset: 'bowl', x: 1, y: -0.5, yaw: 0.3 }, exec('world_edit'))
  await edit.execute({ action: 'remove', entity: 'w:plate-1' }, exec('world_edit'))
  assert.deepEqual(edits, [
    { action: 'move', entity: 'w:cup-1', on: 'w:sideboard', offset: [0.1, 0] },
    { action: 'spawn', entity: 'w:bowl-2', asset: 'bowl', at: { x: 1, y: -0.5 }, yaw: 0.3 },
    { action: 'remove', entity: 'w:plate-1' },
  ])
  await assert.rejects(edit.execute({ action: 'move', entity: 'w:cup-1', x: 1 }, exec('world_edit')), /both x and y/)
  await assert.rejects(edit.execute({ action: 'spawn', entity: 'w:x', asset: 'cup' }, exec('world_edit')), /needs a placement/)
})

test('report_problem forwards the goal, step, diagnosis and message to the operator alert', async () => {
  const ego = fakeEgo()
  const report = { goal: '把红碗放到操作台', step: '抓取 e:4', diagnosis: '抓取两次都没对准：e:4 位置不确定度 4 cm', message: '请检查碗的位置' }
  const result = await tool(egoTools(ego), 'report_problem').execute({ ...report, extra: 'dropped' }, exec('report_problem'))
  assert.deepEqual(ego.calls.at(-1), ['report', report])
  assert.equal(result.diagnosis, report.diagnosis)
})

test('safety policy denies skill_run without a receipt, with an unknown one, or above the risk limit', async () => {
  const receipts = {
    ok: { id: 'ok', risk: 0.1, feasible: true, issues: [], expiresAt: 60 },
    risky: { id: 'risky', risk: 0.6, feasible: true, issues: ['target position uncertainty 4.0 cm'], expiresAt: 60 },
    pickOk: { id: 'pickOk', risk: 0.5, feasible: true, maxRisk: 0.6, issues: [], expiresAt: 60 },
    expired: { id: 'expired', risk: 0.1, feasible: true, issues: [], expiresAt: 10, now: 11, expired: true },
    used: { id: 'used', risk: 0.1, feasible: true, issues: [], used: true, expiresAt: 60 },
  }
  const ego = fakeEgo(receipts)
  assert.equal((await reviewExecution(ego, exec('skill_run', {}), 0.35)).kind, 'deny')
  assert.match((await reviewExecution(ego, exec('skill_run', { receipt: 'nope' }), 0.35)).reason, /could not be verified/)
  assert.match((await reviewExecution(ego, exec('skill_run', { receipt: 'risky' }), 0.35)).reason, /above the limit/)
  assert.match((await reviewExecution(ego, exec('skill_run', { receipt: 'used' }), 0.35)).reason, /already executed/)
  assert.match((await reviewExecution(ego, exec('skill_run', { receipt: 'expired' }), 0.35)).reason, /expired/)
  assert.equal(await reviewExecution(ego, exec('skill_run', { receipt: 'ok' }), 0.35), undefined)
  assert.equal(await reviewExecution(ego, exec('skill_run', { receipt: 'pickOk' }), 0.35), undefined,
    'the receipt maxRisk (0.6 for pick) is the limit, not the plugin fallback')
  assert.equal(await reviewExecution(ego, exec('ego_state', {}), 0.35), undefined)
  assert.equal(receiptDenial(receipts.ok, 0.05), 'receipt ok has risk 0.1 above the limit 0.05: ')
})

test('ego_predict forwards placement options and both endpoints of a wipe', async () => {
  const ego = fakeEgo()
  const predict = tool(egoTools(ego), 'ego_predict')
  await predict.execute({ skill: 'place', on: 'e:4', offset: [0.1, 0], yaw: 1.5, flip: true, clearance: 0 }, exec('ego_predict'))
  await predict.execute({ skill: 'pour', on: 'e:4' }, exec('ego_predict'))
  await predict.execute({ skill: 'wipe', on: 'e:4', offset: [-0.3, 0.1], endOffset: [-0.1, 0.1] }, exec('ego_predict'))
  assert.deepEqual(ego.calls, [
    ['predict', 'place', { on: 'e:4', offset: [0.1, 0], yaw: 1.5, flip: true, clearance: 0 }],
    ['predict', 'pour', { on: 'e:4' }],
    ['predict', 'wipe', { on: 'e:4', offset: [-0.3, 0.1], endOffset: [-0.1, 0.1] }],
  ])
})

test('ego_inspect and ego_annotate reach the Ego service', async () => {
  const ego = fakeEgo()
  const tools = egoTools(ego)
  await tool(tools, 'ego_inspect').execute({ entity: 'e:7' }, exec('ego_inspect'))
  await tool(tools, 'ego_match_face').execute({ entities: ['e:7', 'e:8'], reference: 'e:1' }, exec('ego_match_face'))
  await tool(tools, 'ego_annotate').execute({ entity: 'e:7', label: 'box', affordances: ['graspable', 'pourable'] }, exec('ego_annotate'))
  assert.deepEqual(ego.calls, [['inspect', 'e:7', 24], ['matchFace', ['e:7', 'e:8'], 'e:1', 24], ['annotate', { entity: 'e:7', label: 'box', affordances: ['graspable', 'pourable'] }]])
})

test('ego_forget passes the object and the reason to the Ego service', async () => {
  const ego = fakeEgo()
  const result = await tool(egoTools(ego), 'ego_forget').execute({ entity: 'e:61', reason: 'floating; unseen on two looks' }, exec('ego_forget'))
  assert.deepEqual(ego.calls, [['forget', { entity: 'e:61', reason: 'floating; unseen on two looks' }]])
  assert.match(JSON.stringify(result), /e:61/)
})

test('ego_candidates forwards the sought name and size to the Ego service', async () => {
  const ego = fakeEgo()
  const result = await tool(egoTools(ego), 'ego_candidates').execute({ name: 'box', size: [0.46, 0.46] }, exec('ego_candidates'))
  assert.deepEqual(ego.calls, [['candidates', { name: 'box', size: [0.46, 0.46], exclude: undefined, limit: undefined }]])
  assert.deepEqual(result, { candidates: [] })
})

test('a saved capability is listed without its code, fetched with it, and survives a new store', async () => {
  const root = join(await mkdtemp(join(tmpdir(), 'caps-')), 'library')
  const tools = capabilityTools(new CapabilityStore(root))
  assert.deepEqual(await tool(tools, 'capability_list').execute({}, exec('capability_list')), { capabilities: [] })
  await tool(tools, 'capability_save').execute({ name: 'sort_tiles', layer: 'skill', description: 'Sort tiles by colour.',
    requires: 'tiles on a surface', ensures: 'tiles sorted', parameters: { tiles: 'ids' }, code: 'return args.tiles.length' },
  exec('capability_save'))
  const again = capabilityTools(new CapabilityStore(root))
  const listed = await tool(again, 'capability_list').execute({}, exec('capability_list'))
  assert.equal(listed.capabilities.length, 1)
  assert.equal(listed.capabilities[0].code, undefined, 'the list stays short')
  assert.equal(listed.capabilities[0].status, 'candidate')
  const cap = await tool(again, 'capability_get').execute({ name: 'sort_tiles' }, exec('capability_get'))
  const run = new (Object.getPrototypeOf(async function () {}).constructor)('tools', 'args', cap.code)
  assert.equal(await run({}, { tiles: ['e:1', 'e:2'] }), 2, 'the code runs as the tool description shows')
  assert.equal(cap.uses, 1)
  assert.deepEqual(await readdir(root), ['sort_tiles.json'])
  await assert.rejects(tool(again, 'capability_get').execute({ name: 'missing' }, exec('capability_get')), /no capability/)
  await assert.rejects(tool(again, 'capability_save').execute({ name: '../x', layer: 'skill', description: 'd', requires: '',
    ensures: '', code: '' }, exec('capability_save')), /capability names/)
})

test('code naming objects of one task or holding many decimal constants is not saved', async () => {
  const store = new CapabilityStore(join(await mkdtemp(join(tmpdir(), 'caps-')), 'library'))
  const base = { layer: 'skill', description: 'd', requires: '', ensures: '', parameters: {} }
  await assert.rejects(store.save({ ...base, name: 'grab', code: 'await tools.skill_run({ target: "e:42" })' }), /e:42/)
  const many = 'return [0.115, 0.52, -0.69, 0.71, 0.33, 0.25, 0.47]'
  await assert.rejects(store.save({ ...base, name: 'grid', code: many }), /7 decimal constants/)
  assert.deepEqual(taskSpecifics('const pitch = args.size + 0.01; return pitch * 0.5', 6), [])
})

test('runs of a fetched capability are counted from the program that fetched it', async () => {
  const store = new CapabilityStore(join(await mkdtemp(join(tmpdir(), 'caps-')), 'library'),
    { verifyAfterRuns: 2, deprecateAfterFailures: 2, maxDecimalLiterals: 6 })
  const base = { layer: 'skill', description: 'd', requires: '', ensures: '', parameters: {}, code: 'return 1' }
  await store.save({ ...base, name: 'flip' })
  const fetch = (root) => [{ callId: `${root}:1`, rootCallId: root, name: 'capability_get', arguments: { name: 'flip' } }, { isError: false }]
  const program = (root, ok) => [{ callId: root, name: 'run_code',
    arguments: { sessionId: 'session-1', turn: Number(root.slice(1)) } },
    ok ? { isError: false } : { isError: true, error: { message: 'grasp missed' } }]
  const first = new CapabilityRunLedger(store, 'run-1')
  await first.observe(...fetch('t1'))
  assert.equal((await first.observe(...program('t1', true)))[0].status, 'candidate', 'one run is not yet proof')
  await first.observe(...fetch('t2'))
  assert.equal((await first.observe(...program('t2', true)))[0].status, 'verified', 'two turns of one task count as two runs')
  assert.deepEqual(await first.observe(...program('t3', true)), [], 'a program that fetched nothing counts for nothing')
  const second = new CapabilityRunLedger(store, 'run-2')
  for (const root of ['t4', 't5']) {
    await second.observe(...fetch(root))
    await second.observe(...program(root, false))
  }
  const failing = await store.read('flip')
  assert.equal(failing.status, 'deprecated')
  assert.equal(failing.runs.last.error, 'grasp missed')
  const changed = await store.save({ ...base, name: 'flip', code: 'return 2' })
  assert.deepEqual([changed.version, changed.status, changed.runs.succeeded], [2, 'candidate', 0], 'new code is a new candidate')
})

test('a forgotten capability leaves the list and keeps its reason', async () => {
  const root = join(await mkdtemp(join(tmpdir(), 'caps-')), 'library')
  const tools = capabilityTools(new CapabilityStore(root))
  await tool(tools, 'capability_save').execute({ name: 'old_way', layer: 'recipe', description: 'd', requires: '',
    ensures: '', code: 'return 1' }, exec('capability_save'))
  await tool(tools, 'capability_delete').execute({ name: 'old_way', reason: 'superseded by new_way' }, exec('capability_delete'))
  assert.deepEqual(await tool(tools, 'capability_list').execute({}, exec('capability_list')), { capabilities: [] })
  await assert.rejects(tool(tools, 'capability_get').execute({ name: 'old_way' }, exec('capability_get')), /no capability/)
  const [file] = await readdir(join(root, 'forgotten'))
  assert.match(file, /^old_way-/)
})

test('estimator plugin operations require both correction mode and explicit runtime support', async () => {
  const calls = []
  const ego = { ...fakeEgo(), supportsEstimatorPlugins: () => true,
    pythonBeliefMode: () => 'correct-egostate',
    estimatorPlugin: async (args, signal) => { calls.push([args, signal]); return { revision: 3 } } }
  const names = ['ego_estimator_inspect', 'ego_plugin_status', 'ego_plugin_select', 'ego_plugin_test', 'ego_plugin_install',
    'ego_plugin_update', 'ego_plugin_rollback', 'ego_plugin_remove']
  for (const profile of ['off', 'toy']) {
    const tools = egoTools(ego, profile)
    assert.deepEqual(tools.slice(-names.length).map(t => t.name), names)
    for (const name of names) {
      const op = name.split('_').at(-1)
      const args = ['status', 'inspect'].includes(op) ? {} : op === 'select' ? { names: ['furniture'], revision: 2 } : { name: 'audit', revision: 2 }
      if (['test', 'install', 'update'].includes(op)) args.source = 'def on_frame(ctx): pass'
      const ctx = exec(name, args)
      const command = tool(tools, name)
      const reply = await command.execute(args, ctx)
      assert.deepEqual(calls.at(-1), [{ ...args, action: op }, ctx.signal])
      assert.deepEqual(JSON.parse(command.output.render(args, reply)[0].text), { revision: 3 })
    }
    const pure = egoTools({ ...ego, pythonBeliefMode: () => 'python-only' }, profile)
    assert.equal(pure.some(t => names.includes(t.name)), false)
    const active = egoTools({ ...ego, pythonBeliefMode: () => 'python-only', supportsRuntimePlugins: () => true }, profile)
    assert.deepEqual(active.filter(t => names.includes(t.name)).map(t => t.name),
      names.filter(n => n !== 'ego_plugin_select'))
  }
})

test('object-estimation policies expose only robot state, program perception and motion controls', () => {
  const allowed = ['body_stop', 'ego_predict', 'ego_run_python', 'ego_state', 'report_problem', 'skill_run', 'skill_status']
  for (const mode of ['python-only', 'correct-egostate']) {
    const tools = egoTools({ ...fakeEgo(), pythonBeliefMode: () => mode })
    assert.deepEqual(tools.map(t => t.name).sort(), allowed)
    assert.match(tool(tools, 'ego_run_python').description, /ego_updates/)
  }
})

test('predict makes base side effects and two kinds of placement targets explicit in both profiles', async () => {
  for (const profile of ['off', 'toy']) {
    const base = fakeEgo()
    const ego = { ...base, async predict(skill, params) {
      return { ...await base.predict(skill, params), feasible: params.x !== -1,
        trialClock: { remainingSeconds: 49 },
        plan: { path: [[0, 0]], pathLength: 0, predock: [1, 0], dock: [1.3, 0], yaw: 0.1,
          ...(params.at ? { floor: [1.6, 0] } : { spot: [1.65, 0], support: params.on }) } }
    } }
    const predict = tool(egoTools(ego, profile), 'ego_predict')
    const schema = predict.parameters.properties
    for (const skill of schema.skill.enum) assert.ok(schema.skill.description.includes(skill + ' — '), skill)
    assert.ok(!schema.skill.description.includes((profile === 'toy' ? 'insert_screw_into_hole' : 'complete_assembly') + ' — '))
    assert.match(predict.description, /move the base, including place/)
    assert.match(schema.at.description, /held object/)
    for (const args of [{ at: [1.61, 0] }, { on: 'e:4' }]) {
      const reply = await predict.execute({ skill: 'place', ...args }, exec('ego_predict'))
      assert.equal(reply.motion.mayMoveBase, true)
      assert.match(reply.motion.effects, /dock.*release.*back away/)
      assert.equal(reply.motion.routeLengthM, 0)
      assert.equal(reply.plan.path, undefined)
      assert.deepEqual(reply.motion.objectTargetXYM, args.at ? [1.6, 0] : [1.65, 0])
      assert.deepEqual(reply.motion.basePredockXYM, [1, 0])
      assert.deepEqual(reply.motion.baseDockXYM, [1.3, 0])
      assert.equal(reply.motion.baseYawRad, 0.1)
      assert.equal(reply.trialClock.remainingSeconds, 49)
    }
    const denied = await predict.execute({ skill: 'navigate', x: -1, y: 0 }, exec('ego_predict'))
    assert.equal(denied.motion.baseDockXYM, undefined)
  }
})

test('running job retains sampled motion and clock without leaking extra job fields', async () => {
  const lastMotion = { stage: 'dock', base_motion: 'translate', target_xy: [1.3, 0] }
  const trialClock = { remainingSeconds: 130 }
  for (const profile of ['off', 'toy']) {
    const job = async () => ({ id: 'job-3', skill: 'place', state: 'running', log: [], private: 42, lastMotion, trialClock })
    const tools = egoTools({ ...fakeEgo(), run: job, job, wait: job }, profile)
    for (const name of ['skill_run', 'skill_status']) {
      const info = await tool(tools, name).execute({ receipt: 'r', job: 'job-3' }, exec(name))
      assert.deepEqual(info.lastMotion, lastMotion)
      assert.deepEqual(info.trialClock, trialClock)
      assert.equal(info.private, undefined)
    }
    assert.match(tool(tools, 'skill_run').description, /timeout does not cancel/)
    assert.match(tool(tools, 'ego_explore').description, /physical motion/)
    assert.match(tool(tools, 'report_problem').description, /does not stop/)
  }
})

test('object policy advertises only supported state queries and explains writes', async () => {
  for (const profile of ['off', 'toy']) {
    for (const mode of ['python-only', 'correct-egostate']) {
      const tools = egoTools({ ...fakeEgo(), pythonBeliefMode: () => mode }, profile)
      const state = tool(tools, 'ego_state')
      assert.equal(!!state.parameters.properties?.entity, mode === 'correct-egostate')
      const python = tool(tools, 'ego_run_python')
      assert.match(python.description, /replace the entire set/)
      assert.match(python.description, /support-surface/)
      if (mode === 'python-only') {
        assert.match(state.description, /rgbdCameras/)
        assert.doesNotMatch(tool(tools, 'ego_predict').description, /fieldTrust/)
      }
    }
  }
})

test('place compares the requested and accepted centres in odometry, including a rotated support', async () => {
  const base = fakeEgo()
  const ego = { ...base, async predict(...args) {
    return { ...await base.predict(...args), plan: {
      support: 'e:3', supportBox: { cx: 2, cy: 1, yaw: Math.PI / 2 }, spot: [1.78, 1.1],
    } }
  } }
  for (const profile of ['off', 'toy']) {
    const predict = tool(egoTools(ego, profile), 'ego_predict')
    const args = { skill: 'place', on: 'e:3' }
    const result = await predict.execute({ ...args, offset: [.1, 0] }, exec('ego_predict'))
    assert.deepEqual(result.motion.requestedObjectXYM, [2, 1.1])
    assert.ok(Math.abs(result.motion.targetShiftM - .22) < 1e-10)
    const automatic = await predict.execute(args, exec('ego_predict'))
    assert.equal(automatic.motion.targetShiftM, undefined)
  }
})
