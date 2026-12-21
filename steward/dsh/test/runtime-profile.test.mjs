import assert from 'node:assert/strict'
import { test } from 'node:test'
import './registered-profile-surface.mjs'
import { Context } from '@deepseek-ai/cordis'

for (const artifact of ['src/index.ts', 'lib/index.js']) {
  const { EgoRuntimeClient } = await import(new URL(`../packages/dsh-ego-runtime-client/${artifact}`, import.meta.url))
  const { apply } = await import(new URL(`../packages/dsh-tool-ego/${artifact}`, import.meta.url))
  const reflection = await import(new URL(`../packages/dsh-ego-reflection/${artifact}`, import.meta.url))
  test(`${artifact}: Python capability and request use the native Ego endpoint`, async t => {
    const calls = []
    t.mock.method(globalThis, 'fetch', async (url, options) => {
      const path = new URL(url).pathname
      calls.push({ path, method: options.method, body: options.body && JSON.parse(options.body) })
      return Response.json(path === '/ego/control' ? { perceptionPython: true } : { ok: true, result: 42 })
    })
    const ctx = new Context()
    t.after(() => ctx.fiber.dispose())
    const ego = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000,
      cameraCaptureDir: 'unused', cameraMaxBytes: 1000 })
    await ego.assemblyProfile()
    assert.equal(ego.supportsPerceptionPython(), true)
    const request = { source: 'result=42', previous: ['obs_old'], sam: true }
    assert.deepEqual(await ego.runPerceptionPython(request), { ok: true, result: 42 })
    assert.deepEqual(calls[1], { path: '/ego/perception/python', method: 'POST', body: request })
  })
  test(`${artifact}: Python and runtime hooks stay bound to the selected robot`, async t => {
    const paths = []
    t.mock.method(globalThis, 'fetch', async url => {
      const path = new URL(url).pathname
      paths.push(path)
      if (path === '/ego/body') return Response.json({ instance: 'arm-1' })
      if (path === '/instance/arm-1/ego/control') {
        return Response.json({ perceptionPython: true, pythonBeliefMode: 'python-only', runtimePlugins: true })
      }
      return Response.json({ ok: true })
    })
    const ctx = new Context()
    t.after(() => ctx.fiber.dispose())
    const ego = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000,
      cameraCaptureDir: 'unused', cameraMaxBytes: 1000 })
    await ego.bindBody()
    await ego.assemblyProfile()
    assert.equal(ego.pythonBeliefMode(), 'python-only')
    assert.equal(ego.supportsRuntimePlugins(), true)
    await ego.runPerceptionPython({ source: 'result=42' })
    await ego.estimatorPlugin({ action: 'inspect' })
    await ego.observe(undefined, 'head_camera', true)
    assert.deepEqual(paths, [
      '/ego/body', '/instance/arm-1/ego/control', '/instance/arm-1/ego/perception/python',
      '/instance/arm-1/ego/estimator/plugin', '/instance/arm-1/body/camera/refresh',
    ])
  })
  for (const environment of [undefined, 'off', 'toy']) for (const runtime of ['off', 'toy']) {
    test(`${artifact}: environment=${environment ?? 'unset'}, runtime=${runtime}`, async t => {
      const previous = process.env.STEWARD_ASSEMBLY_PROFILE
      if (environment === undefined) delete process.env.STEWARD_ASSEMBLY_PROFILE
      else process.env.STEWARD_ASSEMBLY_PROFILE = environment
      t.after(() => {
        if (previous === undefined) delete process.env.STEWARD_ASSEMBLY_PROFILE
        else process.env.STEWARD_ASSEMBLY_PROFILE = previous
      })
      const calls = [], logs = [], registered = [], hooks = new Map()
      t.mock.method(console, 'error', message => logs.push(message))
      const identity = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
      const calibration = { stamp: 3, joint_encoders: {}, reference_camera: 'head_camera',
        calibration_source: 'rig_calibration', camera_axes: 'opencv_x_right_y_down_z_forward',
        views: { head_camera: { width: 8, height: 8, K: [[4,0,4],[0,4,4],[0,0,1]],
          camera_to_reference: identity, renderNearM: 0.01 } } }
      t.mock.method(globalThis, 'fetch', async (url, options) => {
        const path = new URL(url).pathname
        calls.push({ path, method: options.method, body: options.body })
        if (path === '/ego/control') return Response.json(runtime === 'toy' ? { owner: null, assemblyProfile: 'toy' } : { owner: null })
        if (path === '/ego/cameras/calibration') return Response.json(calibration)
        if (path === '/ego/explore') return Response.json({ id: 'job' })
        throw new Error(`unexpected request: ${path}`)
      })
      const ctx = new Context()
      t.after(() => ctx.fiber.dispose())
      const ego = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000,
        cameraCaptureDir: 'unused', cameraMaxBytes: 1000 })
      const consumer = { ego, tools: { register: tool => { registered.push(tool); return () => {} } },
        on: (name, fn) => { const handlers = hooks.get(name) ?? []; handlers.push(fn); hooks.set(name, handlers) }, effect: fn => fn() }
      await Promise.all([apply(consumer), reflection.apply(consumer, reflection.Config({}))])
      const prediction = registered.find(tool => tool.name === 'ego_predict')
      assert.equal(prediction.parameters.properties.skill.enum.includes('complete_assembly'), runtime === 'toy')
      assert.equal(prediction.parameters.properties.skill.enum.includes('insert_screw_into_hole'), runtime === 'off')
      assert.equal(registered.some(tool => tool.name === 'ego_screw_holes'), runtime === 'off')
      assert.equal(await ego.assemblyProfile(), runtime)
      assert.deepEqual(calls, [{ path: '/ego/control', method: 'GET', body: undefined }])
      assert.equal(hooks.has('agent/turn-stopping'), runtime === 'toy')
      const mismatches = logs.filter(line => line.startsWith('STEWARD_HARNESS_PROFILE '))
      assert.equal(mismatches.length, (environment ?? 'off') === runtime ? 0 : 1)
      if (mismatches.length) assert.deepEqual(JSON.parse(mismatches[0].split(' ').slice(1).join(' ')),
        { environment: environment ?? 'off', runtime, selected: runtime })
      await ego.explore()
      assert.deepEqual(JSON.parse(calls.at(-1).body), runtime === 'toy' ? { timeoutS: 120 } : {})
      const parsed = await ego.cameraCalibration()
      assert.equal('stamp' in parsed, runtime === 'toy')
      assert.equal('renderNearM' in parsed.views.head_camera, runtime === 'toy')
      assert.equal(calls.filter(call => call.path === '/ego/control').length, 1)
      assert.equal(process.env.STEWARD_ASSEMBLY_PROFILE, environment)
    })
  }
  for (const response of [{ assemblyProfile: 'unsupported' }, { assemblyProfile: 1 }, { assemblyProfile: false }, { assemblyProfile: null }]) {
    test(`${artifact}: rejects invalid profile ${JSON.stringify(response)}`, async t => {
      t.mock.method(globalThis, 'fetch', async () => Response.json(response))
      const ctx = new Context(); t.after(() => ctx.fiber.dispose())
      const ego = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000,
        cameraCaptureDir: 'unused', cameraMaxBytes: 1000 })
      const registered = []
      await assert.rejects(apply({ ego, tools: { register: tool => registered.push(tool) } }), /Unsupported Ego assembly profile/)
      assert.deepEqual(registered, [])
    })
  }
  test(`${artifact}: connection failure prevents registration instead of guessing`, async t => {
    t.mock.method(globalThis, 'fetch', async () => { throw Error('unavailable') })
    const ctx = new Context(); t.after(() => ctx.fiber.dispose())
    const ego = new EgoRuntimeClient(ctx, { endpoint: 'http://ego.invalid', timeoutMs: 1000,
      cameraCaptureDir: 'unused', cameraMaxBytes: 1000 })
    const registered = []
    await assert.rejects(apply({ ego, tools: { register: tool => registered.push(tool) } }), /unavailable/)
    assert.deepEqual(registered, [])
  })
}
