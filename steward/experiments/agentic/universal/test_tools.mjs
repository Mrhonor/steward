import assert from 'node:assert/strict';
const {apply} = await import(process.argv[2]);
const calls = [], msg = {signal: undefined};
const ego = {
  assemblyProfile: async () => 'off',
  supportsPerceptionPython: () => process.env.STEWARD_EGO_ENGINE === 'universal_plus',
  supportsRuntimePlugins: () => process.env.STEWARD_EGO_ENGINE === 'universal_plus',
  estimatorPlugin: async p => (calls.push(p), p),
  runPerceptionPython: async p => (calls.push(p), {ok:true, writes:[{id:'e:10'}]}),
  predict: async (skill, params) => ({id:'rcpt-1', skill, params, plan:{targetP:[1,2,3]}, feasible:true}),
  run: async r => ({id:'job-1', receipt:r, state:'running', log:[]}),
  wait: async j => ({id:j, state:'succeeded', log:['ok']}),
};
async function tools(engine) {
  process.env.STEWARD_EGO_ENGINE = engine;
  const ts = new Map();
  await apply({ego, attachments:{}, tools:{register(t) {assert(!ts.has(t.name));ts.set(t.name,t);}}});
  return ts;
}
const native = await tools('universal');
assert(native.has('ego_observe'));
assert(!native.has('ego_run_python'));
assert.deepEqual([...(await tools('stock')).keys()], [...native.keys()]);
delete process.env.STEWARD_EGO_ENGINE;
const defaults = new Set();
await apply({ego, attachments:{}, tools:{register(t) {defaults.add(t.name);}}});
assert.deepEqual([...defaults], [...native.keys()]);
const bridge = await tools('bridge');
for (const k of ['ego_run_python','ego_plugin_install','skill_run','ego_state']) assert(bridge.has(k), k);
assert(!bridge.has('ego_observe'));
assert(!bridge.has('ego_gripper'));
const move = bridge.get('ego_predict');
assert.deepEqual(move.parameters.properties.skill.enum, ['move_arms']);
await assert.rejects(move.execute({skill:'pick'},msg));
assert.equal((await move.execute({skill:'move_arms',program_id:'prog-1'},msg)).params.program_id, 'prog-1');
const plus = await tools('universal_plus');
for (const k of native.keys()) assert(plus.has(k), k);
for (const k of ['ego_estimator_inspect','ego_plugin_status','ego_plugin_test','ego_plugin_install','ego_plugin_update','ego_plugin_remove','ego_plugin_rollback','ego_run_python']) assert(plus.has(k),k);
assert(!plus.has('ego_plugin_select'));
const predict = plus.get('ego_predict');
const argspec = tool => tool.parameters.properties ?? tool.parameters;
for (const k of ['pick','place','open','close','navigate','look_around','turn_on','turn_off','press',...argspec(native.get('ego_predict')).skill.enum]) assert(argspec(predict).skill.enum.includes(k), k);
assert(!argspec(predict).skill.enum.includes('move_arms'));
if (predict.parameters.properties) await assert.rejects(predict.execute({skill:'move_arms'}, msg));
const p = await predict.execute({skill:'press',target:'e:10',offset:[.01,.02]}, msg);
assert.equal(p.receipt,'rcpt-1');assert.deepEqual(p.plan.targetP,[1,2,3]);
assert.equal((await plus.get('skill_run').execute({receipt:p.receipt},msg)).state,'succeeded');
assert.equal((await plus.get('ego_run_python').execute({source:'result={}',sam:true},msg)).writes[0].id, 'e:10');
assert.equal(calls[0].sam,true);
assert.equal((await plus.get('ego_plugin_install').execute({name:'example',source:'three'},msg)).action,'install');
assert(!argspec(plus.get('ego_plugin_install')).frames);
assert.match(plus.get('ego_run_python').description,/program_tracks_json/);
console.log(native.size,plus.size,'PASS');
