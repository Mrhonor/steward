// The Plus factory and every native method remain available to other profiles.
function universalLiteTools(ego, profile, attachments) {
    const output = { schema: JSON_OUTPUT, render: (_a, value) => text(value) };
    const gate = "Before moving, complete ego_run_python(sam=true) and install the three callbacks. ";
    const verify = "Check postcondition.actual and fresh RGB-D after each action. A successful job only confirms controller execution. ";
    const native = universalPlusTools(ego, profile, attachments);
    const explore = "Inspect the current view with look_around. Automatic base turns are blocked and can stop this job. " +
        "Use ego_observe for a stationary refresh or navigate explicitly for a different view.";
    const nativeEffects = {
        navigate: "Explicit base navigation. The arm can retract or lift before travel. Check clearance for the full robot and load.",
        look_around: explore,
        pick: "Reach, close and attempt to lift at the current base pose. A missed pick returns control. Verify object identity and grip.",
        place: "Reach, lower, release and withdraw at the current base pose. Check the planned object target and verify the release.",
        fasten_onto: "Attempt assembly and screw seating at the current base pose. Powered screw driving requires drive=true.",
    };
    function nativeReceipt(r) {
        // Retain target shifts, docking proposals and telemetry, but describe the Lite execution policy.
        const view = receiptView(r);
        const navigate = r.skill === "navigate";
        const motion = {
            ...view.motion,
            mayMoveBase: navigate && r.feasible && r.withinRiskLimit !== false,
            effects: nativeEffects[r.skill] ?? "Attempt the requested skill at the current base pose. Inspect the actual effect afterwards.",
            pathScope: navigate
                ? "Planned route only. Monitor turns, arm motion and load clearance throughout navigation."
                : "Automatic base motion is blocked. Base routes and dock locations in a native plan are proposals only. " +
                  "A feasible skill can stop if it requires base movement. Reposition explicitly first, then predict again.",
        };
        return json({ ...view, motion, plan: r.plan, ...(r.plugin ? {plugin: r.plugin} : {}) });
    }
    const arm = { type: "string", enum: ["L", "R"], description: "Required on dual-arm RoboTwin. Omit on a single arm." };
    const ticks = { type: "number", description: "LIBERO and RoboCasa only, integer control ticks 1–100, default 8. Omit on RoboTwin." };
    const dx = { type: "number", required: true, description: "Displacement along odometry +X in metres, zero allowed." };
    const dy = { type: "number", required: true, description: "Displacement along odometry +Y in metres, zero allowed." };
    const dyaw = { type: "number", description: "Relative rotation about +Z in radians, magnitude at most 0.52." };
    function atomic(name, route, description, parameters) {
        return defineTool({
            name, output, parameters,
            description: gate + "Executes one motion immediately after internal planning and plugin checks. " +
                description + " No automatic approach, retreat or compensation. Returns the job. " + verify,
            async execute(args, exec) {
                const unexpected = Object.keys(args).filter(k => !Object.hasOwn(parameters, k));
                if (unexpected.length) throw new Error("Unexpected action fields: " + unexpected.join(", "));
                const job = await ego.call("POST", route, { ...args, owner: ego.config?.owner }, exec.signal);
                return json({ ...job, job: job.id });
            },
        });
    }
    const tools = native.map(tool => {
        if (tool.name === "ego_state") {
            return defineTool({
                name: tool.name, output, parameters: {},
                description: "Read motionAPI for this robot before any control. Returns measured robot state, native estimates, program_tracks, trialClock, currentSkill, rgbdCameras, and plugin status. No motion.",
                async execute(_args, exec) { return json(await ego.summary(exec.signal)); },
            });
        }
        if (tool.name === "ego_run_python") return {
            ...tool,
            description: tool.description + " Read native_objects_json as JSON. To plan precision motion return " +
                'result={"waypoints":[...]} and pass its program_id to ego_predict(skill="move_arms"). ' +
                "Remeasure after motion. A Python cell cannot issue commands.",
        };
        if (tool.name === "ego_explore") return { ...tool, description: gate + explore };
        if (tool.name === "ego_predict") {
            const p = tool.parameters.properties ?? tool.parameters;
            return defineTool({
                name: tool.name, output,
                description: gate + "Plan without moving. Prefer move_arms for precise geometry, timed gripper actions or coordination. " +
                    "Use the exact waypoint fields in ego_state.motionAPI. Explicit waypoints have no automatic approach, grasp, base repositioning, compensation or retreat. " +
                    "Native manipulation cannot reposition the base. Approach first via navigate or explicit base commands. A missed pick returns without auto-retry. " +
                    "Inspect target, dock, spot and load clearance. Even a feasible plan can stop in execution. Replan after plugin, object or motion changes.",
                parameters: {
                    ...p,
                    skill: { ...p.skill, required: true, enum: [...p.skill.enum, "move_arms"],
                        description: "move_arms with explicit waypoints or program_id. Among native skills only navigate (target or x,y) may drive the base. " +
                            "look_around can stop if a base turn is required. pick target, place on a support or at XY, open/close " +
                            "or press/turn_on/turn_off a target. Availability depends on embodiment and planner." },
                    at: { ...p.at, description: "For native place use a measured [x,y] destination in odometry metres or on. Explicitly reach a suitable base position first." },
                    waypoints: { type: "array", items: { type: "object", properties: {}, additionalProperties: true },
                        description: "For move_arms only. 1–40 absolute waypoint objects in odometry metres/radians. Follow ego_state.motionAPI. Omit program_id." },
                    program_id: { type: "string",
                        description: "For move_arms only. Use the ID of a fresh successful Python result containing waypoints. Reuse invalidates prior waypoints and receipts even on failure. Predict again after rerunning. Omit waypoints." },
                },
                async execute(args, exec) {
                    const { skill, ...params } = args;
                    if (skill !== "move_arms") {
                        if (params.program_id !== undefined || params.waypoints !== undefined)
                            throw new Error("Use skill=move_arms for waypoints or program_id");
                        if (skill === "fasten_onto" && params.drive === undefined) params.drive = false;
                        return nativeReceipt(await ego.predict(skill, params, exec.signal));
                    }
                    const keys = Object.keys(params);
                    if (keys.length !== 1 || !["waypoints", "program_id"].includes(keys[0]))
                        throw new Error("move_arms takes exactly one of waypoints or program_id. Put per-arm fields in each waypoint.");
                    const r = await ego.predict(skill, params, exec.signal);
                    return json({ ...r, receipt: r.id });
                },
            });
        }
        if (tool.name === "skill_run") return {
            ...tool, description: gate + "Execute a single-use receipt. move_arms sends exactly the planned commands. " +
                "Gripper goals can stay latched. Native manipulation stops if it needs an implicit base drive. If running, poll skill_status with the job ID. " + verify,
        };
        if (tool.name === "ego_plugin_install") return {
            ...tool, description: "Install one Python bundle containing on_estimate, on_plan and on_motion. Inspect first. Check native plans, explicit waypoints, atomic commands and carried-load clearance.",
        };
        return tool;
    });
    tools.push(
        atomic("ego_move_tcp_delta", "/ego/move-tcp-delta",
            "Fine-tune the measured gripper centre along odometry axes by at most 0.12 m total, preserving orientation unless dyaw is specified. On RoboCasa translate only vertically and along the current base forward direction.",
            { dx, dy, dz: { type: "number", required: true, description: "Vertical displacement in metres, positive up." }, dyaw, arm, ticks }),
        atomic("ego_gripper", "/ego/gripper",
            "Open or close one gripper at its current position. Opening can release a load. Verify contact and object identity from sensors.",
            { action: { type: "string", required: true, enum: ["open", "close"], description: "Single gripper command." }, arm, ticks }),
        atomic("ego_base_delta", "/ego/base-delta",
            "RoboCasa only. Translate the mobile base by at most 0.20 m total in odometry axes and apply a relative yaw. Check the entire swept volume of the arm and any carried object.",
            { dx, dy, dyaw: { ...dyaw, required: true }, ticks }),
    );
    return tools;
}
