# Editable pure predicates. Arguments are scalar measurements, never commands.
# All distances use mm and unsigned orientation gaps use degrees. One return per function.
# A base gap is measured at the pivot. TCP gaps are in the same odometry frame.
# A dual-arm waypoint is checked per fully specified tool with that arm's gripper flag.
def interrupt(distance_mm, angle_deg, previous_mm, previous_deg, remaining, base, grip):
    return False


def reached(distance_mm, angle_deg, final, base, grip):
    return True


# Only selects whether to include the public clock after registering new waypoints.
def report_budget(remaining_steps, horizon_steps, remaining_seconds):
    return False


def report(distance_mm, angle_deg, base, grip):
    return False
