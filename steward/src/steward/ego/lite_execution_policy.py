# Editable pure predicates. Arguments are scalar measurements, never commands.
# All distances use mm and unsigned orientation gaps use degrees. One return per function.
# A base gap is measured at the pivot. TCP gaps are in the same odometry frame.
# A dual-arm waypoint is checked per fully specified tool with that arm's gripper flag.
def interrupt(distance_mm, angle_deg, previous_mm, previous_deg, remaining, base, grip):
    # The first sample is its own predecessor. Require both errors to worsen
    # on the same update, not just a large gap during a long approach.
    return (not base and remaining > 0
            and distance_mm > 80 and distance_mm - previous_mm >= 10
            and angle_deg > 30 and angle_deg - previous_deg >= 10)


def reached(distance_mm, angle_deg, final, base, grip):
    return final or base or distance_mm <= 80


# Only selects whether to include the public clock after registering new waypoints.
def report_budget(remaining_steps, horizon_steps, remaining_seconds):
    return False


def report(distance_mm, angle_deg, base, grip):
    return distance_mm > (50 if base else 20)
