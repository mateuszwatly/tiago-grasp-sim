"""Contract for one simulated pick. The caller owns task sequencing and retries."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LiftTest:
    close_speed_m_s: float = .04
    closed_m: float = -.001  # TIAGo finger joint lower limit
    finger_effort_n: float = 16.
    settle_s: float = .2
    lift_m: float = .14
    lift_step_m: float = .0075
    lift_timeout_steps: int = 320
    hold_s: float = 1.
    min_rise_m: float = .05
    contact_fraction: float = .9

    def passed(self, samples, dt):
        # Samples contain (time, left force, right force, opposed, target rise).
        return (len(samples) == math.ceil(self.hold_s/dt)
                and all(s[4] >= self.min_rise_m for s in samples)
                and sum(s[3] for s in samples) >= self.contact_fraction*len(samples)
                and samples[-1][3])


TEST = LiftTest()


def lift_goal(pose):
    """XYZ + WXYZ. Preserve the measured orientation and horizontal position."""
    goal = pose.clone()
    goal[2] += TEST.lift_m
    return goal


def outcome(target, failure, rise, contact, wrong, dropped):
    if wrong:
        failure = "wrong_object"
    elif dropped:
        failure = "lost_grip"
    elif failure is None and (not contact or rise < TEST.min_rise_m):
        failure = "verification"
    return dict(skill="grasp", target=target, success=failure is None, failure=failure,
                rise_m=rise, target_contact=bool(contact), wrong_lift=bool(wrong),
                dropped=bool(dropped))


def reward_terms(approached, stable, peak, result):
    # A pass must outrank all partial credit. Never reward a distractor lift.
    if result["wrong_lift"]:
        return {"wrong_object": -1.}
    return dict(approach=.05*approached, stable=.1*stable,
                lift=.15*min(1., peak/TEST.min_rise_m) if stable and not result["dropped"] else 0.,
                held=float(result["success"]))
