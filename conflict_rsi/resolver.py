"""Compile this arm's own verified reflections into a guarded, read-only memory.

The active memory has one entry per decision context. General advice is explicitly
scoped to the residual case and cannot override a more specific entry. A distinct
uninterpreted recommendation is never combined verbatim with another one in
the same context. The immutable raw history remains the source for future waves.
"""

from collections import defaultdict
from dataclasses import dataclass
import re


FIELDS = {"action_class", "assessment", "lesson", "next_check"}
ACTION_CLASSES = {
    "localize",
    "observe",
    "grasp",
    "move",
    "release",
    "rotate",
    "gripper",
    "contact",
    "episode",
}


@dataclass(frozen=True)
class Context:
    condition: str
    check: str


CONTEXTS = {
    "release": Context(
        "the last physical attempt was a release and placement is unresolved",
        "Check the requested object's present location relative to the gripper and the destination; compare with the previous view.",
    ),
    "references": Context(
        "no physical attempt has occurred and the requested object's identity is unclear",
        "Check what information about the requested object's identity is still missing.",
    ),
    "initial": Context(
        "before the first physical attempt, with the requested object's identity established",
        "Check whether the latest view locates the intended object well enough for the first approach.",
    ),
    "retry_grasp": Context(
        "the most recent physical action was a grasp reporting failure",
        "Check whether the object moved, whether it is held, and what changed since the last attempt.",
    ),
    "held": Context(
        "the most recent physical action was a grasp reporting success",
        "Check the requested object's position relative to the gripper before the next move.",
    ),
    "task_other": Context(
        "none of the more specific active task contexts applies",
        "Check the present task state and the outcome of the previous approach.",
    ),
    "mask": Context(
        "the last completed operation was segmentation and returned no usable target mask",
        "Check whether the requested object can be identified at an unambiguous pixel in the current calibrated view.",
    ),
    "localize": Context(
        "the last completed operation was localization and the failed-mask condition does not apply",
        "Check the identity, visibility and confidence of the localized target.",
    ),
    "failed_lift": Context(
        "the last completed operation was a failed grasp with measured ascent at or above its lift threshold",
        "Check whether the target actually moved with the gripper after ascent.",
    ),
    "failed_low": Context(
        "the last completed operation was a failed grasp with measured ascent below its lift threshold",
        "Check the descent, measured lift and gripper opening.",
    ),
    "failed_grasp": Context(
        "the last completed operation was a failed grasp whose ascent or lift threshold is unavailable",
        "Check the actual grasp state before another physical action.",
    ),
    "success_grasp": Context(
        "the last completed operation was a grasp reporting success",
        "Check the object's motion relative to the gripper against the reported grasp result.",
    ),
    "grasp": Context(
        "the last completed operation was a grasp and its success flag is unavailable",
        "Check the observed grasp state.",
    ),
    "episode": Context(
        "no more specific active action context applies",
        "Check the most recent observable state before using this general lesson.",
    ),
}
for name, check in {
    "move": "Check actual end-effector position against the commanded pose and tolerance.",
    "rotate": "Check actual orientation against the commanded orientation.",
    "contact": "Check where the target moved relative to the intended contact.",
    "release_action": "Check whether the object separated from the gripper and where it landed.",
    "gripper": "Check the observed opening and the target position relative to the fingers.",
    "observe": "Check which task-relevant state the current view resolves.",
}.items():
    tool = "release" if name == "release_action" else name
    CONTEXTS[name] = Context(f"the last completed operation was {tool}", check)


def context_for(scope, entry):
    text = entry["lesson"].lower()
    if scope == "task":
        if re.search(r"releas|deposit|plac(?:e|ement)", text) and re.search(
            r"fail|repeat|unsuccess|re-grasp", text
        ):
            return "release"
        if "reference" in text:
            return "references"
        if re.search(
            r"failed grasp|grasp.*fail|fail.*grasp|retry|repeated grasp|repositioning.*grasp",
            text,
        ):
            return "retry_grasp"
        if re.search(
            r"actually (held|secured)|securely held|grasp attempt is followed|after a grasp",
            text,
        ):
            return "held"
        if re.search(r"before|first|initial|localization.*single grasp", text):
            return "initial"
        return "task_other"

    cls = entry["action_class"]
    if cls == "localize":
        if re.search(r"segment|mask", text) and re.search(
            r"fail|low (?:mask|confidence)|no mask|invalid|no usable", text
        ):
            return "mask"
        return "localize"
    if cls == "grasp":
        if re.search(
            r"report(?:s|ed|ing)? (?:a )?fail|primitive failure|failed grasp|fail(?:s|ed|ure)? (?:to|due)|exhaust",
            text,
        ):
            if re.search(
                r"significant (?:end-effector )?(?:ascen|lift)|high (?:peak )?lift|despite (?:achieving )?lift",
                text,
            ):
                return "failed_lift"
            if re.search(
                r"zero|minimal|negligible|insufficient lift|without (?:achieving|completing)|fails? to (?:lift|complete)",
                text,
            ):
                return "failed_low"
            return "failed_grasp"
        if re.search(
            r"reports? (?:of )?success|reported success|reporting success|primitive success",
            text,
        ):
            return "success_grasp"
        return "grasp"
    return "release_action" if cls == "release" else cls


# Only actions supported by a reflection from this learning stream may appear
# in a resolved branch. The guards constrain when those actions can be used.
PROPOSALS = {
    "initial": {
        "visual": r"camera-based localization|visual confirmation|camera localization",
    },
    "held": {
        "confirm": r"verify|confirm|check",
    },
    "move": {
        "position": r"tolerance|final distance|distance error|without reaching",
    },
    "failed_low": {
        "approach": r"re-localization|re-approach|new approach|re-evaluation",
    },
    "failed_grasp": {
        "inspect": r"verify|does not confirm|unverified|may still|does not necessarily",
        "approach": r"re-localization|re-approach|re-grasp",
    },
    "success_grasp": {
        "verify": r"confirm|verify|rule out|does not confirm",
        "hold": r"likely secured|indicates.*(?:acquisition|secured|possession)",
    },
    "release": {
        "check_alignment": r"re-evaluating the release|re-evaluate.*release|check.*release mechanism",
        "regrasp": r"immediately re-approach and re-grasp|(?:requires?|should|then|to) re-?grasp",
        "replan": r"broader replanning|new high-level approach|switching to a contact",
        "retry_placement": r"persisting with repositioning|repeated release attempts can eventually",
    },
    "mask": {
        "reobserve": r"not proceed.*before|without first|after a state change|re-acquir|re-observ",
        "project": r"(?:switch(?:ing)? to|use|using|fall back to|fallback to).*back.projection",
        "retry_mask": r"retrying segmentation|retrying the segmentation|retrying the operation|re-attempting localization",
        "fallback": r"switch to an alternative localization|fallback localization strategy",
    },
    "failed_lift": {
        "check_hold": r"may still|does not confirm|verify possession|secondary check|requiring verification",
        "regrasp": r"requiring a re-grasp|requires? a re-grasp|should re-grasp",
    },
    "references": {
        "review": r"helped establish|help confirm|helped ensure|supports successful|helped maintain",
        "inspect_scene": r"can delay|without adding necessary|delay the transition",
    },
    "retry_grasp": {
        "reposition": r"repositioning and (?:retrying|grip|repeat)|alternating between repositioning|after adjustment|repositioning before retrying",
        "inspect": r"return to localization|re-localiz|to a sustained localization|verify the object",
        "change_approach": r"switching to a dedicated|distinct change in strategy|inefficient if|without a change in approach",
    },
}

# First applicable branch wins. Unknown state always falls through to the
# context's observation check. Alternatives are materialized only with support.
BRANCHES = {
    "initial": [
        (
            "visual",
            "the target location needs confirmation",
            "use the current camera observation",
        )
    ],
    "held": [
        (
            "confirm",
            "possession is unclear",
            "verify that the intended object moves with the gripper",
        )
    ],
    "move": [
        (
            "position",
            "the commanded tolerance was not achieved",
            "verify the reached pose before a subsequent manipulation",
        )
    ],
    "failed_low": [
        (
            "approach",
            "the target remains free",
            "localize it and revise the grasp approach",
        )
    ],
    "failed_grasp": [
        ("approach", "the target is visibly free", "localize it before a new grasp"),
        (
            "inspect",
            "possession is unclear",
            "inspect the object's movement relative to the gripper",
        ),
    ],
    "success_grasp": [
        (
            "hold",
            "the intended object is visibly moving with the gripper",
            "treat possession as likely",
        ),
        ("verify", "the object's motion is uncertain", "verify possession"),
    ],
    "release": [
        (
            "replan",
            "repeated corrections have produced no observable progress",
            "re-evaluate the placement strategy",
        ),
        (
            "check_alignment",
            "the object is still visibly held",
            "inspect the release mechanism and destination alignment",
        ),
        (
            "regrasp",
            "the object has separated outside the destination",
            "localize it at its observed position and regrasp",
        ),
        (
            "retry_placement",
            "a verified adjustment is bringing the held object closer to the destination",
            "continue that placement correction",
        ),
    ],
    "mask": [
        (
            "project",
            "the intended object has an unambiguous target pixel in the current calibrated view",
            "back-project that pixel",
        ),
        (
            "retry_mask",
            "a new view or a corrected target prompt supplies new localization evidence",
            "retry segmentation with that evidence",
        ),
        (
            "fallback",
            "segmentation has repeatedly failed despite a corrected view or prompt",
            "switch to an independent localization method",
        ),
        (
            "reobserve",
            "the intended target pixel is ambiguous",
            "obtain a clearer observation before computing a position",
        ),
    ],
    "failed_lift": [
        (
            "regrasp",
            "the target is visibly separated from the gripper",
            "localize and regrasp it",
        ),
        (
            "check_hold",
            "the target appears to move with the gripper",
            "confirm it remains attached before choosing another grasp",
        ),
    ],
    "references": [
        (
            "review",
            "reference information is needed to resolve the target's identity",
            "consult the relevant reference",
        ),
        (
            "inspect_scene",
            "the reference already identifies the target",
            "proceed to current scene inspection",
        ),
    ],
    "retry_grasp": [
        (
            "change_approach",
            "repeated attempts with this approach have produced no observable progress",
            "revise the approach",
        ),
        (
            "reposition",
            "the target is visibly free and the previous approach was misaligned",
            "correct the approach before retrying",
        ),
        (
            "inspect",
            "the object's current location or possession is unclear",
            "localize it before the next attempt",
        ),
    ],
}


def proposal_for(context, lesson):
    text = lesson.lower()
    # An imperative after a negation or in a rejected alternative is not
    # evidence for taking that action. Negative observations can still support
    # checking the state. A conservative miss only withholds a proposal.
    tags = []
    for tag, pattern in PROPOSALS.get(context, {}).items():
        for clause in re.split(r"[.;]|\bbut\b", text):
            m = re.search(pattern, clause)
            if not m:
                continue
            caution = tag in {"check_hold", "reobserve", "inspect", "verify"}
            if not caution and re.search(
                r"\b(?:not|never|cannot|avoid|without|instead of|rather than)\s+(?:(?:immediately|directly|first|simply|blindly|repeatedly)\s+)*$",
                clause[: m.start()],
            ):
                continue
            tags.append(tag)
            break
    return tuple(tags)


def resolve_with_audit(scope, lessons):
    """Return planner-visible items and one-based provenance in original wave order."""
    if scope not in {"task", "action"}:
        raise ValueError(f"Unknown scope {scope!r}")
    groups = defaultdict(list)
    for index, entry in enumerate(lessons, 1):
        if (
            not isinstance(entry, dict)
            or set(entry) != FIELDS
            or not all(isinstance(v, str) and v.strip() for v in entry.values())
        ):
            raise ValueError(f"Malformed source lesson {index}")
        if entry["assessment"] not in {"success", "failure", "uncertain"}:
            raise ValueError(f"Invalid reflection assessment at source {index}")
        action = entry["action_class"]
        if action not in ACTION_CLASSES or (scope == "task" and action != "episode"):
            raise ValueError(f"Invalid {scope} action class: {action!r}")
        ctx = context_for(scope, entry)
        groups[ctx].append((index, entry, proposal_for(ctx, entry["lesson"])))

    effective, details = [], []
    for ctx in sorted(CONTEXTS, key=lambda c: c in {"task_other", "episode"}):
        if ctx not in groups:
            continue
        sources = groups[ctx]
        context = CONTEXTS[ctx]
        ids = [i for i, _, _ in sources]
        branch_sources = defaultdict(list)
        for i, _, tags in sources:
            for tag in tags:
                branch_sources[tag].append(i)
        # Exact duplicates and semantically aligned proposals keep the original
        # wording of their most recent lesson. Unclassified paraphrases have no
        # assumed agreement: retain only a verification step if they differ.
        single_text = len({(e["lesson"], e["next_check"]) for _, e, _ in sources}) == 1
        single_proposal = len(branch_sources) == 1 and all(
            tags for _, _, tags in sources
        )
        prohibitions = [
            i
            for i, e, _ in sources
            if re.search(r"\b(?:never|do not|must not|avoid)\b", e["lesson"], re.I)
            and not re.search(
                r"\b(?:until|unless|without first|before first)\b", e["lesson"], re.I
            )
        ]
        unresolved_veto = bool(prohibitions) and not single_text
        last = sources[-1][1]
        if single_text or (single_proposal and not unresolved_veto):
            method = "representative"
            advice = last["lesson"]
            check = last["next_check"]
            assessment = last["assessment"]
        else:
            clauses = [
                f"If {condition}, {action}."
                for tag, condition, action in BRANCHES.get(ctx, [])
                if tag in branch_sources and not unresolved_veto
            ]
            method = "conditional" if clauses else "verify"
            advice = (
                "Apply the first matching branch. " + " ".join(clauses)
                if clauses
                else ""
            )
            if clauses:
                advice += " Otherwise, use the observation check before acting."
            else:
                advice = "The accumulated descriptions do not establish a single reliable next action. Use the observation check."
            check = context.check
            assessment = "uncertain"
        effective.append(
            dict(
                action_class=last["action_class"],
                assessment=assessment,
                lesson=f"Use only the first matching memory item in the listed order. Condition: {context.condition}. {advice}",
                next_check=check,
            )
        )
        details.append(
            dict(
                context=ctx,
                condition=context.condition,
                source_ids=ids,
                disposition=method,
                representative_id=ids[-1] if method == "representative" else None,
                branch_sources=dict(branch_sources),
                prohibition_ids=prohibitions,
                withheld_ids=[
                    i
                    for i, _, tags in sources
                    if method == "verify" or (method == "conditional" and not tags)
                ],
            )
        )
    return effective, dict(
        raw_count=sum(len(group) for group in groups.values()),
        effective_count=len(effective),
        withheld_ids=sorted(i for group in details for i in group["withheld_ids"]),
        groups=details,
    )


def resolve(scope, lessons):
    return resolve_with_audit(scope, lessons)[0]
