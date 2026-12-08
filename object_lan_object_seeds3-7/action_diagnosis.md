# 方案四的失败动作分析

已复盘 100 个已计分回合，其中 23 个未达成任务目标。
下表按失败回合去重计数。一个回合可涉及多类动作。分类来自 Qwen 对可观察轨迹的判断。

| 动作类别 | 有失败迹象的回合 | 判断不确定的回合 |
| --- | ---: | ---: |
| 接触操作 | 5 | 0 |
| 抓取 | 20 | 3 |
| 夹爪开合 | 0 | 1 |
| 定位 | 3 | 9 |
| 移动／搬运 | 21 | 1 |

## 逐回合证据

### libero_object_object，任务 4，种子 3

- 抓取（有失败迹象，证据 e7、e11、e37）。A reported grasp success with high lift does not guarantee possession if subsequent moves show the gripper opening or failing to maintain closure. Verify that the gripper remains closed and the object moves with the end-effector during the first transport step after a successful grasp report.
- 定位（有失败迹象，证据 e40、e42、e43）。When segmentation fails, relying on back-projection without visual confirmation can lead to inaccurate positioning for subsequent actions. Confirm that the back-projected location aligns with visible object features before executing a move command.
- 移动／搬运（有失败迹象，证据 e47、e49）。Moves that terminate at the maximum step limit with a final distance exceeding the commanded tolerance indicate a failure to reach the target position. Check if the end-effector is within the commanded tolerance of the target before attempting to close the gripper or release an object.

### libero_object_object，任务 9，种子 3

- 抓取（有失败迹象，证据 e4）。A reported grasp success with minimal lift and unchanged gripper opening does not confirm object possession. Verify that the gripper opening decreases significantly below the initial value and the end-effector lifts the object before proceeding.
- 移动／搬运（有失败迹象，证据 e9、e10）。Repeated movement attempts that exhaust the step budget without reducing distance indicate a navigation or alignment failure. Check if the target localization remains stable and if the movement direction is correctly oriented toward the target before initiating the next move.
- 抓取（有失败迹象，证据 e20）。A large vertical displacement during a grasp attempt without a corresponding decrease in gripper opening suggests the object was not secured. Confirm that the gripper fingers close around the object and that the object moves with the end-effector during the lift phase.

### libero_object_lan，任务 0，种子 4

- 定位（有失败迹象，证据 e3、e9、e25）。Repeated segmentation failures with low confidence scores indicate that relying solely on visual segmentation for target localization is unreliable in this environment. Verify if alternative localization methods, such as back-projection or manual coordinate estimation, yield more consistent results when segmentation fails.
- 抓取（不确定，证据 e30、e37）。Grasp primitives reporting success with significant lift and closed gripper do not guarantee successful object possession, as subsequent actions suggest the object may not have been securely held. After a reported successful grasp, perform a verification step, such as a slight lift and visual confirmation, to ensure the object is actually held before proceeding.
- 移动／搬运（有失败迹象，证据 e53）。A move action that uses the maximum allowed steps and results in a relatively large final distance suggests potential issues with path planning or execution efficiency. Check if the move action's path planning accounts for obstacles or if the robot's movement speed is suboptimal, leading to inefficient use of steps.

### libero_object_lan，任务 3，种子 4

- 抓取（有失败迹象，证据 e22）。When a grasp primitive reports failure due to insufficient lift, the system should re-localize the target rather than proceeding to move the empty gripper. Verify that a new localization step is triggered immediately after a failed grasp primitive.
- 移动／搬运（有失败迹象，证据 e24）。If a move action exhausts its maximum steps without reaching the target distance, the planner should abort the current sub-goal and re-plan instead of continuing with an inaccurate pose. Check if the planner initiates a re-planning or re-localization step after a move action hits its step limit with a large residual distance.
- 抓取（有失败迹象，证据 e31）。A grasp attempt that fails to close the gripper or lift the object indicates a misalignment or occlusion, requiring a new observation before retrying. Confirm that an observation or localization action occurs after a grasp failure where the gripper remains open.

### libero_object_object，任务 3，种子 4

- 抓取（有失败迹象，证据 e11、e19、e21）。Repeated grasp failures with low lift heights and incomplete descents indicate the object was not securely held or the approach was misaligned. Verify that the end-effector descends fully to the object's base before closing and that lift height exceeds the threshold after closure.
- 移动／搬运（有失败迹象，证据 e7、e10、e14）。Moves that exhaust their step budget without reaching the target distance suggest the navigation or positioning strategy is inefficient or blocked. Check if the final distance to the target is within the acceptable tolerance before initiating a grasp.
- 定位（不确定，证据 e2、e9、e24）。Low segmentation confidence scores may lead to incorrect target identification or positioning errors. Confirm that the segmentation mask corresponds to the intended object and has a high confidence score before proceeding to grasp.

### libero_object_lan，任务 7，种子 4

- 抓取（有失败迹象，证据 e28）。A grasp primitive that exhausts its chunk budget without completing descent indicates a failure to reach the target, not a successful interaction. Verify that the descent phase completes before evaluating lift success.
- 移动／搬运（有失败迹象，证据 e42、e51）。Movement commands that hit the maximum step limit without reaching the commanded tolerance indicate a navigation or control failure. Check if the final distance to the target is within the commanded tolerance after the move completes.
- 抓取（不确定，证据 e17）。A reported grasp success with a significant increase in gripper opening during ascent may indicate the object was not securely held. Monitor gripper opening stability during the lift phase to confirm possession.

### libero_object_object，任务 9，种子 4

- 移动／搬运（有失败迹象，证据 e26、e52）。Repeatedly exhausting the maximum step budget without reducing the final distance indicates a navigation or path-planning failure that prevents reaching the target location. Verify that the end-effector's final position is within the acceptable tolerance of the target coordinates before attempting a grasp.
- 夹爪开合（不确定，证据 e54、e63）。A very small finger separation after a close command may indicate a collision or empty grasp rather than a secure hold, especially if subsequent movements do not result in object transport. Check for a change in the end-effector's vertical position or load sensor reading to confirm that an object is actually being held.
- 移动／搬运（有失败迹象，证据 e16、e31）。Multiple consecutive move actions that hit the step limit suggest the robot is stuck in a local minimum or unable to find a valid path to the destination. Monitor the progress of the end-effector towards the target over several steps to detect if the robot is making consistent forward progress.

### libero_object_object，任务 0，种子 5

- 抓取（有失败迹象，证据 e17、e19、e24）。Repeated grasp attempts that fail to exceed the lift threshold indicate the object is not securely held, requiring a change in approach rather than repetition. Verify if the end-effector's vertical displacement during the lift phase exceeds the defined success threshold before proceeding.
- 接触操作（有失败迹象，证据 e21、e30）。Executing contact skills that consume the maximum chunk budget without reporting success suggests the interaction strategy is ineffective for the current object state. Check if the contact skill terminates early upon detecting a stable grasp or if it exhausts its budget without achieving the intended state change.
- 定位（不确定，证据 e2、e3、e11）。Segmentation confidence scores vary significantly across attempts, which may indicate inconsistent target identification or environmental changes affecting perception. Compare the spatial consistency of the segmentation masks across multiple localization attempts to determine if the target identity remains stable.

### libero_object_object，任务 1，种子 5

- 抓取（有失败迹象，证据 e46、e49、e52）。Repeated grasp attempts with fully open grippers and zero lift indicate a failure to close the fingers around the target before lifting. Verify that the gripper separation decreases below the closure threshold before initiating the lift phase.
- 定位（有失败迹象，证据 e30、e60）。Segmentation failures with near-zero mask scores prevent reliable target localization, leading to subsequent grasp misalignment. Confirm that a valid segmentation mask with sufficient confidence is obtained before executing a grasp primitive.
- 移动／搬运（不确定，证据 e19、e24）。Movement primitives that exhaust their step budget without reaching the target distance suggest potential kinematic constraints or incorrect target coordinates. Check if the final distance after a maxed-out move step is significantly larger than the expected tolerance for the task.

### libero_object_lan，任务 4，种子 5

- 抓取（有失败迹象，证据 e4、e13、e23）。Repeated grasp attempts that report descent completion but zero lift height indicate the object was not secured, requiring a change in approach rather than repetition. Verify that the end-effector ascends above the lift threshold after the gripper closes before proceeding to transport.
- 移动／搬运（有失败迹象，证据 e9、e25）。Transport moves that exhaust their maximum step budget without reaching the target distance suggest the path is obstructed or the target is unreachable from the current pose. Check if the final distance to the target remains significant after the move completes to identify failed navigation.
- 定位（不确定，证据 e22、e38）。Low segmentation confidence scores may indicate occlusion or poor visibility, which can lead to inaccurate grasp planning if not verified. Confirm that the segmentation mask aligns with the expected object boundaries before initiating a grasp.

### libero_object_lan，任务 7，种子 5

- 抓取（有失败迹象，证据 e55）。A grasp attempt that fails to complete the descent phase cannot establish a secure hold, regardless of subsequent finger closure. Verify that the end-effector reaches the intended pre-grasp height before initiating the closing motion.
- 移动／搬运（有失败迹象，证据 e10、e19、e20）。Repeated movement steps that exhaust the maximum step budget without reducing the final distance indicate a navigation or control failure that prevents reaching the target. Check if the robot's trajectory is converging toward the target or oscillating/stalling before the step limit is reached.
- 定位（不确定，证据 e2、e46）。Low segmentation confidence scores may indicate poor target visibility or occlusion, which can lead to inaccurate localization and subsequent action failures. Assess whether the target is clearly visible and unoccluded in the camera feed when segmentation scores are low.

### libero_object_lan，任务 8，种子 5

- 抓取（有失败迹象，证据 e10）。A grasp primitive that reports failure and shows the gripper reopening after a lift attempt indicates the object was not securely held. Verify that the gripper remains closed and the object rises with the end-effector before proceeding to transport.
- 移动／搬运（有失败迹象，证据 e22）。When a move action exhausts its step budget without reaching the commanded tolerance, the robot is likely obstructed or the target is unreachable from the current pose. Check for physical obstructions or re-evaluate the approach angle if the final distance remains significantly larger than the tolerance.
- 抓取（有失败迹象，证据 e29）。Repeated grasp failures where the gripper closes fully but the object does not lift suggest the grasp point is unstable or the object is too large for the current gripper width. Re-localize the object to ensure the grasp point is centered and consider adjusting the gripper opening or approach position.

### libero_object_object，任务 8，种子 5

- 抓取（有失败迹象，证据 e49、e52）。Repeated grasp attempts with minimal gripper opening and failed descent indicate the end-effector is not properly aligned or the object is not securely held. Verify that the gripper opening is sufficient for the object and that the descent phase completes before attempting to lift.
- 移动／搬运（有失败迹象，证据 e15、e23）。Moves that reach the maximum step limit without achieving the target distance suggest the path planning or execution is inefficient or obstructed. Check for obstacles or path constraints that prevent the end-effector from reaching the target position within the step budget.
- 接触操作（有失败迹象，证据 e44）。A contact skill that executes but reports failure indicates that the interaction with the environment did not achieve the intended effect. Review the contact parameters and ensure the end-effector is making the necessary contact with the target surface or object.

### libero_object_object，任务 0，种子 6

- 抓取（有失败迹象，证据 e14、e24、e36）。Repeated grasp attempts that fail to achieve the required lift height indicate the object was not securely held, requiring a change in approach rather than repetition. Verify that the end-effector lifts the object above the success threshold before proceeding to the next step.
- 移动／搬运（有失败迹象，证据 e31、e32、e33）。Movement commands that exhaust their step budget without reaching the commanded tolerance suggest the target position is unreachable or the path is obstructed. Check if the final distance to the target exceeds the tolerance after the move completes, and if so, re-evaluate the target or path.
- 定位（不确定，证据 e12、e50）。Low segmentation confidence scores may indicate that the detected mask does not correspond to the intended target, potentially leading to incorrect positioning. Compare the segmentation mask location with the expected target region to confirm identity before using it for localization.

### libero_object_object，任务 2，种子 6

- 移动／搬运（有失败迹象，证据 e29、e30、e35）。Repeatedly exhausting the maximum step budget without reaching the commanded tolerance indicates a persistent navigation or control failure that should trigger a strategy change rather than further retries. Verify if the end-effector is physically obstructed or if the target coordinates are unreachable before attempting another move.
- 接触操作（有失败迹象，证据 e39、e55）。When a contact primitive reports failure after using its maximum allowed chunks, the interaction strategy is ineffective and should be abandoned or modified instead of continuing the same approach. Check the gripper's position relative to the target surface to determine if the contact point is misaligned or if the object is unstable.
- 抓取（不确定，证据 e7）。A grasp primitive reporting success with a lift height above the threshold does not guarantee secure possession if subsequent movements result in object loss or failure to place. Confirm the object remains in the gripper during the first few steps of the transport move before proceeding to the placement location.

### libero_object_object，任务 3，种子 6

- 抓取（有失败迹象，证据 e18、e23、e37）。Repeated grasp attempts that fail to close the gripper or lift the object indicate a misalignment or insufficient contact, requiring a re-localization and approach adjustment before retrying. Verify that the gripper closes fully and the object lifts above the threshold before proceeding to the next step.
- 移动／搬运（有失败迹象，证据 e10、e24、e32）。Moves that exhaust their step budget without reaching the target distance suggest navigation or path-planning issues, necessitating a check of the target localization and environment obstacles. Confirm that the target localization is accurate and that the path is clear of obstacles before initiating the move.
- 定位（不确定，证据 e21、e25、e26）。Low segmentation confidence or reliance on back-projection without visual confirmation may lead to incorrect target identification, requiring a visual re-verification of the target. Ensure that the target is visually confirmed and the segmentation confidence is high before proceeding with the grasp.

### libero_object_object，任务 8，种子 6

- 抓取（有失败迹象，证据 e37）。A grasp attempt that exhausts its maximum chunk budget without achieving the lift threshold indicates a failed interaction, requiring a re-localization and re-approach rather than immediate retry. Verify if the object remains in the original position or has shifted after a failed grasp attempt.
- 移动／搬运（有失败迹象，证据 e40、e41）。Movement commands that exhaust their step budget while maintaining a large final distance from the target indicate a localization or path-planning failure that prevents subsequent actions from succeeding. Check if the robot's pose estimate matches the visual observation of the target location before initiating a new move.
- 抓取（有失败迹象，证据 e43）。A grasp attempt where the gripper fails to close sufficiently (final opening near initial) and fails to lift indicates the end-effector did not make contact with the target, likely due to misalignment. Confirm the end-effector is directly above the target center before initiating the descent phase of a grasp.

### libero_object_lan，任务 9，种子 6

- 抓取（有失败迹象，证据 e17）。A grasp attempt that fails to complete descent and reports no success should trigger an immediate re-localization rather than proceeding to release or move. Verify that the primitive report indicates descent completion and success before initiating any subsequent transport or release action.
- 移动／搬运（有失败迹象，证据 e14、e15）。When a move action exhausts its step budget without reaching the target distance, the system should re-evaluate the target localization instead of continuing with the same trajectory. Check if the final distance after a move action exceeds the acceptable threshold and if the step limit was reached, then trigger a new localization step.
- 抓取（有失败迹象，证据 e38）。Repeated grasp failures with significant lift but no success report indicate a potential misalignment or object instability, requiring a change in approach angle or re-grasp strategy. Observe if the object remains in the gripper after a failed grasp attempt with high lift, and if not, adjust the approach vector before retrying.

### libero_object_object，任务 0，种子 7

- 抓取（有失败迹象，证据 e9、e33、e46）。Repeated grasp failures with high peak lift but no confirmed possession indicate the object is not securely held despite end-effector ascent. Verify object presence in the gripper via visual confirmation or force feedback before proceeding to placement.
- 移动／搬运（有失败迹象，证据 e41、e45）。Movement commands that exhaust their step budget without reaching the commanded tolerance suggest the target location is unreachable or incorrectly specified. Check if the target coordinates are within the robot's workspace and if the path is clear before initiating movement.
- 定位（不确定，证据 e22、e28）。Low segmentation confidence may lead to incorrect target localization, causing subsequent grasp and move failures. Confirm target identity and position with a higher confidence segmentation or manual verification before executing grasp actions.

### libero_object_lan，任务 3，种子 7

- 抓取（有失败迹象，证据 e32）。A grasp primitive that exhausts its maximum chunk budget without completing descent indicates a failure to secure the object, requiring a re-localization and approach strategy change rather than repeated attempts at the same pose. Verify if the end-effector successfully descended to the target surface before the chunk limit was reached.
- 移动／搬运（有失败迹象，证据 e35、e40、e42）。Consecutive move actions that exhaust their maximum step budget while maintaining a significant final distance from the target indicate a navigation or path-planning failure that prevents reaching the grasp position. Check if the robot's trajectory is obstructed or if the target coordinates are consistently unreachable within the step limit.
- 定位（不确定，证据 e3、e58）。Low initial segmentation confidence may lead to inaccurate back-projection, but subsequent higher confidence segments do not guarantee correct target identity if the object has moved or was misidentified initially. Compare the spatial consistency of back-projected points across multiple localization attempts to detect drift or misidentification.

### libero_object_lan，任务 4，种子 7

- 抓取（有失败迹象，证据 e5）。A grasp attempt that reaches the maximum chunk limit without achieving the required lift height indicates a failure to secure the object, requiring a re-evaluation of the approach angle or grip position. Verify if the end-effector achieved the target lift height after the grasp primitive completed.
- 移动／搬运（有失败迹象，证据 e15）。When a movement primitive exhausts its step budget without reaching the target distance, the robot should pause to re-localize the target rather than continuing with potentially stale coordinates. Check if a new localization step was performed after a movement primitive failed to reach its target.
- 接触操作（有失败迹象，证据 e37）。Contact skills that report failure despite executing the full chunk sequence suggest that the interaction force or duration was insufficient to move the object, necessitating a check of the object's state before retrying. Observe the object's position relative to the end-effector after the contact skill completes.

### libero_object_object，任务 5，种子 7

- 移动／搬运（有失败迹象，证据 e17、e30、e31）。Repeatedly exhausting the maximum step budget without reaching the commanded tolerance indicates a persistent localization or kinematic mismatch that prevents convergence. Verify if the end-effector position error decreases monotonically during the move or if it oscillates/stalls before the step limit is reached.
- 抓取（有失败迹象，证据 e24、e28、e40）。Grasp attempts that fail to achieve the required lift height or complete the descent phase suggest the object is not securely held or the approach geometry is incorrect. Check if the gripper fingers make consistent contact with the object surface before the lift command is issued.
- 定位（不确定，证据 e8、e10）。Intermittent segmentation failures followed by high-confidence detections may indicate occlusion or lighting changes that affect pose estimation reliability. Observe if the segmentation mask score correlates with the success of subsequent localization and movement steps.

### libero_object_lan，任务 9，种子 7

- 移动／搬运（有失败迹象，证据 e12、e13、e14）。Repeatedly exhausting the maximum step budget without reducing distance indicates a navigation or control failure that prevents reaching the target. Verify that the end-effector distance to the target decreases monotonically during the move primitive.
- 抓取（有失败迹象，证据 e30、e31）。A grasp primitive that reports success but shows zero lift height and an open gripper indicates the object was not secured. Confirm that the gripper opening decreases below the closure threshold and the end-effector ascends above the lift threshold after the grasp attempt.
- 接触操作（有失败迹象，证据 e18、e22、e26）。Multiple contact primitives executing to completion but reporting failure suggest the interaction force or position is insufficient to achieve the intended effect. Check if the object's position or state changes after the contact primitive completes.
