# Per-step ground-truth labels published by the Isaac sim on /sim/state.
# Mirrors the columns the bag_to_zarr converter writes into the zarr store.
# ! GT is used for LABELS only — never fed to the policy.

std_msgs/Header header

int32 episode_idx
int32 step

# skill: "NavigateTo" | "PushBoxToGoal" | "Done"
string skill_label
int32 target_box_idx        # -1 if none / all placed
int32 current_goal_idx      # -1 if none

geometry_msgs/Point goal_box_position     # goal for current target box (x,y used)
geometry_msgs/Point goal_robot_position   # goal for the robot (x,y used)
geometry_msgs/Point next_push_goal        # current target's goal slot (both skills); NaN when Done

string in_contact_with       # e.g. "box_3", or "" if none
bool[] box_placed            # length = max_boxes

# GT poses, row-major (1 + max_boxes) rows of [x, y, yaw]; col 0 = robot.
# NaN-padded for unused box slots. Use n_boxes for valid rows.
float64[] all_poses_flat
int32 n_boxes

bool episode_discard
bool all_placed
