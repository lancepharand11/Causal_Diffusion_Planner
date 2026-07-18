# Episode lifecycle events published by the Isaac sim on /sim/episode.
# The recorder uses these to split bags per episode and drop discards.

std_msgs/Header header

uint8 START=0  # new episode beginning; metadata_json populated
uint8 SAVE=1  # episode finished cleanly -> keep its bag
uint8 DISCARD=2  # episode invalid (placed box disturbed, user pressed N) -> drop

uint8 event_type
int32 episode_idx

# JSON env metadata (only on START): arena dims, goal slots, camera intrinsics +
# extrinsic, depth_units, n_boxes, obs_dt, ... Consumed by bag_to_zarr.
string metadata_json
