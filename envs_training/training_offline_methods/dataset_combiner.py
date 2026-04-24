"""
Combine multiple collector zarr files into a single zarr.

Usage:
    python -m envs_training.training_offline_methods.dataset_combiner \
        path/to/replay_1.zarr path/to/replay_2.zarr ... \
        -o path/to/combined.zarr
"""

import argparse
import os
import sys

import numpy as np
import zarr
from numcodecs import Blosc, VLenUTF8


# datasets that use VLenUTF8 codec (object dtype, 1-D)
VLEN_KEYS = {"in_contact_with", "skill_label"}


def combine_zarrs(input_paths: list[str], output_path: str):
    # open all source zarrs and do basic validation
    sources = []
    for p in input_paths:
        if not os.path.exists(p):
            print(f"ERROR: {p} does not exist, skipping.")
            continue
        root = zarr.open_group(p, mode="r")
        if "data" not in root or "meta" not in root:
            print(f"ERROR: {p} missing data/ or meta/ group, skipping.")
            continue
        sources.append(root)

    if not sources:
        print("No valid zarr files to combine.")
        sys.exit(1)

    # discover dataset keys from the first source
    data_keys = list(sources[0]["data"].keys())

    # validate that all sources have the same keys
    for i, src in enumerate(sources[1:], start=1):
        src_keys = set(src["data"].keys())
        missing = set(data_keys) - src_keys
        if missing:
            print(f"WARNING: {input_paths[i]} is missing keys {missing}, "
                  "they will be skipped for all sources.")
            data_keys = [k for k in data_keys if k not in missing]

    # compute total steps and collect episode_ends offsets
    total_steps = 0
    all_episode_ends = []
    all_env_metadata = []

    for src in sources:
        ep_ends = src["meta"]["episode_ends"][:]
        n_steps = int(ep_ends[-1]) if len(ep_ends) > 0 else 0
        # offset episode ends by the running total
        all_episode_ends.append(ep_ends + total_steps)
        total_steps += n_steps

        if "env_metadata" in src["meta"]:
            all_env_metadata.append(src["meta"]["env_metadata"][:])

    print(f"Combining {len(sources)} zarr files -> {total_steps} total steps")

    # create output zarr
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_root = zarr.open_group(output_path, mode="w")
    out_data = out_root.require_group("data")
    out_meta = out_root.require_group("meta")
    comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

    # create output datasets sized to total_steps, copying shape/chunks from first source
    ref_data = sources[0]["data"]
    out_datasets = {}

    for key in data_keys:
        ref_arr = ref_data[key]

        if key in VLEN_KEYS:
            out_ds = out_data.create_dataset(
                key,
                shape=(total_steps,),
                dtype=object,
                object_codec=VLenUTF8(),
                compressor=comp,
            )
        else:
            full_shape = (total_steps,) + ref_arr.shape[1:]
            chunks = list(ref_arr.chunks)
            chunks[0] = min(chunks[0], total_steps)

            out_ds = out_data.create_dataset(
                key,
                shape=full_shape,
                dtype=ref_arr.dtype,
                chunks=tuple(chunks),
                compressor=comp,
            )
        out_datasets[key] = out_ds

    # copy data from each source
    cursor = 0
    for src_idx, src in enumerate(sources):
        ep_ends = src["meta"]["episode_ends"][:]
        n_steps = int(ep_ends[-1]) if len(ep_ends) > 0 else 0
        if n_steps == 0:
            continue

        s = slice(cursor, cursor + n_steps)
        for key in data_keys:
            src_arr = src["data"][key][:n_steps]
            out_datasets[key][s] = src_arr

        cursor += n_steps
        print(f"  [{src_idx + 1}/{len(sources)}] copied {n_steps} steps "
              f"({len(ep_ends)} episodes) from {input_paths[src_idx]}")

    # write meta
    combined_ends = np.concatenate(all_episode_ends).astype(np.int64)
    out_meta.create_dataset("episode_ends", data=combined_ends, compressor=comp)

    if all_env_metadata:
        combined_meta = np.concatenate(all_env_metadata)
        out_meta.create_dataset(
            "env_metadata",
            data=combined_meta,
            dtype=object,
            object_codec=VLenUTF8(),
            compressor=comp,
        )

    print(f"\nDone. {len(combined_ends)} episodes, {total_steps} steps -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Combine multiple collector zarr files into one.")
    parser.add_argument("inputs", nargs="+", help="Paths to input .zarr directories")
    parser.add_argument("-o", "--output", required=True, help="Path for the combined output .zarr")
    args = parser.parse_args()

    if os.path.exists(args.output):
        resp = input(f"{args.output} already exists. Overwrite? [y/N] ")
        if resp.lower() != "y":
            print("Aborted.")
            sys.exit(0)

    combine_zarrs(args.inputs, args.output)


if __name__ == "__main__":
    main()
