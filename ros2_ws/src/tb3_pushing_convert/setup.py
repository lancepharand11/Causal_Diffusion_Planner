from setuptools import find_packages, setup

package_name = "tb3_pushing_convert"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="lance",
    maintainer_email="lance.pharand@gmail.com",
    description="Offline converter: per-episode rosbag2 bags -> zarr training store.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # ros2 run tb3_pushing_convert bag_to_zarr --bags <dir> --out <zarr>
            "bag_to_zarr = tb3_pushing_convert.bag_to_zarr:main",
        ],
    },
)
