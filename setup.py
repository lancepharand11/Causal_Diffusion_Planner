import os

from setuptools import find_namespace_packages, find_packages, setup

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def read_requirements(filename):
    # Skip git+ URLs — install those via `pip install -r requirements.txt`
    # before `pip install -e .`. PEP 508 direct URLs in install_requires
    # get stripped from generated metadata in some pip/setuptools combos.
    filepath = os.path.join(BASE_DIR, filename)
    if not os.path.isfile(filepath):
        return []
    with open(filepath) as f:
        return [
            line.strip()
            for line in f
            if line.strip()
            and not line.startswith("#")
            and not line.startswith("git+")
        ]


with open(os.path.join(BASE_DIR, "README.md")) as fh:
    long_description = fh.read()

packages = find_packages(
    include=[
        "envs_common*",
        "envs_test*",
        "envs_training*",
        "skills*",
        "trajectory_planner*",
        "tsp_planner*",
    ]
) + find_namespace_packages(
    include=["envs_common.common*"],
)

setup(
    name="causal_diffusion_planner",
    version="0.1.0",
    license="MIT",
    description="Causal Diffusion Planner",
    long_description=long_description,
    long_description_content_type="text/markdown",
    install_requires=read_requirements("requirements.txt"),
    python_requires=">=3.10",
    packages=packages,
    include_package_data=True,
    package_data={
        "envs_test": ["*.yaml"],
        "envs_training": ["**/*.yaml"],
    },
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
