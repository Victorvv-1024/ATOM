from setuptools import find_packages, setup

setup(
    name='embodiedqa',
    version='1.0.0',
    description='ATOM: decomposing language priors and visual contributions in 3DQA',
    packages=find_packages(include=['embodiedqa', 'embodiedqa.*']),
    python_requires='>=3.10',
)
