from setuptools import setup, find_packages

setup(
    name='neuroforge',
    version='1.0.0',
    packages=find_packages(),
    install_requires=['tensorflow', 'keras', 'numpy']
)