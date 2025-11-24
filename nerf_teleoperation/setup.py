from setuptools import setup

package_name = 'nerf_teleoperation'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Maximum Wilder-Smith',
    maintainer_email='mwilder@ethz.ch',
    description='The Nerf teleoperation meta package to compile both msg and RViz plugin plus hold launch files',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
        ],
    },
)