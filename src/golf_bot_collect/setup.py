from setuptools import find_packages, setup

package_name = 'golf_bot_collect'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nadeem',
    maintainer_email='nackawat@gmail.com',
    description='Golf ball collection inside a fenced area',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ball_detector_3d = golf_bot_collect.ball_detector_3d:main',
            'collect_mission = golf_bot_collect.collect_mission:main',
            'geofence_guard = golf_bot_collect.geofence_guard:main',
            'obstacle_guard = golf_bot_collect.obstacle_guard:main',
            'sim_robot = golf_bot_collect.sim_robot:main',
            'fence_survey = golf_bot_collect.fence_survey:main',
            'collect_sim = golf_bot_collect.sim_run:main',
        ],
    },
)
