# Pick and place
Solving pick and place tasks in robotic simulation. Learning project.

## Bin task

Picks up cubes from the table and moves them into a bin. Uses Inverse Kinematics solver for path planning.

![bin_task](img/bin_task.png)

### Running

Requires assets from [mujoco menagerie](https://github.com/google-deepmind/mujoco_menagerie).

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git assets/mujoco_menagerie
cd assets/mujoco_menagerie
git sparse-checkout set franka_emika_panda
```

Environment:
```
uv sync
```

Running:
```
uv run bin-task
```
