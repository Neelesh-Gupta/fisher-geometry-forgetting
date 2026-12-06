# Fisher geometry and catastrophic forgetting on MNIST

When a neural network learns a second task, it often loses accuracy on the first one. This is called catastrophic forgetting. This experiment trains a small network on MNIST digits (Task A), then on the same digits with the pixels shuffled (Task B), and measures why Task A gets worse. The main tool is the Fisher information matrix, which says how sensitive the old task is to a change in each direction of weight space. The code shows that this sensitivity sits in very few directions, and then tests four ways to protect Task A: a penalty (EWC), projecting updates away from the Fisher's stiffest directions, projecting updates away from the old task's layer inputs (GPM), and replaying a few old images. It ends by showing what protection costs: each protected direction can no longer be used to learn new tasks.

## What the code does

1. Trains a 784 → 256 → 256 → 10 network on Task A, then on Task B, and measures how much Task A is forgotten.
2. Checks that forgetting is well predicted by a quadratic formula built from the Fisher, and compares the true Fisher with the cheaper "empirical" Fisher.
3. Measures the Fisher's eigenvalues and the spread of each layer's inputs, to count how many directions Task A actually depends on.
4. Compares protection methods: a 2D toy example, diagonal EWC, Fisher projection and GPM on Permuted MNIST, then all methods plus replay on Split-MNIST (digits 0-4, then 5-9).
5. Runs GPM over a stream of 8 tasks and tracks how its free space runs out.

## Blog post

[Forgetting Is a Geometry Problem: Fisher Information, Null Spaces and the Price of Remembering](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/fisher-geometry-forgetting/)

## Words used here

| Term | Meaning |
|---|---|
| Task A, Task B | The first and second task the network learns. Here Task A is MNIST and Task B is MNIST with a fixed pixel shuffle. |
| Catastrophic forgetting | The drop in Task A accuracy after training on Task B. |
| Fisher information (F) | A matrix that says how much the model's predictions change when the weights move in a given direction. Large in "stiff" directions, near zero in "flat" ones. |
| True vs empirical Fisher | The true Fisher averages over labels sampled from the model. The empirical Fisher uses the real dataset labels instead. |
| ΔθᵀFΔθ | The Fisher size of a weight change Δθ. Half of it predicts how much the Task A loss rises. |
| EWC | Elastic Weight Consolidation: adds a penalty that pulls each weight back toward its Task A value, weighted by the Fisher diagonal. |
| Fisher projection | Removes the part of each update that points along the Fisher's top eigenvectors (its stiffest directions). |
| GPM | Gradient Projection Memory: for each layer, removes the part of each update that would change the layer's outputs on Task A inputs. |
| Replay | Keeps a few old Task A images and mixes them into Task B training. |
| Permuted MNIST / Split-MNIST | Two continual-learning setups. Permuted: same labels, shuffled pixels. Split: Task A is digits 0-4, Task B is digits 5-9, with one shared output layer. |
| 99% energy | The smallest set of directions that holds 99% of the squared size of a layer's inputs. Used to define every protected subspace. |

## How it works

![Map of the methods](results/method-map.png)

*Diagram, not data. The three families of methods: soft penalties change the loss, hard projection changes each update, and replay changes the training data. Each box lists what the method stores; the red boxes say where each one runs into trouble.*

![How the projection methods relate](results/fisher-projection-family.png)

*Diagram, not data. Exact Fisher projection keeps a few eigenvectors of the whole Fisher. OGD keeps every stored gradient direction. The K-FAC view splits each layer's Fisher into an input part and an output part, and GPM protects every important input direction for all outputs at once. The two blue notes give the numbers measured in part 8 and part 9.*

## What each part of the code does

### Part 1: setup

Pins package versions, fixes the random seeds, uses one CPU thread (fastest at this size, and it makes every number repeatable) and loads 10,000 MNIST training images plus the 10,000 test images.

### Part 2: watching the network forget

Trains the network on Task A, then keeps training the same weights on Task B with plain SGD.

**Result:** Task A accuracy falls from 0.958 to 0.778 while Task B reaches 0.957. The weights moved by 0.769 of their own size, so most of the movement did no harm and only part of it caused the forgetting.

### Part 3: forgetting as a quadratic

Walks along the straight line from the Task A weights to the Task B weights and compares the real rise in Task A loss with the prediction ½ t² ΔθᵀFΔθ.

**Result:** the gradient term is small (−0.0178), and ΔθᵀHΔθ = 0.85 (Hessian) against ΔθᵀFΔθ = 0.82 (Fisher), so the Fisher is a good stand-in for the Hessian here.

| step size t | measured loss rise | predicted |
|---|---|---|
| 0.10 | 0.00354 | 0.00412 |
| 0.50 | 0.10900 | 0.10306 |
| 1.00 | 0.50088 | 0.41224 |

The prediction is close up to t = 0.5 and too low at the full step, because it only holds near the Task A weights.

### Part 4: true vs empirical Fisher

Computes the diagonal of both Fishers at three points in training on the same 960 images.

![True vs empirical Fisher diagonals](results/true_vs_empirical_fisher_diagonals.png)

*Measured data. Each dot is one weight; x is its true-Fisher value and y its empirical-Fisher value, both on a log scale. Dots on the dashed line would mean the two agree. The clouds stay narrow (same ranking of weights) but sink below the line as the model fits its data, so the empirical Fisher shrinks.*

**Result:**

| checkpoint | train accuracy | empirical / true trace | correlation of log diagonals |
|---|---|---|---|
| early (15 steps) | 0.582 | 0.953 | 0.961 |
| Task A optimum | 0.986 | 0.488 | 0.963 |
| memorised (100 epochs) | 1.000 | 0.001 | 0.971 |

### Part 5: how many directions matter

Finds the Fisher's eigenvalues through a small 4,000 × 4,000 matrix (400 images × 10 classes) instead of the full 268,800 × 268,800 one, and the singular values of each layer's Task A inputs.

![Fisher eigenvalues and activation spectra](results/fisher_eigenvalues_and_activation_spectra.png)

*Measured data. Left: the Fisher's eigenvalues, largest first, on a log scale; a few directions are very sensitive and the rest fall away quickly. Right: the singular values of each layer's Task A inputs (scaled so the largest is 1); every curve drops sharply before the layer's full width.*

**Result:** half of the Fisher's trace sits in 12 of 268,800 directions, 90% in 73 and 99% in 251. With 400 images this estimate has rank at most 4,000, so these shares describe the estimate. Task A's inputs fill 254 of 784 directions at layer 1, 118 of 256 at layer 2 and 61 of 256 at layer 3 (99% energy).

### Part 6: a tilted valley in 2D

A toy problem: Task A's loss is a narrow valley tilted by 45° (eigenvalues 1 and 100), Task B's loss is a round bowl centred at (2, 1). Four methods start at Task A's best point.

![Tilted valley animation](results/tilted-valley.gif)

*Illustration of the toy problem, with values computed by the animation code. Red ellipses are Task A's valley, blue circles Task B's bowl. Plain SGD (blue) goes straight to Task B. Diagonal EWC (orange) sees the valley as a round bowl, shown by the dashed circle, and cuts across it. Full-Fisher EWC (green) and projection (red) follow the valley floor. The table on the right is the Task A loss at each moving dot.*

![Tilted valley optimiser paths](results/tilted_valley_optimizer_paths.png)

*Measured data from the toy problem (part 6 output). The same four paths as a still image.*

**Result:** the Fisher is [[50.5, −49.5], [−49.5, 50.5]], so its diagonal is (50.5, 50.5): it looks round. At the same Task B loss (0.806 and 0.808), diagonal EWC leaves a Task A loss of 5.093 against 0.565 for the full Fisher, about nine times more. Plain SGD leaves 27.250 and projection leaves 2.250.

### Part 7: diagonal EWC on the network

Adds the EWC penalty (strength λ = 1000) built from the true or the empirical Fisher of 1,000 Task A images.

**Result:**

| method | Task A | Task B |
|---|---|---|
| plain SGD | 0.778 | 0.957 |
| EWC, true Fisher | 0.957 | 0.953 |
| EWC, empirical Fisher | 0.956 | 0.957 |

The empirical Fisher's total is about half the true one (7.823 vs 15.765), but λ makes up for the difference in scale here.

### Part 8: Fisher projection

Finds the top eigenvectors of the Fisher from 300 Task A images and removes their part from every Task B gradient. One run removes the directions that hold 90% of the Fisher's trace, the other those that hold 99%.

![Fisher projection animation](results/fisher-projection.gif)

*Illustration. The tilted valley with its two Fisher eigen-directions as dashed lines. An update (yellow) splits into a stiff part (red) and a flat part (green); projection deletes the red part, and the predicted forgetting on the right falls from 20.81 to 0.56.*

![Cumulative predicted forgetting by Fisher direction](results/fisher_projection_cumulative_forgetting.png)

*Measured data. Each curve adds up an update's predicted forgetting, ½ λᵢ cᵢ², one Fisher direction at a time, stiffest first. Plain SGD gets almost all its damage in the first fifty or so directions; the projected updates are flat at zero over the directions they protect.*

**Result:** 65 directions hold 90% of the estimated trace and 211 hold 99% (the eigenvectors are orthonormal to within 1.4e-06).

| method | ΔθᵀFΔθ | Task A | Task B |
|---|---|---|---|
| plain SGD | 0.824 | 0.778 | 0.957 |
| Fisher projection, k = 65 | 0.159 | 0.872 | 0.956 |
| Fisher projection, k = 211 | 0.073 | 0.915 | 0.957 |

Removing 211 directions cuts the predicted forgetting by about 91% (0.824 to 0.073, worked out from the table), but Task A does not fully recover.

### Part 9: GPM (layer-wise null-space projection)

For each layer, finds the input directions that hold 99% of Task A's activation energy and removes them from every weight update, so the layer's outputs on Task A inputs barely change.

![Null-space projection animation](results/nullspace-projection.gif)

*Illustration. The red plane holds the inputs Task A sends into one layer. A row of the Task B update (yellow) splits into an in-plane part (red), which would change Task A's outputs and is removed, and a part pointing out of the plane (green), which is kept.*

**Result:** under plain SGD, 0.573, 0.808 and 0.751 of each layer's update lies inside Task A's input subspace; under projection it is about 1e-06. Outputs on held-out Task A images move by 0.034, 0.034 and 0.010. Task A stays at 0.958 and Task B reaches 0.956.

### Part 10: Split-MNIST with one shared output layer

Task A is digits 0-4, Task B is digits 5-9, and both use the same 10 outputs. Compares plain SGD, EWC, GPM and replay of 102 stored Task A images (2%).

![Split-MNIST predicted classes](results/split_mnist_predicted_classes.png)

*Measured data. Each panel counts what one method predicts on test images of digits 0-4. Green bars are old classes (correct half), red bars are new classes. Plain SGD predicts only new classes; projection keeps most predictions in the old half.*

**Result:**

| method | digits 0-4 | digits 5-9 | all 10 |
|---|---|---|---|
| plain SGD | 0.000 | 0.948 | 0.461 |
| EWC, true Fisher | 0.241 | 0.964 | 0.592 |
| null-space projection (GPM) | 0.857 | 0.896 | 0.876 |
| replay (102 stored) | 0.646 | 0.955 | 0.796 |

### Part 11: eight tasks in a row

Runs 8 permuted-MNIST tasks with GPM and with plain SGD, and after each task records how much free space each layer has left.

![Subspace budget over eight tasks](results/subspace_budget_eight_tasks.png)

*Measured data. Left: the share of each layer's input space still free to learn in, which shrinks after every task. Right: accuracy on the newest task (solid) and on task 1 (dashed). Plain SGD keeps learning but forgets task 1; GPM keeps task 1 but gets worse at learning new tasks.*

**Result:** after task 8, GPM still has task 1 at 0.953 but the newest task only reaches 0.888 (it was 0.956 for task 1). Plain SGD learns task 8 to 0.949 but task 1 has fallen to 0.296. Layer 1 goes from 530 free directions (of 784) to 32.

## From MNIST to language models

![AlphaEdit mapping](results/alphaedit-mapping.png)

*Diagram, not data. Left: the GPM projection from part 9. Right: AlphaEdit, a method for editing facts in large language models, which uses the same projection with the "keys" of facts to keep in place of Task A's inputs. Nothing in this repo runs a language model.*

## Limits

- One small network on MNIST, one run per setting, on a laptop CPU. The numbers are not averaged over seeds.
- Fixed settings (99% energy, λ = 1000, a 2% replay buffer), chosen once. λ values from 100 to 3000 were tried outside the saved results and gave about the same EWC numbers.
- Fisher eigenvalues and eigenvectors are estimated from 300-400 images, so they miss directions outside that sample.
- The Split-MNIST result comes from one pair of tasks; with more classes the picture may change.
- The language-model part is a mapping of the same algebra, not an experiment.

## Files

| Path | What it is |
|---|---|
| `fisher_geometry_forgetting.py` | All 11 parts as one script in notebook-cell format (`# %%` markers). |
| `fisher_geometry_forgetting.ipynb` | The same code as an executed notebook, with outputs. |
| `results/fisher_geometry_forgetting_outputs.txt` | The printed output of every part. |
| `results/*.png`, `results/*.gif` | The plots, animations and diagrams shown above. |
| `animations/tilted_valley.py`, `animations/fisher_projection.py`, `animations/nullspace_projection.py` | Manim scenes for the three animations. |
| `animations/*.mmd`, `animations/*.excalidraw` | Sources for the three diagrams. |
| `requirements.txt` | Package versions. |

## Run it

Python 3.11. The code downloads MNIST (about 11 MB) to `./data` on the first run.

```bash
pip install -r requirements.txt
jupyter notebook fisher_geometry_forgetting.ipynb
```

Or open `fisher_geometry_forgetting.py` in VS Code and run the cells in order. All 11 parts take roughly 5 to 10 minutes on a laptop CPU; the last part (8 tasks) is the slowest.

To re-render an animation (needs Manim and LaTeX):

```bash
manim render -qm animations/tilted_valley.py TiltedValley
```
